#!/usr/bin/env python
# coding=utf-8
"""Train dual-stream structural attention processors on top of SD1.5 UNet."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from packaging import version
from transformers import AutoTokenizer

# Prefer the repo-local diffusers fork when launched outside this folder.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import diffusers
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from diffusers.loaders import AttnProcsLayers
from diffusers.optimization import get_scheduler
from diffusers.utils import check_min_version, is_wandb_available
from diffusers.utils.import_utils import is_xformers_available

from dual_struct_attention import build_unet_struct_attn_processors, count_trainable_params
from train_dreambooth_lora import (
    DreamBoothDataset,
    collate_fn,
    encode_prompt,
    import_model_class_from_model_name_or_path,
    initialize_ua_tokens,
    parse_multi_value_arg,
)

check_min_version("0.18.0")
logger = get_logger(__name__)


def force_ratio_logit_fp32(module: torch.nn.Module, optimizer: torch.optim.Optimizer | None = None):
    """Keep all `*ratio_logit` parameters in fp32 under mixed precision training."""
    ratio_params = []
    cast_param_count = 0
    for name, param in module.named_parameters():
        if not name.endswith("ratio_logit"):
            continue
        ratio_params.append(param)
        if param.dtype != torch.float32:
            param.data = param.data.float()
            cast_param_count += 1
        if param.grad is not None and param.grad.dtype != torch.float32:
            param.grad = param.grad.float()

    cast_state_count = 0
    if optimizer is not None and ratio_params:
        ratio_param_ids = {id(param) for param in ratio_params}
        for group in optimizer.param_groups:
            for param in group["params"]:
                if id(param) not in ratio_param_ids:
                    continue
                state = optimizer.state.get(param, None)
                if not state:
                    continue
                for key, value in list(state.items()):
                    if torch.is_tensor(value) and value.is_floating_point() and value.dtype != torch.float32:
                        state[key] = value.float()
                        cast_state_count += 1

    return len(ratio_params), cast_param_count, cast_state_count


def build_anomaly_records_struct(
    instance_root,
    mvtec_names=None,
    mvtec_anomaly_names=None,
    require_single_product=True,
    sample_keep_ratio: float = 1.0,
    include_good_as_anomaly: bool = False,
    good_keep_ratio: float = 1.0 / 3.0,
):
    """Collect anomaly records with configurable per-anomaly sampling ratio."""
    root = Path(instance_root)
    if not root.exists():
        raise FileNotFoundError(f"Instance data dir '{instance_root}' does not exist.")

    if not (0.0 < sample_keep_ratio <= 1.0):
        raise ValueError(f"sample_keep_ratio must be in (0, 1], got {sample_keep_ratio}")
    if include_good_as_anomaly and not (0.0 < good_keep_ratio <= 1.0):
        raise ValueError(f"good_keep_ratio must be in (0, 1], got {good_keep_ratio}")

    name_filter = set(mvtec_names) if mvtec_names else None
    anomaly_filter = set(mvtec_anomaly_names) if mvtec_anomaly_names else None

    records = []
    anomaly_keys = []
    selected_products = set()

    for type_name in sorted(os.listdir(root)):
        type_dir = root / type_name
        if not type_dir.is_dir():
            continue
        if name_filter and type_name not in name_filter:
            continue

        selected_products.add(type_name)
        test_dir = type_dir / "test"
        if not test_dir.is_dir():
            continue

        for anomaly_name in sorted(os.listdir(test_dir)):
            is_good = anomaly_name == "good"
            if is_good and not include_good_as_anomaly:
                continue
            if anomaly_filter and anomaly_name not in anomaly_filter:
                continue

            anomaly_dir = test_dir / anomaly_name
            if not anomaly_dir.is_dir():
                continue

            file_names = sorted(
                [
                    f
                    for f in os.listdir(anomaly_dir)
                    if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
                ]
            )
            if not file_names:
                continue

            keep_ratio = good_keep_ratio if is_good else sample_keep_ratio
            if keep_ratio >= 1.0:
                limit = len(file_names)
            else:
                limit = max(int(len(file_names) * keep_ratio), 1)

            label = len(anomaly_keys)
            anomaly_keys.append((type_name, anomaly_name))
            for fname in file_names[:limit]:
                image_path = anomaly_dir / fname
                records.append(
                    {
                        "image_path": str(image_path),
                        "type_name": type_name,
                        "anomaly_name": anomaly_name,
                        "label": label,
                        "is_good": bool(is_good),
                    }
                )

    if require_single_product and len(selected_products) > 1:
        raise ValueError(
            "Single-product mode detected multiple MVTEC categories. "
            "Please pass only one name via --mvtec_name."
        )

    return records, anomaly_keys


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Train structural dual-stream attention processors.")

    parser.add_argument("--pretrained_model_name_or_path", type=str, required=True)
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--tokenizer_name", type=str, default=None)
    parser.add_argument("--instance_data_dir", type=str, required=True)
    parser.add_argument("--instance_prompt", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="struct-attn-model")
    parser.add_argument("--seed", type=int, default=None)

    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--center_crop", action="store_true")
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--checkpointing_steps", type=int, default=1000)
    parser.add_argument("--checkpoints_total_limit", type=int, default=None)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)

    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--ua_token_embedding_learning_rate", type=float, default=4e-5)
    parser.add_argument("--scale_lr", action="store_true", default=False)
    parser.add_argument("--lr_scheduler", type=str, default="constant")
    parser.add_argument("--lr_warmup_steps", type=int, default=0)
    parser.add_argument("--lr_num_cycles", type=int, default=1)
    parser.add_argument("--lr_power", type=float, default=1.0)

    parser.add_argument("--dataloader_num_workers", type=int, default=2)
    parser.add_argument("--use_8bit_adam", action="store_true")
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-8)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    parser.add_argument("--logging_dir", type=str, default="logs")
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--report_to", type=str, default="tensorboard")
    parser.add_argument("--mixed_precision", type=str, default=None, choices=["no", "fp16", "bf16"])
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--enable_xformers_memory_efficient_attention", action="store_true")
    parser.add_argument("--text_encoder_use_attention_mask", action="store_true")

    parser.add_argument("--mvtec_name", type=str)
    parser.add_argument("--mvtec_anamaly_name", type=str)

    parser.add_argument("--ua_normal_token_num", type=int, default=1)
    parser.add_argument("--ua_anomaly_token_num", type=int, default=4)
    parser.add_argument("--ua_normal_token_prefix", type=str, default="ob")
    parser.add_argument("--ua_anomaly_token_prefix", type=str, default="sks")
    parser.add_argument("--ua_initializer_token", type=str, default="defect")
    parser.add_argument("--ua_object_initializer_token", type=str, default="object")
    parser.add_argument("--ua_prompt_template_blend", type=str, default="a {ob_tokens} with {sks_tokens}")
    parser.add_argument("--ua_prompt_template_fg", type=str, default="{sks_tokens}")

    parser.add_argument("--num_frames", type=int, default=2)
    parser.add_argument("--struct_bottleneck_ratio", type=float, default=0.25)
    parser.add_argument(
        "--struct_interaction_strategy",
        type=str,
        default="temporal",
        choices=["temporal", "csa_diag", "csa_local", "temporal_csa_diag", "temporal_csa_local"],
    )
    parser.add_argument("--struct_csa_local_window", type=int, default=9)
    parser.add_argument("--struct_timestep_gate", action="store_true")
    parser.add_argument(
        "--struct_timestep_gate_target",
        type=str,
        default="csa",
        choices=["csa", "temporal", "both"],
    )
    parser.add_argument("--struct_timestep_gate_init_bias", type=float, default=0.0)
    parser.add_argument("--struct_timestep_gate_init_slope", type=float, default=0.0)
    parser.add_argument("--struct_adaptive_bottleneck", action="store_true")
    parser.add_argument("--struct_adaptive_min_ratio", type=float, default=0.125)
    parser.add_argument("--struct_adaptive_max_ratio", type=float, default=0.25)
    parser.add_argument("--struct_adaptive_init_ratio", type=float, default=0.25)
    parser.add_argument("--struct_adaptive_sharpness", type=float, default=12.0)
    parser.add_argument("--struct_adaptive_init_down_ratio", type=float, default=None)
    parser.add_argument("--struct_adaptive_init_mid_ratio", type=float, default=None)
    parser.add_argument("--struct_adaptive_init_up_ratio", type=float, default=None)
    parser.add_argument("--disable_zero_init_struct", action="store_true")
    parser.add_argument("--noise_mode", type=str, default="shared", choices=["shared", "independent"])
    parser.add_argument("--consistency_weight", type=float, default=0.2)
    parser.add_argument("--sample_keep_ratio", type=float, default=1.0)
    parser.add_argument("--include_good_as_anomaly", action="store_true")
    parser.add_argument("--good_keep_ratio", type=float, default=1.0 / 3.0)
    parser.add_argument(
        "--good_sample_fg_mode",
        type=str,
        default="full_image",
        choices=["empty_mask", "full_image"],
        help="How to construct FG stream for 'good' samples when include_good_as_anomaly is enabled.",
    )
    parser.add_argument("--blend_loss_weight", type=float, default=1.0)
    parser.add_argument("--fg_loss_weight", type=float, default=1.0)

    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()

    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    if args.num_frames < 2:
        raise ValueError(f"--num_frames must be >= 2, got {args.num_frames}")
    if args.struct_csa_local_window <= 0 or args.struct_csa_local_window % 2 == 0:
        raise ValueError(
            "--struct_csa_local_window must be a positive odd integer, "
            f"got {args.struct_csa_local_window}"
        )
    if args.struct_adaptive_bottleneck:
        if not (0.0 < args.struct_adaptive_min_ratio <= args.struct_adaptive_max_ratio <= 1.0):
            raise ValueError(
                "--struct_adaptive_min_ratio/--struct_adaptive_max_ratio must satisfy "
                f"0 < min <= max <= 1, got min={args.struct_adaptive_min_ratio}, "
                f"max={args.struct_adaptive_max_ratio}"
            )
        if not (
            args.struct_adaptive_min_ratio
            <= args.struct_adaptive_init_ratio
            <= args.struct_adaptive_max_ratio
        ):
            raise ValueError(
                "--struct_adaptive_init_ratio must satisfy min <= init <= max, "
                f"got init={args.struct_adaptive_init_ratio}, min={args.struct_adaptive_min_ratio}, "
                f"max={args.struct_adaptive_max_ratio}"
            )
        if args.struct_adaptive_sharpness <= 0.0:
            raise ValueError(
                f"--struct_adaptive_sharpness must be > 0, got {args.struct_adaptive_sharpness}"
            )
        for field_name in (
            "struct_adaptive_init_down_ratio",
            "struct_adaptive_init_mid_ratio",
            "struct_adaptive_init_up_ratio",
        ):
            field_value = getattr(args, field_name)
            if field_value is None:
                continue
            if not (args.struct_adaptive_min_ratio <= field_value <= args.struct_adaptive_max_ratio):
                raise ValueError(
                    f"--{field_name} must be in "
                    f"[{args.struct_adaptive_min_ratio}, {args.struct_adaptive_max_ratio}], got {field_value}"
                )
    else:
        if not (0.0 < args.struct_bottleneck_ratio <= 1.0):
            raise ValueError(
                f"--struct_bottleneck_ratio must be in (0,1], got {args.struct_bottleneck_ratio}"
            )
    if args.consistency_weight < 0.0:
        raise ValueError(f"--consistency_weight must be non-negative, got {args.consistency_weight}")
    if not (0.0 < args.sample_keep_ratio <= 1.0):
        raise ValueError(f"--sample_keep_ratio must be in (0, 1], got {args.sample_keep_ratio}")
    if args.include_good_as_anomaly and not (0.0 < args.good_keep_ratio <= 1.0):
        raise ValueError(f"--good_keep_ratio must be in (0, 1], got {args.good_keep_ratio}")
    if args.blend_loss_weight < 0.0 or args.fg_loss_weight < 0.0:
        raise ValueError(
            f"--blend_loss_weight and --fg_loss_weight must be non-negative, got "
            f"{args.blend_loss_weight} and {args.fg_loss_weight}"
        )
    if args.blend_loss_weight == 0.0 and args.fg_loss_weight == 0.0:
        raise ValueError("At least one of --blend_loss_weight/--fg_loss_weight must be > 0.")
    if args.checkpointing_steps < 0:
        raise ValueError(f"--checkpointing_steps must be >= 0, got {args.checkpointing_steps}")

    return args


def main(args):
    logging_dir = Path(args.output_dir, args.logging_dir)
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
    )

    if args.report_to == "wandb" and not is_wandb_available():
        raise ImportError("Install wandb to use --report_to=wandb")

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    if args.seed is not None:
        set_seed(args.seed)

    if accelerator.is_main_process:
        os.makedirs(args.output_dir, exist_ok=True)

    if args.tokenizer_name:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name, revision=args.revision, use_fast=False)
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="tokenizer",
            revision=args.revision,
            use_fast=False,
        )

    text_encoder_cls = import_model_class_from_model_name_or_path(args.pretrained_model_name_or_path, args.revision)
    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    text_encoder = text_encoder_cls.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="text_encoder",
        revision=args.revision,
    )

    mvtec_filter = parse_multi_value_arg(args.mvtec_name)
    anomaly_filter = parse_multi_value_arg(args.mvtec_anamaly_name)
    anomaly_records, anomaly_keys = build_anomaly_records_struct(
        args.instance_data_dir,
        mvtec_filter,
        anomaly_filter,
        require_single_product=True,
        sample_keep_ratio=args.sample_keep_ratio,
        include_good_as_anomaly=args.include_good_as_anomaly,
        good_keep_ratio=args.good_keep_ratio,
    )
    num_anomaly_categories = len(anomaly_keys)
    if num_anomaly_categories == 0:
        raise ValueError("No anomaly categories detected. Check --mvtec_name / --mvtec_anamaly_name.")

    ua_placeholder_token_ids = initialize_ua_tokens(
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        normal_token_prefix=args.ua_normal_token_prefix,
        anomaly_token_prefix=args.ua_anomaly_token_prefix,
        normal_token_num=args.ua_normal_token_num,
        anomaly_token_num=args.ua_anomaly_token_num,
        num_anomaly_categories=num_anomaly_categories,
        object_initializer=args.ua_object_initializer_token,
        defect_initializer=args.ua_initializer_token,
    )

    vae = AutoencoderKL.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="vae",
        revision=args.revision,
    )
    unet = UNet2DConditionModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="unet",
        revision=args.revision,
    )

    vae.requires_grad_(False)
    unet.requires_grad_(False)
    text_encoder.requires_grad_(False)

    if args.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            import xformers

            xformers_version = version.parse(xformers.__version__)
            if xformers_version == version.parse("0.0.16"):
                logger.warning("xFormers 0.0.16 may be unstable. Consider upgrading to >=0.0.17.")
            unet.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError("xformers is not available. Install it or disable the flag.")

    struct_attn_procs = build_unet_struct_attn_processors(
        unet,
        num_frames=args.num_frames,
        bottleneck_ratio=args.struct_bottleneck_ratio,
        zero_init=not args.disable_zero_init_struct,
        interaction_strategy=args.struct_interaction_strategy,
        csa_local_window=args.struct_csa_local_window,
        timestep_gate_enabled=args.struct_timestep_gate,
        timestep_gate_target=args.struct_timestep_gate_target,
        timestep_gate_init_bias=args.struct_timestep_gate_init_bias,
        timestep_gate_init_slope=args.struct_timestep_gate_init_slope,
        adaptive_bottleneck=args.struct_adaptive_bottleneck,
        adaptive_min_ratio=args.struct_adaptive_min_ratio,
        adaptive_max_ratio=args.struct_adaptive_max_ratio,
        adaptive_init_ratio=args.struct_adaptive_init_ratio,
        adaptive_sharpness=args.struct_adaptive_sharpness,
        adaptive_init_down_ratio=args.struct_adaptive_init_down_ratio,
        adaptive_init_mid_ratio=args.struct_adaptive_init_mid_ratio,
        adaptive_init_up_ratio=args.struct_adaptive_init_up_ratio,
    )
    unet.set_attn_processor(struct_attn_procs)
    struct_attn_layers = AttnProcsLayers(unet.attn_processors)

    train_token_embeddings = len(ua_placeholder_token_ids) > 0
    token_embedding_param = None
    if train_token_embeddings:
        token_embedding_param = text_encoder.get_input_embeddings().weight
        token_embedding_param.requires_grad_(True)

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    unet.to(accelerator.device, dtype=weight_dtype)
    vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to(accelerator.device, dtype=weight_dtype)
    ratio_total, ratio_cast, _ = force_ratio_logit_fp32(struct_attn_layers)
    if ratio_total > 0:
        logger.info(
            "  Forced ratio_logit params to fp32 after dtype cast: %d/%d converted.",
            ratio_cast,
            ratio_total,
        )

    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )
        args.ua_token_embedding_learning_rate = (
            args.ua_token_embedding_learning_rate
            * args.gradient_accumulation_steps
            * args.train_batch_size
            * accelerator.num_processes
        )

    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb

            optimizer_class = bnb.optim.AdamW8bit
            logger.info("Using bitsandbytes AdamW8bit optimizer.")
        except ImportError:
            logger.warning(
                "bitsandbytes is not installed. Falling back to torch.optim.AdamW. "
                "Install bitsandbytes to enable --use_8bit_adam."
            )
            optimizer_class = torch.optim.AdamW
    else:
        optimizer_class = torch.optim.AdamW

    optimizer_param_groups = [{"params": struct_attn_layers.parameters(), "lr": args.learning_rate}]
    if train_token_embeddings and token_embedding_param is not None:
        optimizer_param_groups.append(
            {
                "params": [token_embedding_param],
                "lr": args.ua_token_embedding_learning_rate,
                "weight_decay": 0.0,
            }
        )

    optimizer = optimizer_class(
        optimizer_param_groups,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    train_dataset = DreamBoothDataset(
        instance_data_root=args.instance_data_dir,
        instance_prompt=args.instance_prompt,
        class_data_root=None,
        class_prompt=None,
        class_num=None,
        tokenizer=tokenizer,
        size=args.resolution,
        center_crop=args.center_crop,
        encoder_hidden_states=None,
        instance_prompt_encoder_hidden_states=None,
        tokenizer_max_length=None,
        mvtec_name=args.mvtec_name,
        mvtec_anamaly_name=args.mvtec_anamaly_name,
        anomaly_records=anomaly_records,
        anomaly_keys=anomaly_keys,
        ua_normal_token_num=args.ua_normal_token_num,
        ua_anomaly_token_num=args.ua_anomaly_token_num,
        ua_prompt_template_blend=args.ua_prompt_template_blend,
        ua_prompt_template_fg=args.ua_prompt_template_fg,
        ua_normal_token_prefix=args.ua_normal_token_prefix,
        ua_anomaly_token_prefix=args.ua_anomaly_token_prefix,
        good_sample_fg_mode=args.good_sample_fg_mode,
    )

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=lambda examples: collate_fn(examples, with_prior_preservation=False),
        num_workers=args.dataloader_num_workers,
    )

    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * args.gradient_accumulation_steps,
        num_training_steps=args.max_train_steps * args.gradient_accumulation_steps,
        num_cycles=args.lr_num_cycles,
        power=args.lr_power,
    )

    if train_token_embeddings:
        text_encoder, struct_attn_layers, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
            text_encoder, struct_attn_layers, optimizer, train_dataloader, lr_scheduler
        )
    else:
        struct_attn_layers, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
            struct_attn_layers, optimizer, train_dataloader, lr_scheduler
        )
    ratio_total, ratio_cast, ratio_state_cast = force_ratio_logit_fp32(
        accelerator.unwrap_model(struct_attn_layers), optimizer
    )
    if ratio_total > 0:
        logger.info(
            "  Enforced ratio_logit fp32 after accelerator.prepare: params %d/%d converted, optimizer states %d cast.",
            ratio_cast,
            ratio_total,
            ratio_state_cast,
        )

    if train_token_embeddings:
        embedding_param = accelerator.unwrap_model(text_encoder).get_input_embeddings().weight
        token_embedding_param = embedding_param
        placeholder_ids_tensor = torch.tensor(
            ua_placeholder_token_ids,
            device=embedding_param.device,
            dtype=torch.long,
        )
        mask_vector = torch.zeros(
            embedding_param.shape[0],
            dtype=embedding_param.dtype,
            device=embedding_param.device,
        )
        mask_vector[placeholder_ids_tensor] = 1.0
        mask_matrix = mask_vector.unsqueeze(1)

        def embedding_grad_mask(grad, mask=mask_matrix):
            if grad is None:
                return grad
            mask_local = mask
            if mask_local.dtype != grad.dtype or mask_local.device != grad.device:
                mask_local = mask.to(device=grad.device, dtype=grad.dtype)
            return grad * mask_local

        embedding_param.register_hook(embedding_grad_mask)

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    if accelerator.is_main_process:
        accelerator.init_trackers("dual-struct-attn", config=vars(args))

    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    trainable_struct_params = count_trainable_params(accelerator.unwrap_model(struct_attn_layers))

    logger.info("***** Running training *****")
    logger.info("  Num examples = %s", len(train_dataset))
    logger.info("  Num batches each epoch = %s", len(train_dataloader))
    logger.info("  Num Epochs = %s", args.num_train_epochs)
    logger.info("  Instantaneous batch size per device = %s", args.train_batch_size)
    logger.info("  Total train batch size = %s", total_batch_size)
    logger.info("  Gradient Accumulation steps = %s", args.gradient_accumulation_steps)
    logger.info("  Total optimization steps = %s", args.max_train_steps)
    logger.info("  Trainable structural-attn params = %s", f"{trainable_struct_params:,}")
    logger.info(
        "  Interaction strategy = %s | csa_local_window = %d | timestep_gate = %s (%s)",
        args.struct_interaction_strategy,
        args.struct_csa_local_window,
        str(args.struct_timestep_gate),
        args.struct_timestep_gate_target,
    )
    if args.struct_adaptive_bottleneck:
        logger.info(
            "  Noise mode = %s | consistency weight = %.4f | bottleneck mode = adaptive "
            "(min=%.3f max=%.3f init=%.3f sharp=%.2f)",
            args.noise_mode,
            args.consistency_weight,
            args.struct_adaptive_min_ratio,
            args.struct_adaptive_max_ratio,
            args.struct_adaptive_init_ratio,
            args.struct_adaptive_sharpness,
        )
    else:
        logger.info(
            "  Noise mode = %s | consistency weight = %.4f | bottleneck mode = manual (ratio=%.3f)",
            args.noise_mode,
            args.consistency_weight,
            args.struct_bottleneck_ratio,
        )
    logger.info(
        "  Sample keep ratio = %.3f | denoise weights (blend=%.3f, fg=%.3f)",
        args.sample_keep_ratio,
        args.blend_loss_weight,
        args.fg_loss_weight,
    )
    if args.checkpointing_steps == 0:
        logger.info("  Checkpointing disabled (checkpointing_steps=0)")

    global_step = 0
    first_epoch = 0

    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            dirs = [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.resume_from_checkpoint = None
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(args.output_dir, path))
            ratio_total, ratio_cast, ratio_state_cast = force_ratio_logit_fp32(
                accelerator.unwrap_model(struct_attn_layers), optimizer
            )
            if ratio_total > 0:
                logger.info(
                    "  Re-enforced ratio_logit fp32 after checkpoint load: params %d/%d converted, optimizer states %d cast.",
                    ratio_cast,
                    ratio_total,
                    ratio_state_cast,
                )
            global_step = int(path.split("-")[1])

            resume_global_step = global_step * args.gradient_accumulation_steps
            first_epoch = global_step // num_update_steps_per_epoch
            resume_step = resume_global_step % (num_update_steps_per_epoch * args.gradient_accumulation_steps)

    from tqdm.auto import tqdm

    progress_bar = tqdm(range(global_step, args.max_train_steps), disable=not accelerator.is_local_main_process)
    progress_bar.set_description("Steps")

    for epoch in range(first_epoch, args.num_train_epochs):
        struct_attn_layers.train()
        for step, batch in enumerate(train_dataloader):
            if args.resume_from_checkpoint and epoch == first_epoch and step < resume_step:
                if step % args.gradient_accumulation_steps == 0:
                    progress_bar.update(1)
                continue

            with accelerator.accumulate(struct_attn_layers):
                pixel_value_blends = batch["pixel_value_blends"].to(dtype=weight_dtype)
                pixel_value_fgs = batch["pixel_value_fgs"].to(dtype=weight_dtype)

                model_input_blend = vae.encode(pixel_value_blends).latent_dist.sample()
                model_input_blend = model_input_blend * vae.config.scaling_factor
                model_input_fg = vae.encode(pixel_value_fgs).latent_dist.sample()
                model_input_fg = model_input_fg * vae.config.scaling_factor

                unet_dtype = next(unet.parameters()).dtype
                model_input_blend = model_input_blend.to(dtype=unet_dtype)
                model_input_fg = model_input_fg.to(dtype=unet_dtype)

                if args.noise_mode == "shared":
                    noise_blend = torch.randn_like(model_input_blend)
                    noise_fg = noise_blend.clone()
                else:
                    noise_blend = torch.randn_like(model_input_blend)
                    noise_fg = torch.randn_like(model_input_fg)

                bsz = model_input_blend.shape[0]
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (bsz,),
                    device=model_input_blend.device,
                ).long()

                noisy_model_input_blend = noise_scheduler.add_noise(model_input_blend, noise_blend, timesteps)
                noisy_model_input_fg = noise_scheduler.add_noise(model_input_fg, noise_fg, timesteps)
                noisy_model_input_blend = noisy_model_input_blend.to(dtype=unet_dtype)
                noisy_model_input_fg = noisy_model_input_fg.to(dtype=unet_dtype)

                noisy_model_input = torch.stack([noisy_model_input_blend, noisy_model_input_fg], dim=1)
                noisy_model_input = noisy_model_input.reshape(
                    bsz * 2,
                    noisy_model_input.shape[2],
                    noisy_model_input.shape[3],
                    noisy_model_input.shape[4],
                )

                noise = torch.stack([noise_blend, noise_fg], dim=1)
                noise = noise.reshape(bsz * 2, noise.shape[2], noise.shape[3], noise.shape[4])

                model_input = torch.stack([model_input_blend, model_input_fg], dim=1)
                model_input = model_input.reshape(
                    bsz * 2,
                    model_input.shape[2],
                    model_input.shape[3],
                    model_input.shape[4],
                )

                encoder_hidden_states_blend = encode_prompt(
                    text_encoder,
                    batch["input_id_blends"],
                    batch["attention_mask_blend"],
                    text_encoder_use_attention_mask=args.text_encoder_use_attention_mask,
                )
                encoder_hidden_states_fg = encode_prompt(
                    text_encoder,
                    batch["input_id_fgs"],
                    batch["attention_mask_fg"],
                    text_encoder_use_attention_mask=args.text_encoder_use_attention_mask,
                )
                encoder_hidden_states = torch.stack([encoder_hidden_states_blend, encoder_hidden_states_fg], dim=1)
                encoder_hidden_states = encoder_hidden_states.reshape(
                    bsz * 2,
                    encoder_hidden_states.shape[2],
                    encoder_hidden_states.shape[3],
                )
                encoder_hidden_states = encoder_hidden_states.to(dtype=unet_dtype)

                timesteps_2 = timesteps[:, None].repeat(1, 2).reshape(-1)
                cross_attention_kwargs = {
                    "interaction_timestep": timesteps_2,
                    "interaction_num_train_timesteps": int(noise_scheduler.config.num_train_timesteps),
                }

                model_pred = unet(
                    noisy_model_input,
                    timesteps_2,
                    encoder_hidden_states,
                    cross_attention_kwargs=cross_attention_kwargs,
                ).sample

                if model_pred.shape[1] == 6:
                    model_pred, _ = torch.chunk(model_pred, 2, dim=1)

                if noise_scheduler.config.prediction_type == "epsilon":
                    target = noise
                elif noise_scheduler.config.prediction_type == "v_prediction":
                    target = noise_scheduler.get_velocity(model_input, noise, timesteps_2)
                else:
                    raise ValueError(f"Unknown prediction type {noise_scheduler.config.prediction_type}")

                pred_pair = model_pred.reshape(
                    bsz,
                    2,
                    model_pred.shape[1],
                    model_pred.shape[2],
                    model_pred.shape[3],
                )
                target_pair = target.reshape(
                    bsz,
                    2,
                    target.shape[1],
                    target.shape[2],
                    target.shape[3],
                )
                blend_denoise_loss = F.mse_loss(
                    pred_pair[:, 0].float(),
                    target_pair[:, 0].float(),
                    reduction="mean",
                )
                fg_denoise_loss = F.mse_loss(
                    pred_pair[:, 1].float(),
                    target_pair[:, 1].float(),
                    reduction="mean",
                )
                denoise_loss = (
                    args.blend_loss_weight * blend_denoise_loss
                    + args.fg_loss_weight * fg_denoise_loss
                )
                loss = denoise_loss

                consistency_loss = torch.zeros((), device=denoise_loss.device, dtype=denoise_loss.dtype)
                if args.consistency_weight > 0.0:
                    gt_mask = batch["gt"].to(device=model_pred.device, dtype=model_pred.dtype)
                    latent_mask = F.interpolate(
                        gt_mask,
                        size=(model_pred.shape[2], model_pred.shape[3]),
                        mode="nearest",
                    )
                    outside_mask = 1.0 - latent_mask
                    stream_diff = pred_pair[:, 0] - pred_pair[:, 1]
                    consistency_loss = ((stream_diff.float() ** 2) * outside_mask.float()).mean()
                    loss = loss + args.consistency_weight * consistency_loss

                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    params_to_clip = [p for p in struct_attn_layers.parameters() if p.requires_grad]
                    if train_token_embeddings and token_embedding_param is not None:
                        params_to_clip.append(token_embedding_param)
                    accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                if (
                    accelerator.is_main_process
                    and args.checkpointing_steps > 0
                    and global_step % args.checkpointing_steps == 0
                ):
                    if args.checkpoints_total_limit is not None:
                        checkpoints = [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint")]
                        checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))
                        if len(checkpoints) >= args.checkpoints_total_limit:
                            num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                            removing_checkpoints = checkpoints[:num_to_remove]
                            for removing_checkpoint in removing_checkpoints:
                                shutil.rmtree(os.path.join(args.output_dir, removing_checkpoint))

                    save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                    accelerator.save_state(save_path)
                    logger.info("Saved state to %s", save_path)

            logs = {
                "loss": loss.detach().item(),
                "denoise_loss": denoise_loss.detach().item(),
                "blend_denoise_loss": blend_denoise_loss.detach().item(),
                "fg_denoise_loss": fg_denoise_loss.detach().item(),
                "consistency_loss": consistency_loss.detach().item(),
                "lr": lr_scheduler.get_last_lr()[0],
            }
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            if global_step >= args.max_train_steps:
                break

        if global_step >= args.max_train_steps:
            break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        save_root = Path(args.output_dir)
        save_root.mkdir(parents=True, exist_ok=True)

        torch.save(
            accelerator.unwrap_model(struct_attn_layers).state_dict(),
            save_root / "struct_attn_processors.bin",
        )

        if train_token_embeddings:
            embedding_layer = accelerator.unwrap_model(text_encoder).get_input_embeddings().weight
            placeholder_ids_tensor = torch.tensor(
                ua_placeholder_token_ids,
                dtype=torch.long,
                device=embedding_layer.device,
            )
            learned_embeddings = embedding_layer.index_select(0, placeholder_ids_tensor).detach().cpu()
            token_strings = tokenizer.convert_ids_to_tokens(list(ua_placeholder_token_ids))
            torch.save(
                {
                    "placeholder_token_ids": list(ua_placeholder_token_ids),
                    "placeholder_tokens": token_strings,
                    "embeddings": learned_embeddings,
                },
                save_root / "ua_embeddings.pt",
            )

        metadata = {
            "base_model": args.pretrained_model_name_or_path,
            "revision": args.revision,
            "struct_attn": {
                "num_frames": args.num_frames,
                "interaction_strategy": args.struct_interaction_strategy,
                "csa_local_window": args.struct_csa_local_window,
                "timestep_gate_enabled": args.struct_timestep_gate,
                "timestep_gate_target": args.struct_timestep_gate_target,
                "timestep_gate_init_bias": args.struct_timestep_gate_init_bias,
                "timestep_gate_init_slope": args.struct_timestep_gate_init_slope,
                "adaptive_bottleneck": args.struct_adaptive_bottleneck,
                "bottleneck_ratio": args.struct_bottleneck_ratio,
                "adaptive_min_ratio": args.struct_adaptive_min_ratio,
                "adaptive_max_ratio": args.struct_adaptive_max_ratio,
                "adaptive_init_ratio": args.struct_adaptive_init_ratio,
                "adaptive_sharpness": args.struct_adaptive_sharpness,
                "adaptive_init_down_ratio": args.struct_adaptive_init_down_ratio,
                "adaptive_init_mid_ratio": args.struct_adaptive_init_mid_ratio,
                "adaptive_init_up_ratio": args.struct_adaptive_init_up_ratio,
                "zero_init": not args.disable_zero_init_struct,
                "noise_mode": args.noise_mode,
                "consistency_weight": args.consistency_weight,
                "sample_keep_ratio": args.sample_keep_ratio,
                "include_good_as_anomaly": args.include_good_as_anomaly,
                "good_keep_ratio": args.good_keep_ratio,
                "good_sample_fg_mode": args.good_sample_fg_mode,
                "blend_loss_weight": args.blend_loss_weight,
                "fg_loss_weight": args.fg_loss_weight,
            },
            "num_anomaly_categories": num_anomaly_categories,
            "anomaly_keys": [list(item) for item in anomaly_keys],
            "ua": {
                "normal_token_num": args.ua_normal_token_num,
                "anomaly_token_num": args.ua_anomaly_token_num,
                "normal_prefix": args.ua_normal_token_prefix,
                "anomaly_prefix": args.ua_anomaly_token_prefix,
                "blend_template": args.ua_prompt_template_blend,
                "fg_template": args.ua_prompt_template_fg,
            },
        }
        with open(save_root / "struct_attn_metadata.json", "w", encoding="utf-8") as fp:
            json.dump(metadata, fp, ensure_ascii=False, indent=2)

        logger.info("Saved structural attention weights to %s", str(save_root / "struct_attn_processors.bin"))

    accelerator.end_training()


if __name__ == "__main__":
    args = parse_args()
    main(args)
