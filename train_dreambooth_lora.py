#!/usr/bin/env python
# coding=utf-8
# Copyright 2023 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and

import argparse
import gc
import hashlib
import itertools
import logging
import math
import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from huggingface_hub import create_repo, upload_folder
from packaging import version
from PIL import Image
from PIL.ImageOps import exif_transpose
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import AutoTokenizer, PretrainedConfig

import diffusers
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    DiffusionPipeline,
    DPMSolverMultistepScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from diffusers.loaders import AttnProcsLayers, LoraLoaderMixin
from diffusers.models.attention_processor import (
    AttnAddedKVProcessor,
    AttnAddedKVProcessor2_0,
    LoRAAttnAddedKVProcessor,
    LoRAAttnProcessor,
    LoRAAttnProcessor2_0,
    SlicedAttnAddedKVProcessor,
)
from diffusers.optimization import get_scheduler
from diffusers.utils import TEXT_ENCODER_ATTN_MODULE, check_min_version, is_wandb_available
from diffusers.utils.import_utils import is_xformers_available
import einops

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.18.0")

logger = get_logger(__name__)


def parse_multi_value_arg(value):
    """Return a list of values unless argument is None or 'all'."""
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() == "all":
            return None
        return [item.strip() for item in stripped.split(",") if item.strip()]
    if isinstance(value, (list, tuple)):
        result = [str(item).strip() for item in value if str(item).strip()]
        return result or None
    return None


def build_anomaly_records(
    instance_root,
    mvtec_names=None,
    mvtec_anomaly_names=None,
    require_single_product=True,
):
    """Collect image paths and anomaly labels based on MVTEC folder structure."""
    root = Path(instance_root)
    if not root.exists():
        raise FileNotFoundError(f"Instance data dir '{instance_root}' does not exist.")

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
            if anomaly_name == "good":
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

            limit = max(len(file_names) // 3, 1)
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
                    }
                )

    if require_single_product and len(selected_products) > 1:
        raise ValueError(
            "Single-product mode detected multiple MVTEC categories. "
            "Please pass only one name via --mvtec_name."
        )

    return records, anomaly_keys


def format_ua_prompt(template, ob_tokens, sks_tokens):
    """Fill UA prompt template placeholders."""
    ob_sequence = " ".join(ob_tokens)
    sks_sequence = " ".join(sks_tokens)

    if template is None:
        return f"a {ob_sequence} with {sks_sequence}".strip()

    prompt = template.replace("{ob_tokens}", ob_sequence).replace("{sks_tokens}", sks_sequence)
    return prompt


def initialize_ua_tokens(
    tokenizer,
    text_encoder,
    normal_token_prefix,
    anomaly_token_prefix,
    normal_token_num,
    anomaly_token_num,
    num_anomaly_categories,
    object_initializer,
    defect_initializer,
):
    """Add UA placeholder tokens and initialize their embeddings."""

    if num_anomaly_categories < 1:
        raise ValueError("At least one anomaly category is required for UA token initialization.")

    normal_tokens = [f"{normal_token_prefix}{i}" for i in range(1, normal_token_num + 1)]
    anomaly_tokens = [
        f"{anomaly_token_prefix}{i}"
        for i in range(1, anomaly_token_num * num_anomaly_categories + 1)
    ]

    placeholder_tokens = normal_tokens + anomaly_tokens
    if not placeholder_tokens:
        return []

    num_added_tokens = tokenizer.add_tokens(placeholder_tokens)
    if num_added_tokens != len(placeholder_tokens):
        raise ValueError(
            "Tokenizer already contains some UA placeholder tokens. Please use a different prefix or clean the tokenizer cache."
        )

    text_encoder.resize_token_embeddings(len(tokenizer))
    token_embeds = text_encoder.get_input_embeddings().weight.data

    object_ids = tokenizer.encode(object_initializer, add_special_tokens=False)
    defect_ids = tokenizer.encode(defect_initializer, add_special_tokens=False)
    if not object_ids or not defect_ids:
        raise ValueError(
            "Initializer tokens must exist in the tokenizer vocabulary."
        )

    object_emb_id = object_ids[0]
    defect_emb_id = defect_ids[0]
    placeholder_token_ids = tokenizer.convert_tokens_to_ids(placeholder_tokens)

    with torch.no_grad():
        for idx, token_id in enumerate(placeholder_token_ids):
            if idx < len(normal_tokens):
                token_embeds[token_id] = token_embeds[object_emb_id].clone()
            else:
                token_embeds[token_id] = token_embeds[defect_emb_id].clone()

    return placeholder_token_ids


def save_model_card(
    repo_id: str,
    images=None,
    base_model=str,
    train_text_encoder=False,
    prompt=str,
    repo_folder=None,
    pipeline: DiffusionPipeline = None,
):
    img_str = ""
    for i, image in enumerate(images):
        image.save(os.path.join(repo_folder, f"image_{i}.png"))
        img_str += f"![img_{i}](./image_{i}.png)\n"

    yaml = f"""
---
license: creativeml-openrail-m
base_model: {base_model}
instance_prompt: {prompt}
tags:
- {'stable-diffusion' if isinstance(pipeline, StableDiffusionPipeline) else 'if'}
- {'stable-diffusion-diffusers' if isinstance(pipeline, StableDiffusionPipeline) else 'if-diffusers'}
- text-to-image
- diffusers
- lora
inference: true
---
    """
    model_card = f"""
# LoRA DreamBooth - {repo_id}

These are LoRA adaption weights for {base_model}. The weights were trained on {prompt} using [DreamBooth](https://dreambooth.github.io/). You can find some example images in the following. \n
{img_str}

LoRA for the text encoder was enabled: {train_text_encoder}.
"""
    with open(os.path.join(repo_folder, "README.md"), "w") as f:
        f.write(yaml + model_card)


def import_model_class_from_model_name_or_path(pretrained_model_name_or_path: str, revision: str):
    text_encoder_config = PretrainedConfig.from_pretrained(
        pretrained_model_name_or_path,
        subfolder="text_encoder",
        revision=revision,
    )
    model_class = text_encoder_config.architectures[0]

    if model_class == "CLIPTextModel":
        from transformers import CLIPTextModel

        return CLIPTextModel
    elif model_class == "RobertaSeriesModelWithTransformation":
        from diffusers.pipelines.alt_diffusion.modeling_roberta_series import RobertaSeriesModelWithTransformation

        return RobertaSeriesModelWithTransformation
    elif model_class == "T5EncoderModel":
        from transformers import T5EncoderModel

        return T5EncoderModel
    else:
        raise ValueError(f"{model_class} is not supported.")


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        required=True,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=None,
        help="Pretrained tokenizer name or path if not the same as model_name",
    )
    parser.add_argument(
        "--instance_data_dir",
        type=str,
        default=None,
        required=True,
        help="A folder containing the training data of instance images.",
    )
    parser.add_argument(
        "--class_data_dir",
        type=str,
        default=None,
        required=False,
        help="A folder containing the training data of class images.",
    )
    parser.add_argument(
        "--instance_prompt",
        type=str,
        default=None,
        required=True,
        help="The prompt with identifier specifying the instance",
    )
    parser.add_argument(
        "--class_prompt",
        type=str,
        default=None,
        help="The prompt to specify images in the same class as provided instance images.",
    )
    parser.add_argument(
        "--validation_prompt",
        type=str,
        default=None,
        help="A prompt that is used during validation to verify that the model is learning.",
    )
    parser.add_argument(
        "--num_validation_images",
        type=int,
        default=4,
        help="Number of images that should be generated during validation with `validation_prompt`.",
    )
    parser.add_argument(
        "--validation_epochs",
        type=int,
        default=50,
        help=(
            "Run dreambooth validation every X epochs. Dreambooth validation consists of running the prompt"
            " `args.validation_prompt` multiple times: `args.num_validation_images`."
        ),
    )
    parser.add_argument(
        "--with_prior_preservation",
        default=False,
        action="store_true",
        help="Flag to add prior preservation loss.",
    )
    parser.add_argument("--prior_loss_weight", type=float, default=1.0, help="The weight of prior preservation loss.")
    parser.add_argument(
        "--num_class_images",
        type=int,
        default=100,
        help=(
            "Minimal class images for prior preservation loss. If there are not enough images already present in"
            " class_data_dir, additional images will be sampled with class_prompt."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="lora-dreambooth-model",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help=(
            "The resolution for input images, all the images in the train/validation dataset will be resized to this"
            " resolution"
        ),
    )
    parser.add_argument(
        "--center_crop",
        default=False,
        action="store_true",
        help=(
            "Whether to center crop the input images to the resolution. If not set, the images will be randomly"
            " cropped. The images will be resized to the resolution first before cropping."
        ),
    )
    parser.add_argument(
        "--train_text_encoder",
        action="store_true",
        help="Whether to train the text encoder. If set, the text encoder should be float32 precision.",
    )
    parser.add_argument(
        "--train_batch_size", type=int, default=4, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument(
        "--sample_batch_size", type=int, default=4, help="Batch size (per device) for sampling images."
    )
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=1000,
        help=(
            "Save a checkpoint of the training state every X updates. These checkpoints can be used both as final"
            " checkpoints in case they are better than the last checkpoint, and are also suitable for resuming"
            " training using `--resume_from_checkpoint`."
        ),
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,
        help=("Max number of checkpoints to store."),
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-4,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=500, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--lr_num_cycles",
        type=int,
        default=1,
        help="Number of hard resets of the lr in cosine_with_restarts scheduler.",
    )
    parser.add_argument("--lr_power", type=float, default=1.0, help="Power factor of the polynomial scheduler.")
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=2,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    parser.add_argument(
        "--use_8bit_adam", action="store_true", help="Whether or not to use 8-bit Adam from bitsandbytes."
    )
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument("--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub.")
    parser.add_argument("--hub_token", type=str, default=None, help="The token to use to push to the Model Hub.")
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default=None,
        help="The name of the repository to keep in sync with the local `output_dir`.",
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see"
            " https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices"
        ),
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`'
            ' (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.'
        ),
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument(
        "--prior_generation_precision",
        type=str,
        default=None,
        choices=["no", "fp32", "fp16", "bf16"],
        help=(
            "Choose prior generation precision between fp32, fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to  fp16 if a GPU is available else fp32."
        ),
    )
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")
    parser.add_argument(
        "--enable_xformers_memory_efficient_attention", action="store_true", help="Whether or not to use xformers."
    )
    parser.add_argument(
        "--pre_compute_text_embeddings",
        action="store_true",
        help="Whether or not to pre-compute text embeddings. If text embeddings are pre-computed, the text encoder will not be kept in memory during training and will leave more GPU memory available for training the rest of the model. This is not compatible with `--train_text_encoder`.",
    )
    parser.add_argument(
        "--tokenizer_max_length",
        type=int,
        default=None,
        required=False,
        help="The maximum length of the tokenizer. If not set, will default to the tokenizer's max length.",
    )
    parser.add_argument(
        "--text_encoder_use_attention_mask",
        action="store_true",
        required=False,
        help="Whether to use attention mask for the text encoder",
    )
    parser.add_argument(
        "--validation_images",
        required=False,
        default=None,
        nargs="+",
        help="Optional set of images to use for validation. Used when the target pipeline takes an initial image as input such as when training image variation or superresolution.",
    )
    parser.add_argument(
        "--class_labels_conditioning",
        required=False,
        default=None,
        help="The optional `class_label` conditioning to pass to the unet, available values are `timesteps`.",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=4,
        help=("The dimension of the LoRA update matrices."),
    )
    parser.add_argument(
        "--mvtec_name",
        type=str,
        help="Comma-separated MVTEC product names to include (use 'all' for every category).",
    )
    parser.add_argument(
        "--mvtec_anamaly_name",
        type=str,
        help="Comma-separated MVTEC anomaly types to include (use 'all' for every anomaly).",
    )
    parser.add_argument(
        "--ua_normal_token_num",
        type=int,
        default=1,
        help="Number of UA normal placeholder tokens (e.g., ob1 ... obN).",
    )
    parser.add_argument(
        "--ua_anomaly_token_num",
        type=int,
        default=4,
        help="Number of UA anomaly tokens per defect category (e.g., sks1..sks4).",
    )
    parser.add_argument(
        "--ua_normal_token_prefix",
        type=str,
        default="ob",
        help="Prefix for UA normal placeholder tokens.",
    )
    parser.add_argument(
        "--ua_anomaly_token_prefix",
        type=str,
        default="sks",
        help="Prefix for UA anomaly placeholder tokens.",
    )
    parser.add_argument(
        "--ua_initializer_token",
        type=str,
        default="defect",
        help="Existing tokenizer token used to initialize anomaly embeddings.",
    )
    parser.add_argument(
        "--ua_object_initializer_token",
        type=str,
        default="object",
        help="Existing tokenizer token used to initialize normal embeddings.",
    )
    parser.add_argument(
        "--ua_prompt_template_blend",
        type=str,
        default="a {ob_tokens} with {sks_tokens}",
        help="Prompt template for blend stream. Use {ob_tokens} and {sks_tokens} placeholders.",
    )
    parser.add_argument(
        "--ua_prompt_template_fg",
        type=str,
        default="{sks_tokens}",
        help="Prompt template for foreground stream. Use {sks_tokens} placeholder.",
    )
    parser.add_argument(
        "--ua_token_embedding_learning_rate",
        type=float,
        default=4e-5,
        help="Learning rate dedicated to UA placeholder token embeddings.",
    )

    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()

    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    if args.with_prior_preservation:
        if args.class_data_dir is None:
            raise ValueError("You must specify a data directory for class images.")
        if args.class_prompt is None:
            raise ValueError("You must specify prompt for class images.")
    else:
        # logger is not available yet
        if args.class_data_dir is not None:
            warnings.warn("You need not use --class_data_dir without --with_prior_preservation.")
        if args.class_prompt is not None:
            warnings.warn("You need not use --class_prompt without --with_prior_preservation.")

    if args.train_text_encoder and args.pre_compute_text_embeddings:
        raise ValueError("`--train_text_encoder` cannot be used with `--pre_compute_text_embeddings`")

    if args.pre_compute_text_embeddings:
        raise ValueError("UA multi-defect training does not support pre-computed text embeddings.")

    if args.train_text_encoder:
        warnings.warn(
            "Disabling --train_text_encoder; UA mode only trains placeholder embeddings.",
            stacklevel=2,
        )
        args.train_text_encoder = False

    return args


class DreamBoothDataset(Dataset):
    """
    A dataset to prepare the instance and class images with the prompts for fine-tuning the model.
    It pre-processes the images and the tokenizes prompts.
    """

    def __init__(
        self,
        instance_data_root,
        instance_prompt,
        tokenizer,
        class_data_root=None,
        class_prompt=None,
        class_num=None,
        size=512,
        center_crop=False,
        encoder_hidden_states=None,
        instance_prompt_encoder_hidden_states=None,
        tokenizer_max_length=None,
        mvtec_name=None,
        mvtec_anamaly_name=None,
        anomaly_records=None,
        anomaly_keys=None,
        ua_normal_token_num=1,
        ua_anomaly_token_num=4,
        ua_prompt_template_blend="a {ob_tokens} with {sks_tokens}",
        ua_prompt_template_fg="{sks_tokens}",
        ua_normal_token_prefix="ob",
        ua_anomaly_token_prefix="sks",
        good_sample_fg_mode="empty_mask",
    ):
        self.size = size
        self.center_crop = center_crop
        self.tokenizer = tokenizer
        self.encoder_hidden_states = encoder_hidden_states
        self.instance_prompt_encoder_hidden_states = instance_prompt_encoder_hidden_states
        self.tokenizer_max_length = tokenizer_max_length
        self.ua_normal_token_num = ua_normal_token_num
        self.ua_anomaly_token_num = ua_anomaly_token_num
        self.ua_prompt_template_blend = ua_prompt_template_blend
        self.ua_prompt_template_fg = ua_prompt_template_fg
        self.ua_normal_token_prefix = ua_normal_token_prefix
        self.ua_anomaly_token_prefix = ua_anomaly_token_prefix
        self.good_sample_fg_mode = str(good_sample_fg_mode).strip().lower()
        if self.good_sample_fg_mode not in {"empty_mask", "full_image"}:
            raise ValueError(
                f"Unsupported good_sample_fg_mode='{good_sample_fg_mode}'. "
                "Expected one of: empty_mask, full_image"
            )

        if instance_data_root is None:
            warnings.warn(
                "`instance_data_root` was not provided; defaulting to '/path/to/mvtec_anomaly_detection'. "
                "Set --instance_data_dir to your MVTEC root to avoid this warning."
            )
            self.instance_data_root = "/path/to/mvtec_anomaly_detection"
        else:
            self.instance_data_root = os.fspath(instance_data_root)
        if not os.path.isdir(self.instance_data_root):
            raise FileNotFoundError(
                f"Instance data root '{self.instance_data_root}' does not exist. "
                "Please set --instance_data_dir to a valid MVTEC dataset path."
            )
        mvtec_filter = parse_multi_value_arg(mvtec_name)
        anomaly_filter = parse_multi_value_arg(mvtec_anamaly_name)
        if anomaly_records is None:
            anomaly_records, anomaly_keys = build_anomaly_records(
                self.instance_data_root,
                mvtec_filter,
                anomaly_filter,
            )

        if not anomaly_records:
            raise ValueError(
                "No anomaly samples were found for the provided MVTEC filters."
            )

        self.records = anomaly_records
        self.anomaly_keys = anomaly_keys or []
        self.num_instance_images = len(self.records)
        self.instance_prompt = instance_prompt
        self._length = self.num_instance_images
        self.num_anomaly_categories = (
            len(self.anomaly_keys) if self.anomaly_keys else len({r["label"] for r in self.records})
        )

        if class_data_root is not None:
            self.class_data_root = Path(class_data_root)
            self.class_data_root.mkdir(parents=True, exist_ok=True)
            self.class_images_path = list(self.class_data_root.iterdir())
            if class_num is not None:
                self.num_class_images = min(len(self.class_images_path), class_num)
            else:
                self.num_class_images = len(self.class_images_path)
            self._length = max(self.num_class_images, self.num_instance_images)
            self.class_prompt = class_prompt
        else:
            self.class_data_root = None

        unique_types = {record["type_name"] for record in self.records}
        contains_only_cable = len(unique_types) == 1 and "cable" in unique_types

        if contains_only_cable:
            self.image_transforms = transforms.Compose(
                [
                    transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR),
                    transforms.CenterCrop(size) if center_crop else transforms.RandomCrop(size),
                    transforms.ToTensor(),
                    transforms.Normalize([0.5], [0.5]),
                ]
            )
            self.image_transforms_mask = transforms.Compose(
                [
                    transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR),
                    transforms.CenterCrop(size) if center_crop else transforms.RandomCrop(size),
                    transforms.ToTensor(),
                ]
            )
            
            self.image_transforms_gt = transforms.Compose(
                [
                    transforms.Resize(64, interpolation=transforms.InterpolationMode.BILINEAR),
                    transforms.CenterCrop(64) if center_crop else transforms.RandomCrop(64),
                    transforms.ToTensor(),
                ]
            )
        else:
            self.image_transforms = transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(0.5),
                    transforms.RandomVerticalFlip(0.5),
                    transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR),
                    transforms.CenterCrop(size) if center_crop else transforms.RandomCrop(size),
                    transforms.ToTensor(),
                    transforms.Normalize([0.5], [0.5]),
                ]
            )
            self.image_transforms_mask = transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(0.5),
                    transforms.RandomVerticalFlip(0.5),
                    transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR),
                    transforms.CenterCrop(size) if center_crop else transforms.RandomCrop(size),
                    transforms.ToTensor(),
                ]
            )
            
            self.image_transforms_gt = transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(0.5),
                    transforms.RandomVerticalFlip(0.5),
                    transforms.Resize(64, interpolation=transforms.InterpolationMode.BILINEAR),
                    transforms.CenterCrop(64) if center_crop else transforms.RandomCrop(64),
                    transforms.ToTensor(),
                ]
            )

    def __len__(self):
        return self._length

    def __getitem__(self, index):
        example = {}
        record = self.records[index % self.num_instance_images]
        image_path = Path(record["image_path"])

        instance_image_blend = Image.open(image_path)
        instance_image_blend = exif_transpose(instance_image_blend)
        if not instance_image_blend.mode == "RGB":
            instance_image_blend = instance_image_blend.convert("RGB")
        is_good = bool(record.get("is_good", False)) or str(record.get("anomaly_name", "")) == "good"
        if is_good:
            if self.good_sample_fg_mode == "full_image":
                mask = Image.new("L", instance_image_blend.size, color=255)
            else:
                mask = Image.new("L", instance_image_blend.size, color=0)
        else:
            mask_path = record.get("mask_path")
            candidates = []
            if mask_path is not None:
                candidates.append(str(mask_path))

            # Derive a ground-truth mask path from the image path.
            derived = str(image_path)
            if f"{os.sep}test{os.sep}" in derived:
                derived = derived.replace(f"{os.sep}test{os.sep}", f"{os.sep}ground_truth{os.sep}", 1)
            else:
                derived = derived.replace("test", "ground_truth", 1)
            stem, ext = os.path.splitext(derived)

            # MVTec uses *_mask.png; VisA_type uses *.png (no suffix).
            candidates.append(f"{stem}_mask{ext}")
            candidates.append(f"{stem}{ext}")
            if ext.lower() != ".png":
                candidates.append(f"{stem}_mask.png")
                candidates.append(f"{stem}.png")

            picked = None
            for cand in candidates:
                if cand and os.path.exists(cand):
                    picked = cand
                    break
            if picked is None:
                raise FileNotFoundError(
                    f"Mask file not found for sample. Tried: {candidates}. (image: {image_path})"
                )

            mask = Image.open(picked)
            if not mask.mode == "L":
                mask = mask.convert("L")

            # VisA / MVTec-3D masks may contain tiny values that become ~0 after ToTensor,
            # leading to an all-zero mask. Binarize by >0 to preserve tiny anomaly regions.
            p_lower = f"{image_path}".lower()
            visa_like = ("visa" in p_lower) or ("mvtec_3d" in p_lower) or (f"{os.sep}3d{os.sep}" in p_lower)
            if visa_like:
                mask = mask.point(lambda p: 255 if p > 0 else 0)
        
        # transform imgs
        seed = torch.random.seed()
        torch.random.manual_seed(seed)
        example["instance_image_blends"] = self.image_transforms(instance_image_blend)
        torch.random.manual_seed(seed)
        gt = self.image_transforms_gt(mask)
        if is_good:
            gt[gt < 0.5] = 0
            gt[gt >= 0.5] = 1
        else:
            if visa_like:
                gt = (gt > 0).float()
            else:
                gt[gt < 0.5] = 0
                gt[gt >= 0.5] = 1
        torch.random.manual_seed(seed)
        mask = self.image_transforms_mask(mask)
        if is_good:
            mask[mask < 0.5] = 0
            mask[mask >= 0.5] = 1
        else:
            if visa_like:
                mask = (mask > 0).float()
            else:
                mask[mask < 0.5] = 0
                mask[mask >= 0.5] = 1
        example["instance_image_fgs"] = example["instance_image_blends"]*mask
        example["gt"] = gt

        sks_start = record["label"] * self.ua_anomaly_token_num + 1
        sks_tokens = [
            f"{self.ua_anomaly_token_prefix}{sks_start + i}"
            for i in range(self.ua_anomaly_token_num)
        ]
        ob_tokens = [
            f"{self.ua_normal_token_prefix}{i}"
            for i in range(1, self.ua_normal_token_num + 1)
        ] or [self.ua_normal_token_prefix]

        blend_prompt = format_ua_prompt(self.ua_prompt_template_blend, ob_tokens, sks_tokens)
        text_input_blends = tokenize_prompt(
            self.tokenizer, blend_prompt, tokenizer_max_length=self.tokenizer_max_length
        )
        example["instance_prompt_id_blends"] = text_input_blends.input_ids
        example["instance_attention_mask_blends"] = text_input_blends.attention_mask

        fg_prompt = format_ua_prompt(self.ua_prompt_template_fg, ob_tokens, sks_tokens)
        text_input_fgs = tokenize_prompt(
            self.tokenizer, fg_prompt, tokenizer_max_length=self.tokenizer_max_length
        )
        example["instance_prompt_id_fgs"] = text_input_fgs.input_ids
        example["instance_attention_mask_fgs"] = text_input_fgs.attention_mask


        if self.class_data_root:
            class_image = Image.open(self.class_images_path[index % self.num_class_images])
            class_image = exif_transpose(class_image)

            if not class_image.mode == "RGB":
                class_image = class_image.convert("RGB")
            example["class_images"] = self.image_transforms(class_image)

            if self.instance_prompt_encoder_hidden_states is not None:
                example["class_prompt_ids"] = self.instance_prompt_encoder_hidden_states
            else:
                class_text_inputs = tokenize_prompt(
                    self.tokenizer, self.class_prompt, tokenizer_max_length=self.tokenizer_max_length
                )
                example["class_prompt_ids"] = class_text_inputs.input_ids
                example["class_attention_mask"] = class_text_inputs.attention_mask

        return example


def collate_fn(examples, with_prior_preservation=False):
    has_attention_mask = "instance_attention_mask_blends" in examples[0]

    input_id_blends = [example["instance_prompt_id_blends"] for example in examples]
    pixel_value_blends = [example["instance_image_blends"] for example in examples]
    input_id_fgs = [example["instance_prompt_id_fgs"] for example in examples]
    pixel_value_fgs = [example["instance_image_fgs"] for example in examples]
    gt = [example["gt"] for example in examples]
    

    if has_attention_mask:
        attention_mask_blend = torch.cat(
            [example["instance_attention_mask_blends"] for example in examples], dim=0
        )
        attention_mask_fg = torch.cat(
            [example["instance_attention_mask_fgs"] for example in examples], dim=0
        )

    # Concat class and instance examples for prior preservation.
    # We do this to avoid doing two forward passes.
    if with_prior_preservation:
        input_ids += [example["class_prompt_ids"] for example in examples]
        pixel_values += [example["class_images"] for example in examples]
        if has_attention_mask:
            attention_mask += [example["class_attention_mask"] for example in examples]

    pixel_value_blends = torch.stack(pixel_value_blends)
    pixel_value_blends = pixel_value_blends.to(memory_format=torch.contiguous_format).float()
    pixel_value_fgs = torch.stack(pixel_value_fgs)
    pixel_value_fgs = pixel_value_fgs.to(memory_format=torch.contiguous_format).float()

    input_id_blends = torch.cat(input_id_blends, dim=0)
    input_id_fgs = torch.cat(input_id_fgs, dim=0)

    batch = {
        "input_id_blends": input_id_blends,
        "pixel_value_blends": pixel_value_blends,
        "input_id_fgs": input_id_fgs,
        "pixel_value_fgs": pixel_value_fgs,
        "gt": torch.stack(gt),
    }

    if has_attention_mask:
        batch["attention_mask_blend"] = attention_mask_blend
        batch["attention_mask_fg"] = attention_mask_fg

    return batch


class PromptDataset(Dataset):
    "A simple dataset to prepare the prompts to generate class images on multiple GPUs."

    def __init__(self, prompt, num_samples):
        self.prompt = prompt
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, index):
        example = {}
        example["prompt"] = self.prompt
        example["index"] = index
        return example


def tokenize_prompt(tokenizer, prompt, tokenizer_max_length=None):
    if tokenizer_max_length is not None:
        max_length = tokenizer_max_length
    else:
        max_length = tokenizer.model_max_length

    text_inputs = tokenizer(
        prompt,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )

    return text_inputs


def encode_prompt(text_encoder, input_ids, attention_mask, text_encoder_use_attention_mask=None):
    text_input_ids = input_ids.to(text_encoder.device)

    if text_encoder_use_attention_mask:
        attention_mask = attention_mask.to(text_encoder.device)
    else:
        attention_mask = None

    prompt_embeds = text_encoder(
        text_input_ids,
        attention_mask=attention_mask,
    )
    prompt_embeds = prompt_embeds[0]

    return prompt_embeds


def main(args):
    logging_dir = Path(args.output_dir, args.logging_dir)

    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
    )

    if args.report_to == "wandb":
        if not is_wandb_available():
            raise ImportError("Make sure to install wandb if you want to use it for logging during training.")
        import wandb

    # Currently, it's not possible to do gradient accumulation when training two models with accelerate.accumulate
    # This will be enabled soon in accelerate. For now, we don't allow gradient accumulation when training two models.
    # TODO (sayakpaul): Remove this check when gradient accumulation with two models is enabled in accelerate.
    if args.train_text_encoder and args.gradient_accumulation_steps > 1 and accelerator.num_processes > 1:
        raise ValueError(
            "Gradient accumulation is not supported when training the text encoder in distributed training. "
            "Please set gradient_accumulation_steps to 1. This feature will be supported in the future."
        )

    # Make one log on every process with the configuration for debugging.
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

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    # Generate class images if prior preservation is enabled.
    if args.with_prior_preservation:
        class_images_dir = Path(args.class_data_dir)
        if not class_images_dir.exists():
            class_images_dir.mkdir(parents=True)
        cur_class_images = len(list(class_images_dir.iterdir()))

        if cur_class_images < args.num_class_images:
            torch_dtype = torch.float16 if accelerator.device.type == "cuda" else torch.float32
            if args.prior_generation_precision == "fp32":
                torch_dtype = torch.float32
            elif args.prior_generation_precision == "fp16":
                torch_dtype = torch.float16
            elif args.prior_generation_precision == "bf16":
                torch_dtype = torch.bfloat16
            pipeline = DiffusionPipeline.from_pretrained(
                args.pretrained_model_name_or_path,
                torch_dtype=torch_dtype,
                safety_checker=None,
                revision=args.revision,
            )
            pipeline.set_progress_bar_config(disable=True)

            num_new_images = args.num_class_images - cur_class_images
            logger.info(f"Number of class images to sample: {num_new_images}.")

            sample_dataset = PromptDataset(args.class_prompt, num_new_images)
            sample_dataloader = torch.utils.data.DataLoader(sample_dataset, batch_size=args.sample_batch_size)

            sample_dataloader = accelerator.prepare(sample_dataloader)
            pipeline.to(accelerator.device)

            for example in tqdm(
                sample_dataloader, desc="Generating class images", disable=not accelerator.is_local_main_process
            ):
                images = pipeline(example["prompt"]).images

                for i, image in enumerate(images):
                    hash_image = hashlib.sha1(image.tobytes()).hexdigest()
                    image_filename = class_images_dir / f"{example['index'][i] + cur_class_images}-{hash_image}.jpg"
                    image.save(image_filename)

            del pipeline
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

        if args.push_to_hub:
            repo_id = create_repo(
                repo_id=args.hub_model_id or Path(args.output_dir).name, exist_ok=True, token=args.hub_token
            ).repo_id

    # Load the tokenizer
    if args.tokenizer_name:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name, revision=args.revision, use_fast=False)
    elif args.pretrained_model_name_or_path:
        tokenizer = AutoTokenizer.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="tokenizer",
            revision=args.revision,
            use_fast=False,
        )

    # import correct text encoder class
    text_encoder_cls = import_model_class_from_model_name_or_path(args.pretrained_model_name_or_path, args.revision)

    # Load scheduler and models
    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    text_encoder = text_encoder_cls.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="text_encoder", revision=args.revision
    )

    mvtec_filter = parse_multi_value_arg(args.mvtec_name)
    anomaly_filter = parse_multi_value_arg(args.mvtec_anamaly_name)
    anomaly_records, anomaly_keys = build_anomaly_records(
        args.instance_data_dir,
        mvtec_filter,
        anomaly_filter,
        require_single_product=True,
    )
    num_anomaly_categories = len(anomaly_keys)
    if num_anomaly_categories == 0:
        raise ValueError("No anomaly categories detected. Please check your dataset filters.")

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
    try:
        vae = AutoencoderKL.from_pretrained(
            args.pretrained_model_name_or_path, subfolder="vae", revision=args.revision
        )
    except OSError:
        # IF does not have a VAE so let's just set it to None
        # We don't have to error out here
        vae = None

    unet = UNet2DConditionModel.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="unet", revision=args.revision
    )

    train_token_embeddings = len(ua_placeholder_token_ids) > 0
    token_embedding_param = None

    # We only train the additional adapter LoRA layers
    if vae is not None:
        vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)

    if train_token_embeddings:
        token_embedding_param = text_encoder.get_input_embeddings().weight
        token_embedding_param.requires_grad_(True)

    # For mixed precision training we cast all non-trainable weigths (vae, non-lora text_encoder and non-lora unet) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # Move unet, vae and text_encoder to device and cast to weight_dtype
    unet.to(accelerator.device, dtype=weight_dtype)
    if vae is not None:
        vae.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to(accelerator.device, dtype=weight_dtype)

    if args.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            import xformers

            xformers_version = version.parse(xformers.__version__)
            if xformers_version == version.parse("0.0.16"):
                logger.warn(
                    "xFormers 0.0.16 cannot be used for training in some GPUs. If you observe problems during training, please update xFormers to at least 0.0.17. See https://huggingface.co/docs/diffusers/main/en/optimization/xformers for more details."
                )
            unet.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError("xformers is not available. Make sure it is installed correctly")

    # now we will add new LoRA weights to the attention layers
    # It's important to realize here how many attention weights will be added and of which sizes
    # The sizes of the attention layers consist only of two different variables:
    # 1) - the "hidden_size", which is increased according to `unet.config.block_out_channels`.
    # 2) - the "cross attention size", which is set to `unet.config.cross_attention_dim`.

    # Let's first see how many attention processors we will have to set.
    # For Stable Diffusion, it should be equal to:
    # - down blocks (2x attention layers) * (2x transformer layers) * (3x down blocks) = 12
    # - mid blocks (2x attention layers) * (1x transformer layers) * (1x mid blocks) = 2
    # - up blocks (2x attention layers) * (3x transformer layers) * (3x down blocks) = 18
    # => 32 layers

    # Set correct lora layers
    unet_lora_attn_procs = {}
    for name, attn_processor in unet.attn_processors.items():
        cross_attention_dim = None if name.endswith("attn1.processor") else unet.config.cross_attention_dim
        # import ipdb;idpb.set_trace()
        if name.startswith("mid_block"):
            hidden_size = unet.config.block_out_channels[-1]
        elif name.startswith("up_blocks"):
            block_id = int(name[len("up_blocks.")])
            hidden_size = list(reversed(unet.config.block_out_channels))[block_id]
        elif name.startswith("down_blocks"):
            block_id = int(name[len("down_blocks.")])
            hidden_size = unet.config.block_out_channels[block_id]

        if isinstance(attn_processor, (AttnAddedKVProcessor, SlicedAttnAddedKVProcessor, AttnAddedKVProcessor2_0)):
            lora_attn_processor_class = LoRAAttnAddedKVProcessor
        else:
            lora_attn_processor_class = (
                LoRAAttnProcessor2_0 if hasattr(F, "scaled_dot_product_attention") else LoRAAttnProcessor
            )
        unet_lora_attn_procs[name] = lora_attn_processor_class(
            hidden_size=hidden_size,
            cross_attention_dim=cross_attention_dim,
            rank=args.rank,
        )

    unet.set_attn_processor(unet_lora_attn_procs)
    unet_lora_layers = AttnProcsLayers(unet.attn_processors)

    # The text encoder comes from 🤗 transformers, so we cannot directly modify it.
    # So, instead, we monkey-patch the forward calls of its attention-blocks. For this,
    # we first load a dummy pipeline with the text encoder and then do the monkey-patching.
    text_encoder_lora_layers = None
    if args.train_text_encoder:
        text_lora_attn_procs = {}
        for name, module in text_encoder.named_modules():
            if name.endswith(TEXT_ENCODER_ATTN_MODULE):
                text_lora_attn_procs[name] = LoRAAttnProcessor(
                    hidden_size=module.out_proj.out_features,
                    cross_attention_dim=None,
                    rank=args.rank,
                )
        text_encoder_lora_layers = AttnProcsLayers(text_lora_attn_procs)
        temp_pipeline = DiffusionPipeline.from_pretrained(
            args.pretrained_model_name_or_path, text_encoder=text_encoder
        )
        temp_pipeline._modify_text_encoder(text_lora_attn_procs)
        text_encoder = temp_pipeline.text_encoder
        del temp_pipeline

    UA_EMBEDDINGS_FILENAME = "ua_embeddings.pt"

    def serialize_ua_embeddings(output_dir):
        if not (train_token_embeddings and token_embedding_param is not None):
            return None

        embedding_layer = accelerator.unwrap_model(text_encoder).get_input_embeddings().weight
        placeholder_ids_tensor = torch.tensor(
            ua_placeholder_token_ids,
            device=embedding_layer.device,
            dtype=torch.long,
        )
        learned_embeddings = embedding_layer.index_select(0, placeholder_ids_tensor).detach().cpu()
        token_strings = tokenizer.convert_ids_to_tokens(list(ua_placeholder_token_ids))
        payload = {
            "placeholder_token_ids": list(ua_placeholder_token_ids),
            "placeholder_tokens": token_strings,
            "embeddings": learned_embeddings,
        }
        torch.save(payload, os.path.join(output_dir, UA_EMBEDDINGS_FILENAME))
        return payload

    def load_ua_embeddings(input_dir):
        if not train_token_embeddings:
            return False

        ua_embeddings_path = os.path.join(input_dir, UA_EMBEDDINGS_FILENAME)
        if not os.path.isfile(ua_embeddings_path):
            return False

        embedding_payload = torch.load(ua_embeddings_path, map_location="cpu")
        loaded_ids = embedding_payload.get("placeholder_token_ids", ua_placeholder_token_ids)
        loaded_embeddings = embedding_payload["embeddings"].to(weight_dtype)
        embedding_layer = accelerator.unwrap_model(text_encoder).get_input_embeddings().weight
        id_tensor = torch.tensor(loaded_ids, device=embedding_layer.device, dtype=torch.long)
        with torch.no_grad():
            embedding_layer.index_copy_(
                0,
                id_tensor,
                loaded_embeddings.to(embedding_layer.dtype).to(embedding_layer.device),
            )
        return True

    # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
    def save_model_hook(models, weights, output_dir):
        # there are only two options here. Either just the unet attn processor layers
        # or the unet and text encoder atten layers
        unet_lora_layers_to_save = None
        text_encoder_lora_layers_to_save = None

        text_encoder_keys = None
        if args.train_text_encoder and text_encoder_lora_layers is not None:
            text_encoder_keys = accelerator.unwrap_model(text_encoder_lora_layers).state_dict().keys()
        unet_keys = accelerator.unwrap_model(unet_lora_layers).state_dict().keys()

        remaining_models = []
        remaining_weights = []

        for model, weight in zip(models, weights):
            state_dict = model.state_dict()

            if (
                text_encoder_lora_layers is not None
                and text_encoder_keys is not None
                and state_dict.keys() == text_encoder_keys
            ):
                # text encoder LoRA layers
                text_encoder_lora_layers_to_save = state_dict
                continue
            if state_dict.keys() == unet_keys:
                # unet LoRA layers
                unet_lora_layers_to_save = state_dict
                continue

            remaining_models.append(model)
            remaining_weights.append(weight)

        if accelerator.is_main_process:
            LoraLoaderMixin.save_lora_weights(
                output_dir,
                unet_lora_layers=unet_lora_layers_to_save,
                text_encoder_lora_layers=text_encoder_lora_layers_to_save,
            )

            serialize_ua_embeddings(output_dir)

        # We manage LoRA + UA serialization ourselves, so prevent Accelerate from
        # writing redundant model shards (which would later fail to load when
        # resuming from legacy checkpoints).
        models[:] = remaining_models
        weights[:] = remaining_weights

        # If nothing remains, clear out any residual references so the default
        # serialization step simply skips model checkpoints altogether.
        if not models:
            weights.clear()

    def load_model_hook(models, input_dir):
        # Note we DON'T pass the unet and text encoder here on purpose so that we don't accidentally
        # override their LoRA layers stored in `models` with new torch.nn.Modules / weights.
        temp_pipeline = DiffusionPipeline.from_pretrained(
            args.pretrained_model_name_or_path,
            revision=args.revision,
            torch_dtype=weight_dtype,
        )
        temp_pipeline.load_lora_weights(input_dir)

        unet_lora_state = AttnProcsLayers(temp_pipeline.unet.attn_processors).state_dict()
        text_lora_state = None
        text_lora_keyset = None
        if hasattr(temp_pipeline, "text_encoder_lora_attn_procs") and temp_pipeline.text_encoder_lora_attn_procs:
            text_lora_state = AttnProcsLayers(temp_pipeline.text_encoder_lora_attn_procs).state_dict()
            text_lora_keyset = set(text_lora_state.keys())

        unet_keyset = set(unet_lora_state.keys())
        remaining_models = []

        for model in models:
            if isinstance(model, AttnProcsLayers):
                model_keys = set(model.state_dict().keys())
                if model_keys == unet_keyset:
                    model.load_state_dict(unet_lora_state)
                    continue
                if text_lora_state is not None and model_keys == text_lora_keyset:
                    model.load_state_dict(text_lora_state)
                    continue
            remaining_models.append(model)

        if not load_ua_embeddings(input_dir) and train_token_embeddings:
            accelerator.print(
                f"No UA embedding file found at {os.path.join(input_dir, UA_EMBEDDINGS_FILENAME)}. Placeholder tokens will be reinitialized."
            )

        del temp_pipeline
        models[:] = remaining_models

        # Accelerate shouldn't try to restore the base text encoder weights when
        # we're only fine-tuning UA embeddings. Rely on the serialized
        # `ua_embeddings.pt` instead so legacy checkpoints (without the full
        # CLIP state) can still resume cleanly.
        if train_token_embeddings:
            models.clear()

    accelerator.register_save_state_pre_hook(save_model_hook)
    accelerator.register_load_state_pre_hook(load_model_hook)

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )

    # Use 8-bit Adam for lower memory usage or to fine-tune the model in 16GB GPUs
    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise ImportError(
                "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
            )

        optimizer_class = bnb.optim.AdamW8bit
    else:
        optimizer_class = torch.optim.AdamW

    optimizer_param_groups = [
        {"params": unet_lora_layers.parameters(), "lr": args.learning_rate}
    ]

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

    if args.pre_compute_text_embeddings:

        def compute_text_embeddings(prompt):
            with torch.no_grad():
                text_inputs = tokenize_prompt(tokenizer, prompt, tokenizer_max_length=args.tokenizer_max_length)
                prompt_embeds = encode_prompt(
                    text_encoder,
                    text_inputs.input_ids,
                    text_inputs.attention_mask,
                    text_encoder_use_attention_mask=args.text_encoder_use_attention_mask,
                )

            return prompt_embeds

        pre_computed_encoder_hidden_states = compute_text_embeddings(args.instance_prompt)
        validation_prompt_negative_prompt_embeds = compute_text_embeddings("")

        if args.validation_prompt is not None:
            validation_prompt_encoder_hidden_states = compute_text_embeddings(args.validation_prompt)
        else:
            validation_prompt_encoder_hidden_states = None

        if args.instance_prompt is not None:
            pre_computed_instance_prompt_encoder_hidden_states = compute_text_embeddings(args.instance_prompt)
        else:
            pre_computed_instance_prompt_encoder_hidden_states = None

        text_encoder = None
        tokenizer = None

        gc.collect()
        torch.cuda.empty_cache()
    else:
        pre_computed_encoder_hidden_states = None
        validation_prompt_encoder_hidden_states = None
        validation_prompt_negative_prompt_embeds = None
        pre_computed_instance_prompt_encoder_hidden_states = None

    # Dataset and DataLoaders creation:
    train_dataset = DreamBoothDataset(
        instance_data_root=args.instance_data_dir,
        instance_prompt=args.instance_prompt,
        class_data_root=args.class_data_dir if args.with_prior_preservation else None,
        class_prompt=args.class_prompt,
        class_num=args.num_class_images,
        tokenizer=tokenizer,
        size=args.resolution,
        center_crop=args.center_crop,
        encoder_hidden_states=pre_computed_encoder_hidden_states,
        instance_prompt_encoder_hidden_states=pre_computed_instance_prompt_encoder_hidden_states,
        tokenizer_max_length=args.tokenizer_max_length,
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
    )

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=lambda examples: collate_fn(examples, args.with_prior_preservation),
        num_workers=args.dataloader_num_workers,
    )

    # Scheduler and math around the number of training steps.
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

    # Prepare everything with our `accelerator`.
    if train_token_embeddings:
        text_encoder, unet_lora_layers, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
            text_encoder, unet_lora_layers, optimizer, train_dataloader, lr_scheduler
        )
    else:
        unet_lora_layers, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
            unet_lora_layers, optimizer, train_dataloader, lr_scheduler
        )

    if train_token_embeddings:
        embedding_param = accelerator.unwrap_model(text_encoder).get_input_embeddings().weight
        token_embedding_param = embedding_param
        placeholder_ids_tensor = torch.tensor(
            ua_placeholder_token_ids, device=embedding_param.device, dtype=torch.long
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

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        accelerator.init_trackers("dreambooth-lora", config=vars(args))

    # Train!
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num batches each epoch = {len(train_dataloader)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    global_step = 0
    first_epoch = 0

    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the mos recent checkpoint
            dirs = os.listdir(args.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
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
            global_step = int(path.split("-")[1])

            resume_global_step = global_step * args.gradient_accumulation_steps
            first_epoch = global_step // num_update_steps_per_epoch
            resume_step = resume_global_step % (num_update_steps_per_epoch * args.gradient_accumulation_steps)

    # Only show the progress bar once on each machine.
    progress_bar = tqdm(range(global_step, args.max_train_steps), disable=not accelerator.is_local_main_process)
    progress_bar.set_description("Steps")

    for epoch in range(first_epoch, args.num_train_epochs):
        unet.train()
        if args.train_text_encoder:
            text_encoder.train()
        for step, batch in enumerate(train_dataloader):
            # Skip steps until we reach the resumed step
            if args.resume_from_checkpoint and epoch == first_epoch and step < resume_step:
                if step % args.gradient_accumulation_steps == 0:
                    progress_bar.update(1)
                continue

            with accelerator.accumulate(unet):
                pixel_value_blends = batch["pixel_value_blends"].to(dtype=weight_dtype)
                pixel_value_fgs = batch["pixel_value_fgs"].to(dtype=weight_dtype)

                if vae is not None:
                    # Convert images to latent space
                    model_input_blend = vae.encode(pixel_value_blends).latent_dist.sample()
                    model_input_blend = model_input_blend * vae.config.scaling_factor
                    model_input_fg = vae.encode(pixel_value_fgs).latent_dist.sample()
                    model_input_fg = model_input_fg * vae.config.scaling_factor
                else:
                    model_input_blend = pixel_value_blends
                    model_input_fg = pixel_value_fgs
                    
                # Sample noise that we'll add to the latents
                noise_blend = torch.randn_like(model_input_blend)
                noise_fg = torch.randn_like(model_input_fg)
                bsz, channels, height, width = model_input_blend.shape
                # Sample a random timestep for each image
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps, (bsz,), device=model_input_blend.device
                )
                timesteps = timesteps.long()

                # Add noise to the model input according to the noise magnitude at each timestep
                # (this is the forward diffusion process)
                
                
                noisy_model_input_blend = noise_scheduler.add_noise(model_input_blend, noise_blend, timesteps)
                noisy_model_input_fg = noise_scheduler.add_noise(model_input_fg, noise_fg, timesteps)
                
                
                noisy_model_input = torch.cat([noisy_model_input_blend.unsqueeze(1),noisy_model_input_fg.unsqueeze(1)], dim=1)
                noisy_model_input = einops.rearrange(noisy_model_input, 'b f l w h -> (b f) l w h')
                
                noise = torch.cat([noise_blend.unsqueeze(1),noise_fg.unsqueeze(1)], dim=1)
                noise = einops.rearrange(noise, 'b f l w h -> (b f) l w h')
                model_input = torch.cat([model_input_blend.unsqueeze(1),model_input_fg.unsqueeze(1)], dim=1)
                model_input = einops.rearrange(model_input, 'b f l w h -> (b f) l w h')
                
                # Get the text embedding for conditioning
                if args.pre_compute_text_embeddings:
                    encoder_hidden_states = batch["input_ids"]
                else:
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

                encoder_hidden_states = torch.cat([encoder_hidden_states_blend.unsqueeze(1),encoder_hidden_states_fg.unsqueeze(1)], dim=1)
                encoder_hidden_states = einops.rearrange(encoder_hidden_states, 'b f l c -> (b f) l c')


                if args.class_labels_conditioning == "timesteps":
                    class_labels = timesteps
                else:
                    class_labels = None
                    
                timesteps = torch.cat([timesteps.unsqueeze(1),timesteps.unsqueeze(1)], dim=1)
                timesteps = einops.rearrange(timesteps, 'b f -> (b f)')

                # Predict the noise residual
                model_pred = unet(
                    noisy_model_input, timesteps, encoder_hidden_states, class_labels=class_labels
                ).sample

                # if model predicts variance, throw away the prediction. we will only train on the
                # simplified training objective. This means that all schedulers using the fine tuned
                # model must be configured to use one of the fixed variance variance types.
                if model_pred.shape[1] == 6:
                    model_pred, _ = torch.chunk(model_pred, 2, dim=1)

                # Get the target for loss depending on the prediction type
                # import ipdb;ipdb.set_trace()
                if noise_scheduler.config.prediction_type == "epsilon":
                    target = noise
                elif noise_scheduler.config.prediction_type == "v_prediction":
                    target = noise_scheduler.get_velocity(model_input, noise, timesteps)
                else:
                    raise ValueError(f"Unknown prediction type {noise_scheduler.config.prediction_type}")

                if args.with_prior_preservation:
                    # Chunk the noise and model_pred into two parts and compute the loss on each part separately.
                    model_pred, model_pred_prior = torch.chunk(model_pred, 2, dim=0)
                    target, target_prior = torch.chunk(target, 2, dim=0)

                    # Compute instance loss
                    loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")

                    # Compute prior loss
                    prior_loss = F.mse_loss(model_pred_prior.float(), target_prior.float(), reduction="mean")

                    # Add the prior loss to the instance loss.
                    loss = loss + args.prior_loss_weight * prior_loss
                else:
                    loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
                    

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    params_to_clip = [unet_lora_layers.parameters()]
                    if train_token_embeddings and token_embedding_param is not None:
                        params_to_clip.append([token_embedding_param])
                    accelerator.clip_grad_norm_(
                        itertools.chain(*params_to_clip),
                        args.max_grad_norm,
                    )
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                if accelerator.is_main_process:
                    if global_step % args.checkpointing_steps == 0:
                        # _before_ saving state, check if this save would set us over the `checkpoints_total_limit`
                        if args.checkpoints_total_limit is not None:
                            checkpoints = os.listdir(args.output_dir)
                            checkpoints = [d for d in checkpoints if d.startswith("checkpoint")]
                            checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))

                            # before we save the new checkpoint, we need to have at _most_ `checkpoints_total_limit - 1` checkpoints
                            if len(checkpoints) >= args.checkpoints_total_limit:
                                num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                                removing_checkpoints = checkpoints[0:num_to_remove]

                                logger.info(
                                    f"{len(checkpoints)} checkpoints already exist, removing {len(removing_checkpoints)} checkpoints"
                                )
                                logger.info(f"removing checkpoints: {', '.join(removing_checkpoints)}")

                                for removing_checkpoint in removing_checkpoints:
                                    removing_checkpoint = os.path.join(args.output_dir, removing_checkpoint)
                                    shutil.rmtree(removing_checkpoint)

                        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        accelerator.save_state(save_path)
                        logger.info(f"Saved state to {save_path}")

            logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            if global_step >= args.max_train_steps:
                break

        if accelerator.is_main_process:
            if args.validation_prompt is not None and epoch % args.validation_epochs == 0:
                logger.info(
                    f"Running validation... \n Generating {args.num_validation_images} images with prompt:"
                    f" {args.validation_prompt}."
                )
                # create pipeline
                pipeline = DiffusionPipeline.from_pretrained(
                    args.pretrained_model_name_or_path,
                    unet=accelerator.unwrap_model(unet),
                    text_encoder=None if args.pre_compute_text_embeddings else accelerator.unwrap_model(text_encoder),
                    revision=args.revision,
                    torch_dtype=weight_dtype,
                )

                # We train on the simplified learning objective. If we were previously predicting a variance, we need the scheduler to ignore it
                scheduler_args = {}

                if "variance_type" in pipeline.scheduler.config:
                    variance_type = pipeline.scheduler.config.variance_type

                    if variance_type in ["learned", "learned_range"]:
                        variance_type = "fixed_small"

                    scheduler_args["variance_type"] = variance_type

                pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
                    pipeline.scheduler.config, **scheduler_args
                )

                pipeline = pipeline.to(accelerator.device)
                pipeline.set_progress_bar_config(disable=True)

                # run inference
                generator = torch.Generator(device=accelerator.device).manual_seed(args.seed) if args.seed else None
                if args.pre_compute_text_embeddings:
                    pipeline_args = {
                        "prompt_embeds": validation_prompt_encoder_hidden_states,
                        "negative_prompt_embeds": validation_prompt_negative_prompt_embeds,
                    }
                else:
                    pipeline_args = {"prompt": args.validation_prompt}

                if args.validation_images is None:
                    images = [
                        pipeline(**pipeline_args, generator=generator).images[0]
                        for _ in range(args.num_validation_images)
                    ]
                else:
                    images = []
                    for image in args.validation_images:
                        image = Image.open(image)
                        image = pipeline(**pipeline_args, image=image, generator=generator).images[0]
                        images.append(image)

                for tracker in accelerator.trackers:
                    if tracker.name == "tensorboard":
                        np_images = np.stack([np.asarray(img) for img in images])
                        tracker.writer.add_images("validation", np_images, epoch, dataformats="NHWC")
                    if tracker.name == "wandb":
                        tracker.log(
                            {
                                "validation": [
                                    wandb.Image(image, caption=f"{i}: {args.validation_prompt}")
                                    for i, image in enumerate(images)
                                ]
                            }
                        )

                del pipeline
                torch.cuda.empty_cache()

    # Save the lora layers
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unet = unet.to(torch.float32)
        unet_lora_layers = accelerator.unwrap_model(unet_lora_layers)

        text_encoder_lora_layers_to_save = None
        if text_encoder_lora_layers is not None:
            text_encoder = text_encoder.to(torch.float32)
            text_encoder_lora_layers_to_save = accelerator.unwrap_model(text_encoder_lora_layers)

        LoraLoaderMixin.save_lora_weights(
            save_directory=args.output_dir,
            unet_lora_layers=unet_lora_layers,
            text_encoder_lora_layers=text_encoder_lora_layers_to_save,
        )

        serialize_ua_embeddings(args.output_dir)

        # Final inference
        # Load previous pipeline
        pipeline = DiffusionPipeline.from_pretrained(
            args.pretrained_model_name_or_path, revision=args.revision, torch_dtype=weight_dtype
        )

        # We train on the simplified learning objective. If we were previously predicting a variance, we need the scheduler to ignore it
        scheduler_args = {}

        if "variance_type" in pipeline.scheduler.config:
            variance_type = pipeline.scheduler.config.variance_type

            if variance_type in ["learned", "learned_range"]:
                variance_type = "fixed_small"

            scheduler_args["variance_type"] = variance_type

        pipeline.scheduler = DPMSolverMultistepScheduler.from_config(pipeline.scheduler.config, **scheduler_args)

        pipeline = pipeline.to(accelerator.device)

        # load attention processors
        pipeline.load_lora_weights(args.output_dir)

        # run inference
        images = []
        if args.validation_prompt and args.num_validation_images > 0:
            generator = torch.Generator(device=accelerator.device).manual_seed(args.seed) if args.seed else None
            images = [
                pipeline(args.validation_prompt, num_inference_steps=25, generator=generator).images[0]
                for _ in range(args.num_validation_images)
            ]

            for tracker in accelerator.trackers:
                if tracker.name == "tensorboard":
                    np_images = np.stack([np.asarray(img) for img in images])
                    tracker.writer.add_images("test", np_images, epoch, dataformats="NHWC")
                if tracker.name == "wandb":
                    tracker.log(
                        {
                            "test": [
                                wandb.Image(image, caption=f"{i}: {args.validation_prompt}")
                                for i, image in enumerate(images)
                            ]
                        }
                    )

        if args.push_to_hub:
            save_model_card(
                repo_id,
                images=images,
                base_model=args.pretrained_model_name_or_path,
                train_text_encoder=args.train_text_encoder,
                prompt=args.instance_prompt,
                repo_folder=args.output_dir,
                pipeline=pipeline,
            )
            upload_folder(
                repo_id=repo_id,
                folder_path=args.output_dir,
                commit_message="End of training",
                ignore_patterns=["step_*", "epoch_*"],
            )

    accelerator.end_training()


if __name__ == "__main__":
    args = parse_args()
    main(args)
