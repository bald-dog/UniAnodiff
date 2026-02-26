#!/usr/bin/env python
"""Generate MVTEC samples from a structural-attention checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch


# Prefer the repo-local diffusers fork when this script is launched outside its folder.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
from diffusers.loaders import AttnProcsLayers

from dual_struct_attention import build_unet_struct_attn_processors


def parse_multi_value_arg(value: Optional[str]) -> Optional[List[str]]:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped or stripped.lower() == "all":
        return None
    return [item.strip() for item in stripped.split(",") if item.strip()]


def build_anomaly_records(
    instance_root: Path,
    mvtec_names: Optional[Sequence[str]] = None,
    mvtec_anomaly_names: Optional[Sequence[str]] = None,
    require_single_product: bool = True,
) -> Tuple[List[dict], List[Tuple[str, str]]]:
    root = Path(instance_root)
    if not root.exists():
        raise FileNotFoundError(f"Instance data dir '{instance_root}' does not exist.")

    name_filter = set(mvtec_names) if mvtec_names else None
    anomaly_filter = set(mvtec_anomaly_names) if mvtec_anomaly_names else None

    records: List[dict] = []
    anomaly_keys: List[Tuple[str, str]] = []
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
                records.append(
                    {
                        "image_path": str(anomaly_dir / fname),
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


def format_ua_prompt(template: Optional[str], ob_tokens: List[str], sks_tokens: List[str]) -> str:
    ob_sequence = " ".join(ob_tokens)
    sks_sequence = " ".join(sks_tokens)
    if template is None:
        return f"a {ob_sequence} with {sks_sequence}".strip()
    return template.replace("{ob_tokens}", ob_sequence).replace("{sks_tokens}", sks_sequence)


def discover_checkpoint(run_dir: Path, checkpoint_step: Optional[int]) -> Path:
    if checkpoint_step is not None:
        candidate = run_dir / f"checkpoint-{checkpoint_step}"
        if not candidate.exists():
            raise FileNotFoundError(f"Checkpoint step {checkpoint_step} not found under {run_dir}.")
        return candidate

    pattern = re.compile(r"checkpoint-(\d+)")
    checkpoints = []
    for child in run_dir.iterdir():
        if child.is_dir():
            match = pattern.fullmatch(child.name)
            if match:
                checkpoints.append((int(match.group(1)), child))

    if checkpoints:
        checkpoints.sort(key=lambda item: item[0])
        return checkpoints[-1][1]

    return run_dir


def load_ua_embeddings(pipe: StableDiffusionPipeline, embedding_path: Path) -> None:
    if not embedding_path.exists():
        raise FileNotFoundError(f"UA embedding file not found: {embedding_path}")

    payload = torch.load(embedding_path, map_location="cpu")
    tokens = payload.get("placeholder_tokens") or []
    embeddings: torch.Tensor = payload["embeddings"]

    added = pipe.tokenizer.add_tokens(tokens)
    if added > 0:
        pipe.text_encoder.resize_token_embeddings(len(pipe.tokenizer))

    token_ids = pipe.tokenizer.convert_tokens_to_ids(tokens)
    embedding_layer = pipe.text_encoder.get_input_embeddings().weight
    embedding_layer = embedding_layer.to(pipe.text_encoder.device)

    with torch.no_grad():
        for token_id, embedding in zip(token_ids, embeddings):
            embedding_layer[token_id] = embedding.to(embedding_layer.dtype).to(pipe.text_encoder.device)


def resolve_prompt_tokens(
    anomaly_keys: Sequence[Tuple[str, str]],
    target_type: str,
    target_anomaly: str,
    ua_normal_token_prefix: str,
    ua_anomaly_token_prefix: str,
    ua_normal_token_num: int,
    ua_anomaly_token_num: int,
) -> Tuple[List[str], List[str]]:
    label_index = None
    for idx, (type_name, anomaly_name) in enumerate(anomaly_keys):
        if type_name == target_type and anomaly_name == target_anomaly:
            label_index = idx
            break

    if label_index is None:
        available = ", ".join([f"{t}:{a}" for t, a in anomaly_keys])
        hint = ""
        if target_anomaly == "good":
            hint = " If you trained with normal 'good' samples, ensure the checkpoint was trained with --include_good_as_anomaly (and run-dir points to that run)."
        raise ValueError(
            f"Anomaly '{target_anomaly}' for type '{target_type}' was not part of training.{hint} Available: {available}"
        )

    ob_tokens = [f"{ua_normal_token_prefix}{i}" for i in range(1, ua_normal_token_num + 1)] or [ua_normal_token_prefix]
    sks_start = label_index * ua_anomaly_token_num + 1
    sks_tokens = [f"{ua_anomaly_token_prefix}{sks_start + i}" for i in range(ua_anomaly_token_num)]
    return ob_tokens, sks_tokens


def parse_metadata_anomaly_keys(metadata: Optional[dict]) -> Optional[List[Tuple[str, str]]]:
    if not metadata:
        return None
    raw = metadata.get("anomaly_keys")
    if not isinstance(raw, list):
        return None
    parsed: List[Tuple[str, str]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        parsed.append((str(item[0]), str(item[1])))
    return parsed or None


def str_to_int(value: Optional[str], default: int) -> int:
    return int(value) if value is not None else default


def read_json_if_exists(path: Optional[Path]) -> Optional[dict]:
    if path is None or not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def pick(value, metadata_value, fallback):
    if value is not None:
        return value
    if metadata_value is not None:
        return metadata_value
    return fallback


def find_first_existing(paths: List[Path]) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path
    return None


def load_state_dict_from_path(path: Path) -> dict:
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(str(path))
    else:
        state_dict = torch.load(path, map_location="cpu")
        if isinstance(state_dict, dict) and "state_dict" in state_dict and isinstance(state_dict["state_dict"], dict):
            state_dict = state_dict["state_dict"]

    if not isinstance(state_dict, dict):
        raise ValueError(f"Invalid state dict payload from {path}")
    return state_dict


def infer_struct_bottleneck_ratio(state_dict: dict) -> Optional[float]:
    ratios: List[float] = []
    suffix = ".delta_q.0.down.weight"
    for key, value in state_dict.items():
        if not key.endswith(suffix):
            continue
        if not torch.is_tensor(value) or value.ndim != 2:
            continue
        in_features = int(value.shape[1])
        if in_features <= 0:
            continue
        ratios.append(float(value.shape[0]) / float(in_features))

    if not ratios:
        return None

    ratio = sum(ratios) / float(len(ratios))
    if ratio <= 0.0:
        return None
    return ratio


def has_adaptive_ratio_params(state_dict: dict) -> bool:
    for key in state_dict.keys():
        if key.endswith(".ratio_logit") or key.endswith(".temporal_ratio_logit"):
            return True
    return False


def build_all_ua_tokens(
    num_anomaly_categories: int,
    ua_normal_token_prefix: str,
    ua_anomaly_token_prefix: str,
    ua_normal_token_num: int,
    ua_anomaly_token_num: int,
) -> List[str]:
    normal_tokens = [
        f"{ua_normal_token_prefix}{i}" for i in range(1, ua_normal_token_num + 1)
    ] or [ua_normal_token_prefix]
    anomaly_tokens = [
        f"{ua_anomaly_token_prefix}{i}"
        for i in range(1, num_anomaly_categories * ua_anomaly_token_num + 1)
    ]
    return normal_tokens + anomaly_tokens


def ensure_tokens_registered(pipe: StableDiffusionPipeline, tokens: Sequence[str]) -> None:
    if not tokens:
        return
    added = pipe.tokenizer.add_tokens(list(tokens))
    if added > 0:
        pipe.text_encoder.resize_token_embeddings(len(pipe.tokenizer))


def _find_token_embedding_key(state_dict: dict) -> Optional[str]:
    preferred_key = "text_model.embeddings.token_embedding.weight"
    if preferred_key in state_dict:
        return preferred_key
    for key in state_dict.keys():
        if key.endswith("text_model.embeddings.token_embedding.weight"):
            return key
    return None


def _ensure_tokenizer_size(pipe: StableDiffusionPipeline, target_size: int) -> None:
    if target_size <= len(pipe.tokenizer):
        return
    while len(pipe.tokenizer) < target_size:
        next_id = len(pipe.tokenizer)
        token = f"<auto_pad_token_{next_id}>"
        added = pipe.tokenizer.add_tokens([token])
        if added == 0:
            token = f"<auto_pad_token_{next_id}_{os.urandom(2).hex()}>"
            pipe.tokenizer.add_tokens([token])
    pipe.text_encoder.resize_token_embeddings(len(pipe.tokenizer))


def _align_text_encoder_embedding_for_checkpoint(pipe: StableDiffusionPipeline, state_dict: dict) -> None:
    embed_key = _find_token_embedding_key(state_dict)
    if embed_key is None:
        return

    checkpoint_embed = state_dict[embed_key]
    if not torch.is_tensor(checkpoint_embed) or checkpoint_embed.ndim != 2:
        return

    checkpoint_vocab_size = int(checkpoint_embed.shape[0])
    current_vocab_size = int(pipe.text_encoder.get_input_embeddings().weight.shape[0])

    if current_vocab_size < checkpoint_vocab_size:
        _ensure_tokenizer_size(pipe, checkpoint_vocab_size)
        current_vocab_size = int(pipe.text_encoder.get_input_embeddings().weight.shape[0])

    if current_vocab_size > checkpoint_vocab_size:
        pad_rows = current_vocab_size - checkpoint_vocab_size
        pad = torch.zeros(
            (pad_rows, checkpoint_embed.shape[1]),
            dtype=checkpoint_embed.dtype,
            device=checkpoint_embed.device,
        )
        state_dict[embed_key] = torch.cat([checkpoint_embed, pad], dim=0)
        print(
            f"[warn] checkpoint vocab ({checkpoint_vocab_size}) < current vocab ({current_vocab_size}); "
            f"padding token embeddings with {pad_rows} zero rows."
        )


def load_text_encoder_checkpoint(pipe: StableDiffusionPipeline, checkpoint_path: Path) -> None:
    state_dict = load_state_dict_from_path(checkpoint_path)
    _align_text_encoder_embedding_for_checkpoint(pipe, state_dict)
    load_result = pipe.text_encoder.load_state_dict(state_dict, strict=False)
    if load_result.missing_keys:
        print(f"[warn] missing keys while loading text-encoder checkpoint: {len(load_result.missing_keys)}")
    if load_result.unexpected_keys:
        print(f"[warn] unexpected keys while loading text-encoder checkpoint: {len(load_result.unexpected_keys)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate MVTEC samples using structural-attention checkpoint")
    parser.add_argument("mvtec_name", type=str, help="MVTEC product category used during training")
    parser.add_argument("mvtec_anomaly", type=str, help="Specific anomaly type to synthesize")
    parser.add_argument("num_images", type=int, help="Total images to materialize (existing files are skipped)")
    parser.add_argument("num_steps", type=int, help="Denoising steps per sample")
    parser.add_argument("--guidance-scale", type=float, default=float(os.environ.get("GUIDANCE_SCALE", 2.5)))
    parser.add_argument("--run-dir", type=str, default=os.environ.get("OUTPUT_DIR"))
    parser.add_argument("--mvtec-root", type=str, default=os.environ.get("MVTEC_ROOT"))
    parser.add_argument("--base-model", type=str, default=os.environ.get("MODEL_NAME"))
    parser.add_argument("--anomaly-filter", type=str, default=os.environ.get("MVTEC_ANOMALIES"))
    parser.add_argument("--checkpoint-step", type=int, default=None)
    parser.add_argument("--output-root", type=str, default="generate_data")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing generated png files.")
    parser.add_argument(
        "--ua-normal-token-num",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--ua-anomaly-token-num",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--ua-normal-token-prefix",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--ua-anomaly-token-prefix",
        type=str,
        default=None,
    )
    parser.add_argument("--blend-template", type=str, default=None)
    parser.add_argument("--fg-template", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.run_dir is None:
        raise ValueError("--run-dir or OUTPUT_DIR environment variable must be provided.")
    if args.mvtec_root is None:
        raise ValueError("--mvtec-root or MVTEC_ROOT environment variable must be provided.")
    if args.base_model is None:
        raise ValueError("--base-model or MODEL_NAME environment variable must be provided.")

    mvtec_root = Path(args.mvtec_root)
    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"Training run directory not found: {run_dir}")

    checkpoint_dir = discover_checkpoint(run_dir, args.checkpoint_step)

    weight_path = find_first_existing(
        [
            checkpoint_dir / "struct_attn_processors.bin",
            checkpoint_dir / "model_1.safetensors",
            checkpoint_dir / "pytorch_model_1.bin",
            run_dir / "struct_attn_processors.bin",
        ]
    )
    if weight_path is None:
        raise FileNotFoundError(
            f"No structural attention weight file found under {checkpoint_dir} or {run_dir}. "
            "Expected one of: struct_attn_processors.bin, model_1.safetensors, pytorch_model_1.bin"
        )

    text_encoder_ckpt_path = find_first_existing(
        [
            checkpoint_dir / "model.safetensors",
            checkpoint_dir / "pytorch_model.bin",
        ]
    )

    metadata_path = find_first_existing(
        [checkpoint_dir / "struct_attn_metadata.json", run_dir / "struct_attn_metadata.json"]
    )
    metadata = read_json_if_exists(metadata_path) or {}
    struct_meta = metadata.get("struct_attn", {})
    ua_meta = metadata.get("ua", {})

    ua_normal_token_num = pick(
        args.ua_normal_token_num,
        ua_meta.get("normal_token_num"),
        str_to_int(os.environ.get("UA_NORMAL_TOKEN_NUM"), 1),
    )
    ua_anomaly_token_num = pick(
        args.ua_anomaly_token_num,
        ua_meta.get("anomaly_token_num"),
        str_to_int(os.environ.get("UA_ANOMALY_TOKEN_NUM"), 4),
    )
    ua_normal_token_prefix = pick(
        args.ua_normal_token_prefix,
        ua_meta.get("normal_prefix"),
        os.environ.get("UA_NORMAL_TOKEN_PREFIX", "ob"),
    )
    ua_anomaly_token_prefix = pick(
        args.ua_anomaly_token_prefix,
        ua_meta.get("anomaly_prefix"),
        os.environ.get("UA_ANOMALY_TOKEN_PREFIX", "sks"),
    )
    blend_template = pick(
        args.blend_template,
        ua_meta.get("blend_template"),
        os.environ.get("UA_PROMPT_TEMPLATE_BLEND", "a {ob_tokens} with {sks_tokens}"),
    )
    fg_template = pick(
        args.fg_template,
        ua_meta.get("fg_template"),
        os.environ.get("UA_PROMPT_TEMPLATE_FG", "{sks_tokens}"),
    )
    num_frames = int(pick(None, struct_meta.get("num_frames"), 2))
    interaction_strategy = str(pick(None, struct_meta.get("interaction_strategy"), "temporal"))
    csa_local_window = int(pick(None, struct_meta.get("csa_local_window"), 9))
    timestep_gate_enabled = bool(pick(None, struct_meta.get("timestep_gate_enabled"), False))
    timestep_gate_target = str(pick(None, struct_meta.get("timestep_gate_target"), "csa"))
    timestep_gate_init_bias = float(pick(None, struct_meta.get("timestep_gate_init_bias"), 0.0))
    timestep_gate_init_slope = float(pick(None, struct_meta.get("timestep_gate_init_slope"), 0.0))
    adaptive_bottleneck = bool(pick(None, struct_meta.get("adaptive_bottleneck"), False))
    bottleneck_ratio = float(pick(None, struct_meta.get("bottleneck_ratio"), 0.25))
    adaptive_min_ratio = float(pick(None, struct_meta.get("adaptive_min_ratio"), 0.125))
    adaptive_max_ratio = float(pick(None, struct_meta.get("adaptive_max_ratio"), 0.25))
    adaptive_init_ratio = float(pick(None, struct_meta.get("adaptive_init_ratio"), adaptive_max_ratio))
    adaptive_sharpness = float(pick(None, struct_meta.get("adaptive_sharpness"), 12.0))
    adaptive_init_down_ratio = pick(None, struct_meta.get("adaptive_init_down_ratio"), None)
    adaptive_init_mid_ratio = pick(None, struct_meta.get("adaptive_init_mid_ratio"), None)
    adaptive_init_up_ratio = pick(None, struct_meta.get("adaptive_init_up_ratio"), None)
    if adaptive_init_down_ratio is not None:
        adaptive_init_down_ratio = float(adaptive_init_down_ratio)
    if adaptive_init_mid_ratio is not None:
        adaptive_init_mid_ratio = float(adaptive_init_mid_ratio)
    if adaptive_init_up_ratio is not None:
        adaptive_init_up_ratio = float(adaptive_init_up_ratio)
    zero_init = bool(pick(None, struct_meta.get("zero_init"), True))
    struct_state_dict = load_state_dict_from_path(weight_path)

    inferred_ratio = infer_struct_bottleneck_ratio(struct_state_dict)
    checkpoint_has_adaptive = has_adaptive_ratio_params(struct_state_dict)
    if inferred_ratio is not None:
        if checkpoint_has_adaptive and not adaptive_bottleneck:
            adaptive_bottleneck = True
            print("[warn] checkpoint contains adaptive ratio params; enabling adaptive bottleneck for inference.")
        if adaptive_bottleneck:
            if abs(adaptive_max_ratio - inferred_ratio) > 1e-6:
                print(
                    f"[warn] overriding adaptive_max_ratio from {adaptive_max_ratio:.6f} "
                    f"to inferred {inferred_ratio:.6f} to match checkpoint."
                )
            adaptive_max_ratio = inferred_ratio
            if adaptive_min_ratio > adaptive_max_ratio:
                adaptive_min_ratio = max(min(adaptive_max_ratio * 0.5, adaptive_max_ratio), 1e-6)
            adaptive_init_ratio = min(max(adaptive_init_ratio, adaptive_min_ratio), adaptive_max_ratio)
            if adaptive_init_down_ratio is not None:
                adaptive_init_down_ratio = min(max(adaptive_init_down_ratio, adaptive_min_ratio), adaptive_max_ratio)
            if adaptive_init_mid_ratio is not None:
                adaptive_init_mid_ratio = min(max(adaptive_init_mid_ratio, adaptive_min_ratio), adaptive_max_ratio)
            if adaptive_init_up_ratio is not None:
                adaptive_init_up_ratio = min(max(adaptive_init_up_ratio, adaptive_min_ratio), adaptive_max_ratio)
        else:
            if abs(bottleneck_ratio - inferred_ratio) > 1e-6:
                print(
                    f"[warn] overriding bottleneck_ratio from {bottleneck_ratio:.6f} "
                    f"to inferred {inferred_ratio:.6f} to match checkpoint."
                )
            bottleneck_ratio = inferred_ratio

    anomaly_filter = parse_multi_value_arg(args.anomaly_filter)
    name_filter = parse_multi_value_arg(args.mvtec_name) or [args.mvtec_name]
    _, anomaly_keys = build_anomaly_records(
        mvtec_root,
        mvtec_names=name_filter,
        mvtec_anomaly_names=anomaly_filter,
        require_single_product=True,
    )
    if not anomaly_keys:
        raise ValueError("No anomaly categories detected with the provided MVTEC filters.")
    metadata_anomaly_keys = parse_metadata_anomaly_keys(metadata)
    if metadata_anomaly_keys is not None:
        anomaly_keys_for_tokens = metadata_anomaly_keys
        print(f"[info] using anomaly_keys from checkpoint metadata (count={len(anomaly_keys_for_tokens)}).")
    else:
        anomaly_keys_for_tokens = anomaly_keys

    ob_tokens, sks_tokens = resolve_prompt_tokens(
        anomaly_keys_for_tokens,
        args.mvtec_name,
        args.mvtec_anomaly,
        ua_normal_token_prefix,
        ua_anomaly_token_prefix,
        ua_normal_token_num,
        ua_anomaly_token_num,
    )
    blend_prompt = format_ua_prompt(blend_template, ob_tokens, sks_tokens)
    fg_prompt = format_ua_prompt(fg_template, ob_tokens, sks_tokens)

    ua_path = find_first_existing([checkpoint_dir / "ua_embeddings.pt", run_dir / "ua_embeddings.pt"])
    if ua_path is None and text_encoder_ckpt_path is None:
        raise FileNotFoundError(
            f"Neither UA embeddings nor text-encoder checkpoint found under {checkpoint_dir} / {run_dir}."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.float16 if device.type == "cuda" else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(
        args.base_model,
        torch_dtype=torch_dtype,
        safety_checker=None,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    num_anomaly_categories = int(
        pick(None, metadata.get("num_anomaly_categories"), len(anomaly_keys_for_tokens))
    )
    all_ua_tokens = build_all_ua_tokens(
        num_anomaly_categories=num_anomaly_categories,
        ua_normal_token_prefix=ua_normal_token_prefix,
        ua_anomaly_token_prefix=ua_anomaly_token_prefix,
        ua_normal_token_num=ua_normal_token_num,
        ua_anomaly_token_num=ua_anomaly_token_num,
    )

    if text_encoder_ckpt_path is not None:
        ensure_tokens_registered(pipe, all_ua_tokens)
        load_text_encoder_checkpoint(pipe, text_encoder_ckpt_path)
    elif ua_path is not None:
        load_ua_embeddings(pipe, ua_path)

    struct_procs = build_unet_struct_attn_processors(
        pipe.unet,
        num_frames=num_frames,
        bottleneck_ratio=bottleneck_ratio,
        zero_init=zero_init,
        interaction_strategy=interaction_strategy,
        csa_local_window=csa_local_window,
        timestep_gate_enabled=timestep_gate_enabled,
        timestep_gate_target=timestep_gate_target,
        timestep_gate_init_bias=timestep_gate_init_bias,
        timestep_gate_init_slope=timestep_gate_init_slope,
        adaptive_bottleneck=adaptive_bottleneck,
        adaptive_min_ratio=adaptive_min_ratio,
        adaptive_max_ratio=adaptive_max_ratio,
        adaptive_init_ratio=adaptive_init_ratio,
        adaptive_sharpness=adaptive_sharpness,
        adaptive_init_down_ratio=adaptive_init_down_ratio,
        adaptive_init_mid_ratio=adaptive_init_mid_ratio,
        adaptive_init_up_ratio=adaptive_init_up_ratio,
    )
    pipe.unet.set_attn_processor(struct_procs)
    struct_layers = AttnProcsLayers(pipe.unet.attn_processors)

    load_result = struct_layers.load_state_dict(struct_state_dict, strict=False)
    if load_result.missing_keys:
        print(f"[warn] missing keys while loading structural-attn weights: {len(load_result.missing_keys)}")
    if load_result.unexpected_keys:
        print(f"[warn] unexpected keys while loading structural-attn weights: {len(load_result.unexpected_keys)}")
    struct_layers.to(device=device, dtype=pipe.unet.dtype)
    struct_layers.eval()

    target_root = Path(args.output_root) / args.mvtec_name / args.mvtec_anomaly
    image_dir = target_root / "image"
    fg_dir = target_root / "fg"
    image_dir.mkdir(parents=True, exist_ok=True)
    fg_dir.mkdir(parents=True, exist_ok=True)

    if args.overwrite:
        for p in image_dir.glob("*.png"):
            p.unlink()
        for p in fg_dir.glob("*.png"):
            p.unlink()

    existing_count = len(list(image_dir.glob("*.png")))
    total_target = args.num_images

    print(f"Run dir: {run_dir}")
    print(f"Checkpoint dir: {checkpoint_dir}")
    print(f"Loaded structural-attn weights: {weight_path}")
    if metadata_path is not None:
        print(f"Loaded metadata: {metadata_path}")
    if text_encoder_ckpt_path is not None:
        print(f"Loaded text-encoder checkpoint: {text_encoder_ckpt_path}")
    elif ua_path is not None:
        print(f"Loaded UA embeddings: {ua_path}")
    print(
        "Interaction config | strategy={} local_window={} timestep_gate={} ({})".format(
            interaction_strategy,
            csa_local_window,
            str(timestep_gate_enabled),
            timestep_gate_target,
        )
    )
    if adaptive_bottleneck:
        print(
            "Bottleneck config | adaptive=True min={:.6f} max={:.6f} init={:.6f}".format(
                adaptive_min_ratio, adaptive_max_ratio, adaptive_init_ratio
            )
        )
    else:
        print(f"Bottleneck config | adaptive=False ratio={bottleneck_ratio:.6f}")
    print(f"Prompts | blend: '{blend_prompt}' | fg: '{fg_prompt}'")

    if existing_count >= total_target:
        print(f"Already have {existing_count} images in {image_dir}. Nothing to do.")
        return

    pipe_cross_attention_kwargs = None
    if timestep_gate_enabled:
        pipe_cross_attention_kwargs = {
            "inject_timestep": True,
            "interaction_num_train_timesteps": int(getattr(pipe.scheduler.config, "num_train_timesteps", 1000)),
        }

    for idx in range(existing_count, total_target):
        generator = None
        if args.seed is not None:
            generator = torch.Generator(device=device)
            generator.manual_seed(args.seed + idx)

        result = pipe(
            prompt_blend=blend_prompt,
            prompt_fg=fg_prompt,
            num_inference_steps=args.num_steps,
            guidance_scale=args.guidance_scale,
            generator=generator,
            cross_attention_kwargs=pipe_cross_attention_kwargs,
        )
        if len(result.images) < 2:
            raise RuntimeError("Pipeline did not return both blend and foreground images.")

        blend_path = image_dir / f"{idx}.png"
        fg_path = fg_dir / f"{idx}.png"
        result.images[0].save(blend_path)
        result.images[1].save(fg_path)
        print(f"[{idx+1}/{total_target}] saved blend->{blend_path} fg->{fg_path}")


if __name__ == "__main__":
    main()
