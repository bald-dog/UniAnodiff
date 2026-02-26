#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

export CONDA_ENV=${CONDA_ENV:-"inpaint"}
if [[ -f ~/anaconda3/etc/profile.d/conda.sh ]]; then
  source ~/anaconda3/etc/profile.d/conda.sh
  conda activate "$CONDA_ENV"
fi

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export MVTEC_ROOT=${MVTEC_ROOT:-"$SCRIPT_DIR/data/mvtec_anomaly_detection"}
export MODEL_NAME=${MODEL_NAME:-"runwayml/stable-diffusion-v1-5"}

export TRAIN_PRODUCTS=${TRAIN_PRODUCTS:-"tile"}  # space-separated list
export MVTEC_ANOMALIES=${MVTEC_ANOMALIES:-"all"}
export INSTANCE_DIR="$MVTEC_ROOT"
export OUTPUT_ROOT=${OUTPUT_ROOT:-"unified_generate"}
if [[ "$OUTPUT_ROOT" != /* ]]; then
  OUTPUT_ROOT="$SCRIPT_DIR/$OUTPUT_ROOT"
fi
export OUTPUT_DIR_TEMPLATE=${OUTPUT_DIR_TEMPLATE:-"{OUTPUT_ROOT}/{NAME}_struct_attn"}  # supports {NAME} and {OUTPUT_ROOT}
export TRAIN_PRECISION=${TRAIN_PRECISION:-"bf16"}  # no=fp32, fp16, bf16
export RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-""}
export CHECKPOINTING_STEPS=${CHECKPOINTING_STEPS:-6000}
export MAX_TRAIN_STEPS=${MAX_TRAIN_STEPS:-6000}
export NOISE_MODE=${NOISE_MODE:-"independent"}         # shared / independent
export CONSISTENCY_WEIGHT=${CONSISTENCY_WEIGHT:-0.0}
export STRUCT_BOTTLENECK_RATIO=${STRUCT_BOTTLENECK_RATIO:-0.25}
# export STRUCT_INTERACTION_STRATEGY=${STRUCT_INTERACTION_STRATEGY:-"temporal"}
# export STRUCT_INTERACTION_STRATEGY="csa_diag"    # 对角 CSA
# export STRUCT_INTERACTION_STRATEGY="csa_local"   # 局部 CSA
# export STRUCT_INTERACTION_STRATEGY="temporal_csa_diag"   # 时序 + 对角 CSA
export STRUCT_INTERACTION_STRATEGY="temporal_csa_local"  # 时序 + 局部 CSA
export STRUCT_CSA_LOCAL_WINDOW=${STRUCT_CSA_LOCAL_WINDOW:-3}
export STRUCT_TIMESTEP_GATE=${STRUCT_TIMESTEP_GATE:-1}  # 0/1
export STRUCT_TIMESTEP_GATE_TARGET=${STRUCT_TIMESTEP_GATE_TARGET:-"both"}  # csa / temporal / both
export STRUCT_TIMESTEP_GATE_INIT_BIAS=${STRUCT_TIMESTEP_GATE_INIT_BIAS:-0.0}
export STRUCT_TIMESTEP_GATE_INIT_SLOPE=${STRUCT_TIMESTEP_GATE_INIT_SLOPE:-0.0}
export STRUCT_ADAPTIVE_BOTTLENECK=${STRUCT_ADAPTIVE_BOTTLENECK:-1}  # 0/1
export STRUCT_ADAPTIVE_MIN_RATIO=${STRUCT_ADAPTIVE_MIN_RATIO:-0.01}
export STRUCT_ADAPTIVE_MAX_RATIO=${STRUCT_ADAPTIVE_MAX_RATIO:-0.5}
export STRUCT_ADAPTIVE_INIT_RATIO=${STRUCT_ADAPTIVE_INIT_RATIO:-0.25}
export STRUCT_ADAPTIVE_SHARPNESS=${STRUCT_ADAPTIVE_SHARPNESS:-12.0}
export STRUCT_ADAPTIVE_INIT_DOWN_RATIO=${STRUCT_ADAPTIVE_INIT_DOWN_RATIO:-}
export STRUCT_ADAPTIVE_INIT_MID_RATIO=${STRUCT_ADAPTIVE_INIT_MID_RATIO:-}
export STRUCT_ADAPTIVE_INIT_UP_RATIO=${STRUCT_ADAPTIVE_INIT_UP_RATIO:-}
export SAMPLE_KEEP_RATIO=${SAMPLE_KEEP_RATIO:-0.3334}
export USE_GOOD_AS_ANOMALY=${USE_GOOD_AS_ANOMALY:-1}   # 0/1
export GOOD_KEEP_RATIO=${GOOD_KEEP_RATIO:-0.3334}
export GOOD_SAMPLE_FG_MODE=${GOOD_SAMPLE_FG_MODE:-"full_image"}  # full_image / empty_mask
export BLEND_LOSS_WEIGHT=${BLEND_LOSS_WEIGHT:-1.8}
export FG_LOSS_WEIGHT=${FG_LOSS_WEIGHT:-1.0}
export UA_PROMPT_TEMPLATE_BLEND=${UA_PROMPT_TEMPLATE_BLEND:-"a {ob_tokens} with {sks_tokens}"}
export UA_PROMPT_TEMPLATE_FG=${UA_PROMPT_TEMPLATE_FG:-"{sks_tokens}"}
export USE_8BIT_ADAM=${USE_8BIT_ADAM:-0}

export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-"max_split_size_mb:128"}

EXTRA_ARGS=()
if [[ "$USE_8BIT_ADAM" == "1" ]]; then
  if python -c "import bitsandbytes" >/dev/null 2>&1; then
    echo "[train_struct_attn] USE_8BIT_ADAM=1, enabling --use_8bit_adam."
    EXTRA_ARGS+=(--use_8bit_adam)
  else
    echo "[train_struct_attn] USE_8BIT_ADAM=1 but bitsandbytes not found, fallback to torch AdamW."
  fi
else
  echo "[train_struct_attn] defaulting to torch AdamW (8bit Adam disabled)."
fi

STRUCT_ARGS=(
  --struct_bottleneck_ratio="$STRUCT_BOTTLENECK_RATIO"
  --struct_interaction_strategy="$STRUCT_INTERACTION_STRATEGY"
  --struct_csa_local_window="$STRUCT_CSA_LOCAL_WINDOW"
)
if [[ "$STRUCT_TIMESTEP_GATE" == "1" ]]; then
  echo "[train_struct_attn] enabling timestep gate target=$STRUCT_TIMESTEP_GATE_TARGET"
  STRUCT_ARGS+=(--struct_timestep_gate)
  STRUCT_ARGS+=(--struct_timestep_gate_target="$STRUCT_TIMESTEP_GATE_TARGET")
  STRUCT_ARGS+=(--struct_timestep_gate_init_bias="$STRUCT_TIMESTEP_GATE_INIT_BIAS")
  STRUCT_ARGS+=(--struct_timestep_gate_init_slope="$STRUCT_TIMESTEP_GATE_INIT_SLOPE")
else
  echo "[train_struct_attn] timestep gate disabled."
fi
if [[ "$STRUCT_ADAPTIVE_BOTTLENECK" == "1" ]]; then
  echo "[train_struct_attn] STRUCT_ADAPTIVE_BOTTLENECK=1, enabling learned adaptive bottleneck."
  STRUCT_ARGS+=(--struct_adaptive_bottleneck)
  STRUCT_ARGS+=(--struct_adaptive_min_ratio="$STRUCT_ADAPTIVE_MIN_RATIO")
  STRUCT_ARGS+=(--struct_adaptive_max_ratio="$STRUCT_ADAPTIVE_MAX_RATIO")
  STRUCT_ARGS+=(--struct_adaptive_init_ratio="$STRUCT_ADAPTIVE_INIT_RATIO")
  STRUCT_ARGS+=(--struct_adaptive_sharpness="$STRUCT_ADAPTIVE_SHARPNESS")
  if [[ -n "$STRUCT_ADAPTIVE_INIT_DOWN_RATIO" ]]; then
    STRUCT_ARGS+=(--struct_adaptive_init_down_ratio="$STRUCT_ADAPTIVE_INIT_DOWN_RATIO")
  fi
  if [[ -n "$STRUCT_ADAPTIVE_INIT_MID_RATIO" ]]; then
    STRUCT_ARGS+=(--struct_adaptive_init_mid_ratio="$STRUCT_ADAPTIVE_INIT_MID_RATIO")
  fi
  if [[ -n "$STRUCT_ADAPTIVE_INIT_UP_RATIO" ]]; then
    STRUCT_ARGS+=(--struct_adaptive_init_up_ratio="$STRUCT_ADAPTIVE_INIT_UP_RATIO")
  fi
else
  echo "[train_struct_attn] using manual bottleneck ratio: $STRUCT_BOTTLENECK_RATIO"
fi
if [[ "$USE_GOOD_AS_ANOMALY" == "1" ]]; then
  echo "[train_struct_attn] enabling good-as-anomaly training, good_keep_ratio=$GOOD_KEEP_RATIO mode=$GOOD_SAMPLE_FG_MODE"
  STRUCT_ARGS+=(--include_good_as_anomaly)
  STRUCT_ARGS+=(--good_keep_ratio="$GOOD_KEEP_RATIO")
  STRUCT_ARGS+=(--good_sample_fg_mode="$GOOD_SAMPLE_FG_MODE")
else
  echo "[train_struct_attn] good-as-anomaly disabled."
fi

if [[ -n "$RESUME_FROM_CHECKPOINT" ]]; then
  EXTRA_ARGS+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
  echo "[train_struct_attn] resume from checkpoint: $RESUME_FROM_CHECKPOINT"
else
  echo "[train_struct_attn] start a fresh run (no checkpoint resume)."
fi

if ! [[ "$CHECKPOINTING_STEPS" =~ ^[0-9]+$ ]]; then
  echo "[train_struct_attn] invalid CHECKPOINTING_STEPS='$CHECKPOINTING_STEPS' (must be integer >= 0)."
  exit 1
fi
if ! [[ "$MAX_TRAIN_STEPS" =~ ^[0-9]+$ ]]; then
  echo "[train_struct_attn] invalid MAX_TRAIN_STEPS='$MAX_TRAIN_STEPS' (must be integer > 0)."
  exit 1
fi

echo "[train_struct_attn] mixed_precision=$TRAIN_PRECISION checkpointing_steps=$CHECKPOINTING_STEPS max_steps=$MAX_TRAIN_STEPS strategy=$STRUCT_INTERACTION_STRATEGY"

read -r -a _PRODUCTS <<< "$TRAIN_PRODUCTS"
if [[ "${#_PRODUCTS[@]}" -eq 0 ]]; then
  echo "[train_struct_attn] TRAIN_PRODUCTS is empty."
  exit 1
fi

for NAME in "${_PRODUCTS[@]}"; do
  if [[ -z "$NAME" ]]; then
    continue
  fi

  OUTPUT_DIR="${OUTPUT_DIR_TEMPLATE//\{NAME\}/$NAME}"
  OUTPUT_DIR="${OUTPUT_DIR//\{OUTPUT_ROOT\}/$OUTPUT_ROOT}"

  echo "=================================================="
  echo "[train_struct_attn] product=$NAME output_dir=$OUTPUT_DIR"
  echo "=================================================="

  CUR_EXTRA_ARGS=("${EXTRA_ARGS[@]}")
  if [[ -n "$RESUME_FROM_CHECKPOINT" ]]; then
    RESUME_PATH="${RESUME_FROM_CHECKPOINT//\{NAME\}/$NAME}"
    RESUME_PATH="${RESUME_PATH//\{OUTPUT_DIR\}/$OUTPUT_DIR}"
    CUR_EXTRA_ARGS+=(--resume_from_checkpoint "$RESUME_PATH")
    echo "[train_struct_attn] resume from checkpoint: $RESUME_PATH"
  fi

  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES accelerate launch \
    --main_process_port=30011 \
    "$SCRIPT_DIR/train_dreambooth_struct_attn.py" \
    --pretrained_model_name_or_path="$MODEL_NAME" \
    --instance_data_dir="$INSTANCE_DIR" \
    --output_dir="$OUTPUT_DIR" \
    --instance_prompt="" \
    --resolution=512 \
    --train_batch_size=1 \
    --gradient_accumulation_steps=4 \
    --learning_rate=2e-5 \
    --ua_token_embedding_learning_rate=4e-5 \
    --lr_scheduler="constant" \
    --lr_warmup_steps=0 \
    --checkpointing_steps="$CHECKPOINTING_STEPS" \
    --max_train_steps="$MAX_TRAIN_STEPS" \
    --mvtec_name="$NAME" \
    --mvtec_anamaly_name="$MVTEC_ANOMALIES" \
    --ua_normal_token_num=1 \
    --ua_anomaly_token_num=4 \
    --ua_prompt_template_blend="$UA_PROMPT_TEMPLATE_BLEND" \
    --ua_prompt_template_fg="$UA_PROMPT_TEMPLATE_FG" \
    "${STRUCT_ARGS[@]}" \
    --noise_mode="$NOISE_MODE" \
    --consistency_weight="$CONSISTENCY_WEIGHT" \
    --sample_keep_ratio="$SAMPLE_KEEP_RATIO" \
    --blend_loss_weight="$BLEND_LOSS_WEIGHT" \
    --fg_loss_weight="$FG_LOSS_WEIGHT" \
    "${CUR_EXTRA_ARGS[@]}" \
    --seed=32 \
    --mixed_precision="$TRAIN_PRECISION"
done
