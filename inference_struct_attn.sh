#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

set +u
export CONDA_ENV=${CONDA_ENV:-"inpaint"}
if [[ -f ~/anaconda3/etc/profile.d/conda.sh ]]; then
  source ~/anaconda3/etc/profile.d/conda.sh
  conda activate "$CONDA_ENV"
fi
set -u

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export MVTEC_ROOT=${MVTEC_ROOT:-"$SCRIPT_DIR/data/mvtec_anomaly_detection"}
export MODEL_NAME=${MODEL_NAME:-"runwayml/stable-diffusion-v1-5"}
export NAME=${NAME:-"tile"}
export OUTPUT_DIR=${OUTPUT_DIR:-"unified_generate/${NAME}_struct_attn"}
if [[ "$OUTPUT_DIR" != /* ]]; then
  OUTPUT_DIR="$SCRIPT_DIR/$OUTPUT_DIR"
fi
export MVTEC_ANOMALIES=${MVTEC_ANOMALIES:-"all"}
export UA_NORMAL_TOKEN_NUM=${UA_NORMAL_TOKEN_NUM:-1}
export UA_ANOMALY_TOKEN_NUM=${UA_ANOMALY_TOKEN_NUM:-4}
export UA_NORMAL_TOKEN_PREFIX=${UA_NORMAL_TOKEN_PREFIX:-"ob"}
export UA_ANOMALY_TOKEN_PREFIX=${UA_ANOMALY_TOKEN_PREFIX:-"sks"}
export UA_PROMPT_TEMPLATE_BLEND=${UA_PROMPT_TEMPLATE_BLEND:-"a {ob_tokens} with {sks_tokens}"}
export UA_PROMPT_TEMPLATE_FG=${UA_PROMPT_TEMPLATE_FG:-"{sks_tokens}"}
export GUIDANCE_SCALE=${GUIDANCE_SCALE:-2.5}
export ANOMALY=${ANOMALY:-"all"}
export ANOMALY_LIST=${ANOMALY_LIST:-""}   # 逗号分隔，优先级高于 ANOMALY
export NUMBERS=${NUMBERS:-10}
export STEPS=${STEPS:-50}
export OVERWRITE=${OVERWRITE:-1}
export INCLUDE_GOOD=${INCLUDE_GOOD:-1}    # 0/1, allow targeting "good" if trained
export GEN_OUTPUT_ROOT=${GEN_OUTPUT_ROOT:-"generate_data"}  # inference output root dir

if [[ ! -d "$OUTPUT_DIR" ]]; then
  echo "[inference_struct_attn] run dir not found: '$OUTPUT_DIR'"
  echo "[inference_struct_attn] train first: bash train_struct_attn.sh"
  exit 1
fi

EXTRA_ARGS=()
if [[ -n "${CHECKPOINT_STEP:-}" ]]; then
  EXTRA_ARGS+=(--checkpoint-step "$CHECKPOINT_STEP")
fi
if [[ "$OVERWRITE" == "1" ]]; then
  EXTRA_ARGS+=(--overwrite)
fi

TARGET_ANOMALIES=()

append_unique_anomaly() {
  local name="$1"
  if [[ -z "$name" ]]; then
    return
  fi
  if [[ "$name" == "good" && "$INCLUDE_GOOD" != "1" ]]; then
    return
  fi
  local item
  for item in "${TARGET_ANOMALIES[@]}"; do
    if [[ "$item" == "$name" ]]; then
      return
    fi
  done
  TARGET_ANOMALIES+=("$name")
}

if [[ -n "$ANOMALY_LIST" ]]; then
  IFS=',' read -r -a _ANOMALY_ARR <<< "$ANOMALY_LIST"
  for a in "${_ANOMALY_ARR[@]}"; do
    a="$(echo "$a" | xargs)"
    append_unique_anomaly "$a"
  done
elif [[ "$ANOMALY" == "all" ]]; then
  TEST_DIR="$MVTEC_ROOT/$NAME/test"
  if [[ ! -d "$TEST_DIR" ]]; then
    echo "[inference_struct_attn] test dir not found: '$TEST_DIR'"
    exit 1
  fi
  for d in "$TEST_DIR"/*; do
    [[ -d "$d" ]] || continue
    append_unique_anomaly "$(basename "$d")"
  done
elif [[ "$ANOMALY" == *","* ]]; then
  IFS=',' read -r -a _ANOMALY_ARR <<< "$ANOMALY"
  for a in "${_ANOMALY_ARR[@]}"; do
    a="$(echo "$a" | xargs)"
    append_unique_anomaly "$a"
  done
else
  append_unique_anomaly "$ANOMALY"
fi

if [[ "${#TARGET_ANOMALIES[@]}" -eq 0 ]]; then
  echo "[inference_struct_attn] no valid anomaly targets resolved."
  exit 1
fi

if [[ "$MVTEC_ANOMALIES" != "all" ]]; then
  IFS=',' read -r -a _ALLOW_ARR <<< "$MVTEC_ANOMALIES"
  FILTERED=()
  for a in "${TARGET_ANOMALIES[@]}"; do
    keep=0
    for allow in "${_ALLOW_ARR[@]}"; do
      allow="$(echo "$allow" | xargs)"
      if [[ "$a" == "$allow" ]]; then
        keep=1
        break
      fi
    done
    if [[ "$keep" -eq 1 ]]; then
      FILTERED+=("$a")
    fi
  done
  TARGET_ANOMALIES=("${FILTERED[@]}")
fi

if [[ "${#TARGET_ANOMALIES[@]}" -eq 0 ]]; then
  echo "[inference_struct_attn] no anomalies left after MVTEC_ANOMALIES filter ('$MVTEC_ANOMALIES')."
  exit 1
fi

echo "[inference_struct_attn] product=$NAME anomalies=${TARGET_ANOMALIES[*]} count=${#TARGET_ANOMALIES[@]}"

for cur_anomaly in "${TARGET_ANOMALIES[@]}"; do
  echo "[inference_struct_attn] running anomaly: $cur_anomaly"
  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES python inference_struct_attn.py \
    "$NAME" "$cur_anomaly" "$NUMBERS" "$STEPS" \
    --run-dir "$OUTPUT_DIR" \
    --mvtec-root "$MVTEC_ROOT" \
    --base-model "$MODEL_NAME" \
    --anomaly-filter "$MVTEC_ANOMALIES" \
    --guidance-scale "$GUIDANCE_SCALE" \
    --output-root "$GEN_OUTPUT_ROOT" \
    --blend-template "$UA_PROMPT_TEMPLATE_BLEND" \
    --fg-template "$UA_PROMPT_TEMPLATE_FG" \
    "${EXTRA_ARGS[@]}"
done
