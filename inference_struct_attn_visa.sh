#!/bin/bash
set -euo pipefail

# Inference for VisA (SeaS "VisA_type" format).
#
# Usage examples:
#   bash inference_struct_attn_visa.sh
#   NAME=candle ANOMALY=all NUMBERS=50 STEPS=50 bash inference_struct_attn_visa.sh
#   NAME=pcb1 ANOMALY_LIST="combined,missing" NUMBERS=100 bash inference_struct_attn_visa.sh
#
# Outputs default to:
#   dual-unified_multidefect_scheme_c/generate_data_visa/<product>/<defect>/{image,mask}/...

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

export VISA_ROOT=${VISA_ROOT:-"$SCRIPT_DIR/data/visa"}
export MODEL_NAME=${MODEL_NAME:-"runwayml/stable-diffusion-v1-5"}

export NAME=${NAME:-"candle"}
export OUTPUT_DIR=${OUTPUT_DIR:-"unified_generate_visa/${NAME}_struct_attn"}
if [[ "$OUTPUT_DIR" != /* ]]; then
  OUTPUT_DIR="$SCRIPT_DIR/$OUTPUT_DIR"
fi

export VISA_ANOMALIES=${VISA_ANOMALIES:-"all"}  # training-time anomaly filter (optional)
export UA_PROMPT_TEMPLATE_BLEND=${UA_PROMPT_TEMPLATE_BLEND:-"a {ob_tokens} with {sks_tokens}"}
export UA_PROMPT_TEMPLATE_FG=${UA_PROMPT_TEMPLATE_FG:-"{sks_tokens}"}

# Generation knobs
export GUIDANCE_SCALE=${GUIDANCE_SCALE:-2.0}  # VisA typically uses smaller guidance
export ANOMALY=${ANOMALY:-"all"}
export ANOMALY_LIST=${ANOMALY_LIST:-""}   # comma-separated, overrides ANOMALY
export NUMBERS=${NUMBERS:-10}
export STEPS=${STEPS:-50}
export OVERWRITE=${OVERWRITE:-1}
export INCLUDE_GOOD=${INCLUDE_GOOD:-0}    # VisA 'good' is usually not used as a defect target
export GEN_OUTPUT_ROOT=${GEN_OUTPUT_ROOT:-"generate_data_visa"}

if [[ ! -d "$OUTPUT_DIR" ]]; then
  echo "[inference_struct_attn_visa] run dir not found: '$OUTPUT_DIR'"
  echo "[inference_struct_attn_visa] train first: bash train_struct_attn_visa.sh"
  exit 1
fi
if [[ ! -d "$VISA_ROOT/$NAME/test" ]]; then
  echo "[inference_struct_attn_visa] test dir not found: '$VISA_ROOT/$NAME/test'"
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
  while IFS= read -r d; do
    append_unique_anomaly "$(basename "$d")"
  done < <(find "$VISA_ROOT/$NAME/test" -mindepth 1 -maxdepth 1 -type d | sort)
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
  echo "[inference_struct_attn_visa] no valid anomaly targets resolved."
  exit 1
fi

echo "[inference_struct_attn_visa] product=$NAME anomalies=${TARGET_ANOMALIES[*]} count=${#TARGET_ANOMALIES[@]}"

for cur_anomaly in "${TARGET_ANOMALIES[@]}"; do
  echo "[inference_struct_attn_visa] running anomaly: $cur_anomaly"
  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES python inference_struct_attn.py \
    "$NAME" "$cur_anomaly" "$NUMBERS" "$STEPS" \
    --run-dir "$OUTPUT_DIR" \
    --mvtec-root "$VISA_ROOT" \
    --base-model "$MODEL_NAME" \
    --anomaly-filter "$VISA_ANOMALIES" \
    --guidance-scale "$GUIDANCE_SCALE" \
    --output-root "$GEN_OUTPUT_ROOT" \
    --blend-template "$UA_PROMPT_TEMPLATE_BLEND" \
    --fg-template "$UA_PROMPT_TEMPLATE_FG" \
    "${EXTRA_ARGS[@]}"
done
