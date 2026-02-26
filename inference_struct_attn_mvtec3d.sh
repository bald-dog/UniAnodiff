#!/bin/bash
set -euo pipefail

# Inference wrapper for MVTec 3D.
# Uses test/<defect>/rgb and test/<defect>/gt by first creating the same
# symlinked MVTec-style layout used in training.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

set +u
export CONDA_ENV=${CONDA_ENV:-"inpaint"}
if [[ -f ~/anaconda3/etc/profile.d/conda.sh ]]; then
  source ~/anaconda3/etc/profile.d/conda.sh
  conda activate "$CONDA_ENV"
fi
set -u

export MVTEC3D_RAW_ROOT=${MVTEC3D_RAW_ROOT:-"$SCRIPT_DIR/data/mvtec3d"}
export MVTEC3D_LAYOUT_ROOT=${MVTEC3D_LAYOUT_ROOT:-"$SCRIPT_DIR/mvtec3d_test_rgbgt_layout"}
export MVTEC3D_REBUILD_LAYOUT=${MVTEC3D_REBUILD_LAYOUT:-0}
export PREP_ONLY=${PREP_ONLY:-0}

export NAME=${NAME:-"bagel"}
if [[ "$NAME" == "cable" ]]; then
  echo "[inference_struct_attn_mvtec3d] NAME='cable' -> using MVTec3D product 'cable_gland'."
  NAME="cable_gland"
fi
export OUTPUT_DIR=${OUTPUT_DIR:-"unified_generate_mvtec3d/${NAME}_struct_attn"}
export GEN_OUTPUT_ROOT=${GEN_OUTPUT_ROOT:-"generate_data_mvtec3d"}
export MVTEC_ANOMALIES=${MVTEC_ANOMALIES:-"all"}
export ANOMALY=${ANOMALY:-"all"}
export ANOMALY_LIST=${ANOMALY_LIST:-""}
export INCLUDE_GOOD=${INCLUDE_GOOD:-0}

prepare_mvtec3d_layout() {
  local src_root="$1"
  local dst_root="$2"

  if [[ ! -d "$src_root" ]]; then
    echo "[inference_struct_attn_mvtec3d] MVTEC3D_RAW_ROOT not found: '$src_root'"
    exit 1
  fi

  if [[ -d "$dst_root" && "$MVTEC3D_REBUILD_LAYOUT" != "1" ]]; then
    echo "[inference_struct_attn_mvtec3d] reusing existing layout: $dst_root"
    return
  fi

  echo "[inference_struct_attn_mvtec3d] building layout at: $dst_root"
  rm -rf "$dst_root"
  mkdir -p "$dst_root"

  local product_dir product_name test_dir anomaly_dir anomaly_name
  for product_dir in "$src_root"/*; do
    [[ -d "$product_dir" ]] || continue
    product_name="$(basename "$product_dir")"
    test_dir="$product_dir/test"
    [[ -d "$test_dir" ]] || continue

    mkdir -p "$dst_root/$product_name/test" "$dst_root/$product_name/ground_truth"

    for anomaly_dir in "$test_dir"/*; do
      [[ -d "$anomaly_dir" ]] || continue
      anomaly_name="$(basename "$anomaly_dir")"

      if [[ ! -d "$anomaly_dir/rgb" || ! -d "$anomaly_dir/gt" ]]; then
        continue
      fi

      ln -sfn "$anomaly_dir/rgb" "$dst_root/$product_name/test/$anomaly_name"
      ln -sfn "$anomaly_dir/gt" "$dst_root/$product_name/ground_truth/$anomaly_name"
    done
  done
}

prepare_mvtec3d_layout "$MVTEC3D_RAW_ROOT" "$MVTEC3D_LAYOUT_ROOT"

echo "[inference_struct_attn_mvtec3d] raw_root=$MVTEC3D_RAW_ROOT"
echo "[inference_struct_attn_mvtec3d] layout_root=$MVTEC3D_LAYOUT_ROOT"
echo "[inference_struct_attn_mvtec3d] product=$NAME anomaly=$ANOMALY anomaly_list=$ANOMALY_LIST"

if [[ "$PREP_ONLY" == "1" ]]; then
  echo "[inference_struct_attn_mvtec3d] PREP_ONLY=1, stop after layout preparation."
  exit 0
fi

if [[ "$OUTPUT_DIR" != /* ]]; then
  OUTPUT_DIR="$SCRIPT_DIR/$OUTPUT_DIR"
fi
if [[ ! -d "$OUTPUT_DIR" ]]; then
  echo "[inference_struct_attn_mvtec3d] run dir not found: '$OUTPUT_DIR'"
  echo "[inference_struct_attn_mvtec3d] available run dirs:"
  find "$SCRIPT_DIR/unified_generate_mvtec3d" -mindepth 1 -maxdepth 1 -type d -printf "  - %f\n" 2>/dev/null || true
  echo "[inference_struct_attn_mvtec3d] train first: bash train_struct_attn_mvtec3d.sh"
  exit 1
fi

MVTEC_ROOT="$MVTEC3D_LAYOUT_ROOT" \
NAME="$NAME" \
OUTPUT_DIR="$OUTPUT_DIR" \
GEN_OUTPUT_ROOT="$GEN_OUTPUT_ROOT" \
MVTEC_ANOMALIES="$MVTEC_ANOMALIES" \
ANOMALY="$ANOMALY" \
ANOMALY_LIST="$ANOMALY_LIST" \
INCLUDE_GOOD="$INCLUDE_GOOD" \
bash "$SCRIPT_DIR/inference_struct_attn.sh"
