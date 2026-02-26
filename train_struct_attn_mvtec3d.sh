#!/bin/bash
set -euo pipefail

# Train UniAnoDiff (struct-attn) on MVTec 3D using:
#   test/<defect>/rgb  as blend image source
#   test/<defect>/gt   as mask source
#
# This wrapper first builds a lightweight symlinked MVTec-style view:
#   <LAYOUT_ROOT>/<product>/test/<defect>        -> .../test/<defect>/rgb
#   <LAYOUT_ROOT>/<product>/ground_truth/<defect> -> .../test/<defect>/gt
# Then it calls `train_struct_attn.sh` with that layout root.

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

export TRAIN_PRODUCTS=${TRAIN_PRODUCTS:-"bagel cable_gland carrot cookie dowel foam peach potato rope tire"}
export MVTEC_ANOMALIES=${MVTEC_ANOMALIES:-"all"}
export OUTPUT_ROOT=${OUTPUT_ROOT:-"unified_generate_mvtec3d"}
export USE_GOOD_AS_ANOMALY=${USE_GOOD_AS_ANOMALY:-0}
export INCLUDE_GOOD=${INCLUDE_GOOD:-0}

prepare_mvtec3d_layout() {
  local src_root="$1"
  local dst_root="$2"

  if [[ ! -d "$src_root" ]]; then
    echo "[train_struct_attn_mvtec3d] MVTEC3D_RAW_ROOT not found: '$src_root'"
    exit 1
  fi

  if [[ -d "$dst_root" && "$MVTEC3D_REBUILD_LAYOUT" != "1" ]]; then
    echo "[train_struct_attn_mvtec3d] reusing existing layout: $dst_root"
    return
  fi

  echo "[train_struct_attn_mvtec3d] building layout at: $dst_root"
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

echo "[train_struct_attn_mvtec3d] raw_root=$MVTEC3D_RAW_ROOT"
echo "[train_struct_attn_mvtec3d] layout_root=$MVTEC3D_LAYOUT_ROOT"
echo "[train_struct_attn_mvtec3d] products=$TRAIN_PRODUCTS"
echo "[train_struct_attn_mvtec3d] anomalies=$MVTEC_ANOMALIES"

if [[ "$PREP_ONLY" == "1" ]]; then
  echo "[train_struct_attn_mvtec3d] PREP_ONLY=1, stop after layout preparation."
  exit 0
fi

MVTEC_ROOT="$MVTEC3D_LAYOUT_ROOT" \
TRAIN_PRODUCTS="$TRAIN_PRODUCTS" \
MVTEC_ANOMALIES="$MVTEC_ANOMALIES" \
OUTPUT_ROOT="$OUTPUT_ROOT" \
USE_GOOD_AS_ANOMALY="$USE_GOOD_AS_ANOMALY" \
INCLUDE_GOOD="$INCLUDE_GOOD" \
bash "$SCRIPT_DIR/train_struct_attn.sh"
