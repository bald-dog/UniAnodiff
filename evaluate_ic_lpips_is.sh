#!/bin/bash
set -euo pipefail

source ~/anaconda3/etc/profile.d/conda.sh
conda activate inpaint

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export GPU_ID=${GPU_ID:-0}

export IMAGE_DIR=${IMAGE_DIR:-"/media/phpc/4BFFAD562EF4347D/anomaly_detection/DualAnoDiff/dual-unified_multidefect_scheme_c/generate_data/hazelnut/crack/image"}
export MVTEC_ROOT=${MVTEC_ROOT:-"/media/phpc/4BFFAD562EF4347D/anomaly_detection/programs/SeaS2/data/mvtec_anomaly_detection"}
export SAMPLE_NAME=${SAMPLE_NAME:-"hazelnut"}
export ANOMALY_NAME=${ANOMALY_NAME:-"crack"}
export OUTPUT_CSV=${OUTPUT_CSV:-"eval_result/hazelnut_crack_ic_lpips_is.csv"}

echo "[evaluate_ic_lpips_is] image_dir=$IMAGE_DIR"
echo "[evaluate_ic_lpips_is] sample/anomaly=$SAMPLE_NAME/$ANOMALY_NAME"
echo "[evaluate_ic_lpips_is] output_csv=$OUTPUT_CSV"

python compute_ic_lpips_is.py \
  --image_dir "$IMAGE_DIR" \
  --mvtec_root "$MVTEC_ROOT" \
  --sample_name "$SAMPLE_NAME" \
  --anomaly_name "$ANOMALY_NAME" \
  --gpu_id "$GPU_ID" \
  --output_csv "$OUTPUT_CSV"
