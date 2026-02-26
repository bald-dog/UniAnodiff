# UniAnoDiff (Uniﬁed AnomalyDiffusion)

This folder contains the **Struct-Attn mainline** of UniAnoDiff: a dual-stream (blend/fg) diffusion training + inference pipeline with structural attention interaction modules.

## Kept Mainline

- `train_struct_attn.sh`: main training launcher
- `inference_struct_attn.sh`: main inference launcher
- `train_struct_attn_mvtec3d.sh` / `inference_struct_attn_mvtec3d.sh`: MVTec 3D wrappers (use `test/*/{rgb,gt}`)
- `train_struct_attn_visa.sh` / `inference_struct_attn_visa.sh`: VisA wrappers (SeaS-style layout)
- `train_dreambooth_struct_attn.py`: training entrypoint
- `inference_struct_attn.py`: inference entrypoint
- `dual_struct_attention.py`: structural dual-stream attention modules

## Important Dependency

- `train_dreambooth_lora.py` is retained because `train_dreambooth_struct_attn.py` reuses its dataset / utility functions (`DreamBoothDataset`, `collate_fn`, UA-token helpers).

## Current Defaults (Struct-Attn)

- Prompt decoupling:
  - blend: `a {ob_tokens} with {sks_tokens}`
  - fg: `{sks_tokens}`
- Training defaults in `train_struct_attn.sh`:
  - `NOISE_MODE=independent`
  - `CONSISTENCY_WEIGHT=0.0`
  - `STRUCT_BOTTLENECK_RATIO=0.25`
  - `SAMPLE_KEEP_RATIO=1.0`
  - `BLEND_LOSS_WEIGHT=1.5`
  - `FG_LOSS_WEIGHT=1.0`
- Inference default in `inference_struct_attn.sh`:
  - `GUIDANCE_SCALE=2.5`

## Run

### MVTec (2D)

```bash
# Put dataset under ./data/mvtec_anomaly_detection (or set MVTEC_ROOT)
bash train_struct_attn.sh
bash inference_struct_attn.sh
```

### MVTec 3D (raw layout)

```bash
# Put dataset under ./data/mvtec3d (or set MVTEC3D_RAW_ROOT)
bash train_struct_attn_mvtec3d.sh
NAME=bagel ANOMALY=crack bash inference_struct_attn_mvtec3d.sh
```

### Notes

- Base model defaults to `MODEL_NAME=runwayml/stable-diffusion-v1-5` (Hugging Face).
- Conda activation is optional; set `CONDA_ENV=...` if you use conda.
