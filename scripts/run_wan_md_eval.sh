#!/usr/bin/env bash
set -euo pipefail

WORK=/mnt/d/yunfei/LiveCrowd
OUT=$WORK/outputs/01_hugging_clip0
RUN=runs/run_wan_md_81_20261128
WAN_PY=/root/miniconda3/envs/sam2/bin/python
EVAL_PY=/root/miniconda3/envs/lhmpp/bin/python
mkdir -p "$WORK/logs" "$OUT/$RUN"

for view in camA camB; do
  echo "=== $view: coarse-latent MultiDiffusion strength sweep ==="
  CUDA_HOME=/usr/local/cuda-12.4 PATH=/usr/local/cuda-12.4/bin:$PATH \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$WAN_PY" "$WORK/src/step4e_wan_multidiffusion.py" \
      --view "$view" \
      --coarse-video "$OUT/coarse_renders_strict/coarse_rgb_${view}.mp4" \
      --control-video "$OUT/coarse_renders_strict/depth_${view}.mp4" \
      --strengths 0.45 0.55 0.65 --steps 20 --window 21 --stride 16 \
      --save-root "$OUT/$RUN" 2>&1 | tee "$WORK/logs/step4e_${view}_81.log"

  neutral=128
  if [ "$view" = "camB" ]; then neutral=255; fi
  for strength in 0.45 0.55 0.65; do
    tag=$(printf '%s_s%.2f' "$view" "$strength")
    "$EVAL_PY" "$WORK/src/step5_evaluate.py" \
      --cam "$view" --pred "$RUN/$tag/frames" \
      --render-root "$OUT/coarse_renders_strict" --strict-background \
      --neutral-color "$neutral" \
      2>&1 | tee "$WORK/logs/step5_${tag}.log"
  done
done

for view in camA camB; do
  neutral=128
  if [ "$view" = "camB" ]; then neutral=255; fi
  "$EVAL_PY" "$WORK/src/step5_evaluate.py" \
    --cam "$view" --pred coarse \
    --render-root "$OUT/coarse_renders_strict" --strict-background \
    --neutral-color "$neutral" \
    2>&1 | tee "$WORK/logs/step5_${view}_coarse_strict_sd.log"
done

echo "ALL DONE: $OUT/$RUN"
