#!/usr/bin/env bash
set -euo pipefail

WORK=/mnt/d/yunfei/LiveCrowd
OUT=$WORK/outputs/01_hugging_clip0
LHM_PY=/root/miniconda3/envs/lhmpp/bin/python
REF_PY=/mnt/d/yunfei/envs/depthsplat_ff/bin/python
export CUDA_HOME=/usr/local/cuda-12.4
export PATH=$CUDA_HOME/bin:$PATH
export TORCH_CUDA_ARCH_LIST=8.9
export OPENBLAS_CORETYPE=Haswell
export CUDA_VISIBLE_DEVICES=0

$LHM_PY -u "$WORK/src/render_hugging_multiview_inputs.py" --person all
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $REF_PY -u "$WORK/src/run_hugging_multiview_refiner.py" \
  --checkpoint "$WORK/outputs/thuman21_refiner/checkpoints/best.pt" --batch-size 2
$LHM_PY -u "$WORK/src/step2f_adapt_occlusion.py" --person all --use-multiview-refiner --steps 300 --force
$LHM_PY -u "$WORK/src/step2g_build_occlusion_assets.py" \
  --adapted-dir "$OUT/occlusion_ab/adapted_multiview" --output-dir "$OUT/occlusion_ab/final_multiview"
$LHM_PY -u "$WORK/src/step3_render.py" --asset-set final_multiview --bg-mode strict \
  --render-root "$OUT/coarse_renders_backdistilled"
$LHM_PY -u "$WORK/src/step3_visualize.py" --asset-set final_multiview --background-mode strict \
  --output-dir "$OUT/visualization/final_multiview" --coarse-root "$OUT/coarse_renders_backdistilled" \
  --orbit-frames 48
$LHM_PY -u "$WORK/src/step5_evaluate.py" --cam camA --pred coarse \
  --render-root "$OUT/coarse_renders_backdistilled" --strict-background
$LHM_PY -u "$WORK/src/step5_evaluate.py" --cam camB --pred coarse \
  --render-root "$OUT/coarse_renders_backdistilled" --strict-background --neutral-color 255
$LHM_PY -u "$WORK/src/make_backdistill_panel.py"
