#!/bin/bash
# Phase 3 CamC: 48-frame 360-degree orbit from the frozen 4DGS assets.
# Rasterization only (read-only assets); refinement via the same frozen v2 refiner.
set -euo pipefail
cd /mnt/d/yunfei/LiveCrowd

PY=/root/miniconda3/envs/lhmpp/bin/python
export PYTHONPATH=src
export CUDA_HOME=/usr/local/cuda-12.1
export PATH=/usr/local/cuda-12.1/bin:$PATH
CKPT=outputs/liverefiner/v2_coarse_anchored/checkpoint_step1000.pt
OUT=outputs/liverefiner/phase3/video_preview_v2_81f
CACHE=outputs/liverefiner/latent_cache_test/test

orbit_and_refine () {  # scene_root scene_name asset_set
  local root=$1 scene=$2 asset=$3
  local seg=$OUT/$scene/camC
  echo "=== [$(date +%T)] $scene orbit raster ==="
  $PY src/liverefiner/render_orbit_conditions.py \
    --scene-root "$root" --asset-set "$asset" \
    --out-dir "$seg/conditions" --frames 48 --orbit-frame 0 \
    --width 832 --height 480 --radius 2.8 --camera-height 1.25 --target-z-offset 0.85
  echo "=== [$(date +%T)] $scene orbit refine ==="
  $PY src/liverefiner/infer_multidiffusion.py \
    --checkpoint $CKPT \
    --coarse-dir   "$seg/conditions/coarse" \
    --depth-dir    "$seg/conditions/depth" \
    --normal-dir   "$seg/conditions/normal" \
    --instance-dir "$seg/conditions/instance" \
    --alpha-dir    "$seg/conditions/coarse" \
    --ref-path "$root/gt/camA/00000.png" \
    --view-type cross_view --frames 48 --pad-to 49 --window-starts 0,4,7 \
    --steps 50 --strength 0.80 --guidance-scale 6.0 \
    --prompt-cache "$CACHE/test_${scene}_camB.pt" \
    --output-dir "$seg"
}

orbit_and_refine outputs/01_hugging_clip0 hugging final_multiview_v2
orbit_and_refine outputs/ego_legoassemble_clip0 legoassemble final_multiview_v2_patched

echo "CAM_C_DONE $(date +%T)"
