#!/bin/bash
# Phase 3 video preview: frozen v2 LiveRefiner, 81f camA/camB + 48f orbit.
# No retraining, no 4DGS re-render, no asset modification.
set -euo pipefail
cd /mnt/d/yunfei/LiveCrowd

PY=/root/miniconda3/envs/lhmpp/bin/python
export PYTHONPATH=src
CKPT=outputs/liverefiner/v2_coarse_anchored/checkpoint_step1000.pt
OUT=outputs/liverefiner/phase3/video_preview_v2_81f
CACHE=outputs/liverefiner/latent_cache_test/test
COMMON="--checkpoint $CKPT --frames 81 --window-starts 0,4,8,12,15 --steps 50 --strength 0.80 --guidance-scale 6.0"

run_cam () {  # scene_root seg_out view_type ref gt_dir cache
  local root=$1 seg=$2 view=$3 ref=$4 gt=$5 cache=$6
  echo "=== [$(date +%T)] $seg $view ==="
  $PY src/liverefiner/infer_multidiffusion.py \
    $COMMON \
    --coarse-dir   "$root/coarse_renders_backdistilled_v2${SEG_SUFFIX}/cam${CAM}/coarse" \
    --depth-dir    "$root/coarse_renders_backdistilled_v2${SEG_SUFFIX}/cam${CAM}/depth" \
    --normal-dir   "$root/coarse_renders_backdistilled_v2${SEG_SUFFIX}/cam${CAM}/normal" \
    --instance-dir "$root/coarse_renders_backdistilled_v2${SEG_SUFFIX}/cam${CAM}/instance" \
    --alpha-dir    "$root/coarse_renders_backdistilled_v2${SEG_SUFFIX}/cam${CAM}/coarse" \
    --ref-path "$ref" --gt-dir "$gt" --view-type "$view" \
    --prompt-cache "$cache" --output-dir "$seg"
}

# ---------------- hugging ----------------
SCENE=outputs/01_hugging_clip0
SEG_OUT=$OUT/hugging
mkdir -p $SEG_OUT
SEG_SUFFIX=""; CAM=A
run_cam $SCENE $SEG_OUT/camA same_view  $SCENE/gt/camA/00000.png $SCENE/gt/camA $CACHE/test_hugging_camA.pt
CAM=B
run_cam $SCENE $SEG_OUT/camB cross_view $SCENE/gt/camA/00000.png $SCENE/gt/camB $CACHE/test_hugging_camB.pt

# ---------------- legoassemble (patched v2 assets) ----------------
SCENE=outputs/ego_legoassemble_clip0
SEG_OUT=$OUT/legoassemble
mkdir -p $SEG_OUT
SEG_SUFFIX="_patched"; CAM=A
run_cam $SCENE $SEG_OUT/camA same_view  $SCENE/gt/camA/00000.png $SCENE/gt/camA $CACHE/test_legoassemble_camA.pt
CAM=B
run_cam $SCENE $SEG_OUT/camB cross_view $SCENE/gt/camA/00000.png $SCENE/gt/camB $CACHE/test_legoassemble_camB.pt

echo "CAM_A_B_DONE $(date +%T)"
