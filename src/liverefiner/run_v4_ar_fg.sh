#!/bin/bash
# V4 ROI AR-FG: 81-frame clean-frame continuation on the frozen V4 contract.
# Usage: run_v4_ar_fg.sh <hugging|legoassemble> <gpu>
set -euo pipefail
cd /mnt/d/yunfei/LiveCrowd

PY=/root/miniconda3/envs/lhmpp/bin/python
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=${2:?gpu index required}
CKPT=outputs/liverefiner/v4_fg_roi_refiner/checkpoint_step1000.pt
OUT=outputs/liverefiner/v4_heldout_eval/ar
COND=$OUT/conditions
CACHE=outputs/liverefiner/latent_cache_test/test
ARGS="--checkpoint $CKPT --zero-conv-inputs coarse_normal_inst --steps 50 --guidance-scale 6.0 --seed 20261203"

run_seg () {  # scene cam view frames starts strength prompt seg
  local scene=$1 cam=$2 view=$3 frames=$4 starts=$5 strength=$6 prompt=$7 seg=$8
  echo "=== [$(date +%T)] $scene/$cam ($view, ${frames}f, s=$strength) ==="
  mkdir -p "$seg"
  local gt_args=()
  if [ "$cam" != "camC" ]; then
    gt_args=(--gt-dir "$COND/$scene/$cam/gt_rgb" --mask-dir "$COND/$scene/$cam/masks")
  fi
  $PY -u src/liverefiner/infer_autoregressive.py $ARGS \
    --coarse-dir "$COND/$scene/$cam/coarse_rgb" \
    --depth-dir "$COND/$scene/$cam/depth" \
    --normal-dir "$COND/$scene/$cam/normal" \
    --instance-dir "$COND/$scene/$cam/instance" \
    "${gt_args[@]}" \
    --ref-path "$COND/$scene/ref_i0_fg.png" --ref-guard "$COND/$scene/ref_i0_fg.png" \
    --view-type "$view" --frames "$frames" --window-starts "$starts" \
    --strength "$strength" --prompt-cache "$CACHE/$prompt" --output-dir "$seg"
}

scene=${1:?scene required}
run_seg "$scene" camA same_view 81 0,20,40,60 1.0 "test_${scene}_camA.pt" "$OUT/$scene/camA"
run_seg "$scene" camB cross_view 81 0,20,40,60 0.7 "test_${scene}_camB.pt" "$OUT/$scene/camB"
run_seg "$scene" camC cross_view 48 0,20,27 0.7 "test_${scene}_camB.pt" "$OUT/$scene/camC"

echo "V4_AR_FG_${scene}_DONE $(date +%T)"
