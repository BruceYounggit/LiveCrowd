#!/bin/bash
# Round 48: zero-training AR-FG inference (frozen v2 checkpoint, FG-gray inputs).
# CamA/CamB 81f + CamC 48f orbit for hugging and legoassemble.
set -euo pipefail
cd /mnt/d/yunfei/LiveCrowd

PY=/root/miniconda3/envs/lhmpp/bin/python
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-5}
CKPT=outputs/liverefiner/v2_coarse_anchored/checkpoint_step1000.pt
OUT=outputs/liverefiner/phase3/video_ar_fg_v2_81f
COND=$OUT/_conditions
OLD=outputs/liverefiner/phase3/video_preview_v2_81f
CACHE=outputs/liverefiner/latent_cache_test/test
ARGS="--checkpoint $CKPT --steps 50 --strength 0.80 --guidance-scale 6.0"

run_seg () {  # coarse depth normal instance mask gt ref view frames starts prompt out
  local coarse=$1 depth=$2 normal=$3 inst=$4 mask=$5 gt=$6 ref=$7 view=$8 frames=$9 starts=${10} prompt=${11} seg=${12}
  echo "=== [$(date +%T)] $seg ($view, ${frames}f, windows $starts) ==="
  mkdir -p "$seg"
  local gt_args=()
  local mask_args=()
  if [ "$gt" != "-" ]; then gt_args=(--gt-dir "$gt" --mask-dir "$mask"); fi
  $PY src/liverefiner/infer_autoregressive.py $ARGS \
    --coarse-dir "$coarse" --depth-dir "$depth" --normal-dir "$normal" \
    --instance-dir "$inst" "${gt_args[@]}" "${mask_args[@]}" \
    --ref-path "$ref" --ref-guard "$ref" --view-type "$view" \
    --frames "$frames" --window-starts "$starts" \
    --prompt-cache "$prompt" --output-dir "$seg"
}

# ---------------- hugging ----------------
ROOT=outputs/01_hugging_clip0
R=$ROOT/coarse_renders_backdistilled_v2
C=$COND/hugging
REF=$C/ref_i0_fg.png
run_seg "$C/coarse_fggray/camA" $R/camA/depth $R/camA/normal $R/camA/instance $C/masks/camA \
        $ROOT/gt/camA "$REF" same_view 81 0,20,40,60 $CACHE/test_hugging_camA.pt $OUT/hugging/camA
run_seg "$C/coarse_fggray/camB" $R/camB/depth $R/camB/normal $R/camB/instance $C/masks/camB \
        $ROOT/gt/camB "$REF" cross_view 81 0,20,40,60 $CACHE/test_hugging_camB.pt $OUT/hugging/camB
mkdir -p $OUT/hugging/camC
cp -r $OLD/hugging/camC/conditions $OUT/hugging/camC/conditions
run_seg "$OUT/hugging/camC/conditions/coarse" "$OUT/hugging/camC/conditions/depth" \
        "$OUT/hugging/camC/conditions/normal" "$OUT/hugging/camC/conditions/instance" - - \
        "$REF" cross_view 48 0,20,27 $CACHE/test_hugging_camB.pt $OUT/hugging/camC

# ---------------- legoassemble (patched v2 assets) ----------------
ROOT=outputs/ego_legoassemble_clip0
R=$ROOT/coarse_renders_backdistilled_v2_patched
C=$COND/legoassemble
REF=$C/ref_i0_fg.png
run_seg "$C/coarse_fggray/camA" $R/camA/depth $R/camA/normal $R/camA/instance $C/masks/camA \
        $ROOT/gt/camA "$REF" same_view 81 0,20,40,60 $CACHE/test_legoassemble_camA.pt $OUT/legoassemble/camA
run_seg "$C/coarse_fggray/camB" $R/camB/depth $R/camB/normal $R/camB/instance $C/masks/camB \
        $ROOT/gt/camB "$REF" cross_view 81 0,20,40,60 $CACHE/test_legoassemble_camB.pt $OUT/legoassemble/camB
mkdir -p $OUT/legoassemble/camC
cp -r $OLD/legoassemble/camC/conditions $OUT/legoassemble/camC/conditions
run_seg "$OUT/legoassemble/camC/conditions/coarse" "$OUT/legoassemble/camC/conditions/depth" \
        "$OUT/legoassemble/camC/conditions/normal" "$OUT/legoassemble/camC/conditions/instance" - - \
        "$REF" cross_view 48 0,20,27 $CACHE/test_legoassemble_camB.pt $OUT/legoassemble/camC

echo "AR_FG_ALL_DONE $(date +%T)"
