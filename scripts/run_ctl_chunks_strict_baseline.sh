#!/usr/bin/env bash
set -euo pipefail

CAM=${1:?usage: run_ctl_chunks_strict_baseline.sh <camA|camB> <gpu>}
GPU=${2:?usage: run_ctl_chunks_strict_baseline.sh <camA|camB> <gpu>}
WORK=/mnt/d/yunfei/LiveCrowd
OUT=$WORK/outputs/01_hugging_clip0
COARSE=$OUT/coarse_renders_strict
FF=/root/miniconda3/envs/lhmpp/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
PY=/root/miniconda3/envs/sam2/bin/python
EVAL_PY=/root/miniconda3/envs/lhmpp/bin/python
SCRIPT=$WORK/src/step4c_wan_control.py
TOTAL=81
CHUNK=21
STRIDE=20
TAG=${CAM}_ctlA_strict_baseline_20261128
TMP=/tmp/ctlchunk_${TAG}
FINAL=$OUT/refined_wan22/${TAG}
if [ -e "$FINAL" ]; then
  echo "refusing to overwrite existing $FINAL" >&2
  exit 2
fi
mkdir -p "$TMP" "$FINAL"

n=0
prev=""
k=0
st=0
while [ "$st" -lt "$TOTAL" ]; do
  L=$CHUNK
  if [ $((st+L)) -gt $TOTAL ]; then L=$((TOTAL-st)); fi
  if [ $(((L-1)%4)) -ne 0 ]; then L=$((L-((L-1)%4))); fi
  mkdir -p "$TMP/c$k"
  for j in $(seq 0 $((L-1))); do
    src=$COARSE/$CAM/depth/$(printf '%05d' $((st+j))).png
    cp "$src" "$TMP/c$k/$(printf '%05d' "$j").png"
  done
  "$FF" -y -loglevel error -framerate 16 -i "$TMP/c$k/%05d.png" \
    -c:v libx264 -crf 18 -pix_fmt yuv420p "$TMP/ctrl$k.mp4"
  if [ -z "$prev" ]; then
    if [ "$CAM" = "camA" ]; then
      START=$OUT/gt/camA/00000.png
    else
      START=$COARSE/camB/coarse/00000.png
    fi
  else
    START=$prev
  fi
  echo "=== chunk $k: frames [$st,$((st+L))) L=$L start=$START ==="
  LC_START_IMG=$START LC_CTRL=$TMP/ctrl$k.mp4 LC_LEN=$L LC_SEED=$((43+k)) LC_SAVE=$TMP/save$k \
    CUDA_VISIBLE_DEVICES=$GPU bash -c "cd $WORK/third_party/videox_fun && $PY -u $SCRIPT" \
    > "$TMP/log$k.txt" 2>&1
  mp4=$(find "$TMP/save$k" -maxdepth 1 -name '*.mp4' | head -1)
  mkdir -p "$TMP/f$k"
  "$FF" -y -loglevel error -i "$mp4" -start_number 0 "$TMP/f$k/%05d.png"
  keep=$L
  if [ $((st+CHUNK)) -lt $TOTAL ]; then keep=$((L-1)); fi
  for j in $(seq 0 $((keep-1))); do
    cp "$TMP/f$k/$(printf '%05d' "$j").png" "$FINAL/$(printf '%05d' "$n").png"
    n=$((n+1))
  done
  prev=$TMP/f$k/$(printf '%05d' $((L-1))).png
  if [ $((st+L)) -ge $TOTAL ]; then break; fi
  k=$((k+1))
  st=$((st+STRIDE))
  echo "chunk $((k-1)) done, total frames $n"
done
"$FF" -y -loglevel error -framerate 16 -i "$FINAL/%05d.png" \
  -c:v libx264 -crf 16 -pix_fmt yuv420p "$OUT/refined_wan22/${TAG}.mp4"

neutral=128
if [ "$CAM" = "camB" ]; then neutral=255; fi
CUDA_VISIBLE_DEVICES=$GPU "$EVAL_PY" "$WORK/src/step5_evaluate.py" \
  --cam "$CAM" --pred "refined_wan22/$TAG" \
  --render-root "$COARSE" --strict-background --neutral-color "$neutral"
echo "ALL DONE: $n frames -> $FINAL"
