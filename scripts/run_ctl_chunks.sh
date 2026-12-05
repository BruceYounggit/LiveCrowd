#!/bin/bash
# Path 4A 分块自回归驱动（参数化版）
#   ./run_ctl_chunks.sh <cam> <chunk> <stride> <gpu>
# 每块 chunk 帧、步长 stride；块 k 的 start_image = 块 k-1 最后一帧合成结果。
# Cam A 首块允许使用 I0；跨视角首块只能使用由 I0 资产渲染的 coarse 首帧，禁止读取 GT。
set -e
CAM=${1:-camA}
CHUNK=${2:-21}
STRIDE=${3:-20}
GPU=${4:-1}
OUT=/mnt/d/yunfei/LiveCrowd/outputs/01_hugging_clip0
FF=/root/miniconda3/envs/lhmpp/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
PY=/root/miniconda3/envs/sam2/bin/python
SCRIPT=/mnt/d/yunfei/LiveCrowd/src/step4c_wan_control.py
TOTAL=${TOTAL:-81}
TAG=${TAG:-${CAM}_ctlA}
TMP=/tmp/ctlchunk_${TAG}
FINAL=$OUT/refined_wan22/${TAG}
rm -rf $TMP $FINAL
mkdir -p $TMP $FINAL
n=0
prev=""
k=0
st=0
while [ $st -lt $TOTAL ]; do
  L=$CHUNK
  if [ $((st+L)) -gt $TOTAL ]; then L=$((TOTAL-st)); fi
  # 帧数必须是 4k+1（VAE 时序压缩）
  if [ $(((L-1)%4)) -ne 0 ]; then L=$((L-((L-1)%4))); fi
  mkdir -p $TMP/c$k
  for j in $(seq 0 $((L-1))); do
    src=$OUT/coarse_renders/$CAM/depth/$(printf '%05d' $((st+j))).png
    cp "$src" $TMP/c$k/$(printf '%05d' $j).png
  done
  $FF -y -loglevel error -framerate 16 -i $TMP/c$k/%05d.png -c:v libx264 -crf 18 -pix_fmt yuv420p $TMP/ctrl$k.mp4
  if [ -z "$prev" ]; then
    if [ "$CAM" = "camA" ]; then
      START=$OUT/gt/$CAM/00000.png
    else
      START=$OUT/coarse_renders/$CAM/coarse/00000.png
    fi
  else
    START=$prev
  fi
  if [ ! -f "$START" ]; then
    echo "missing start image: $START" >&2
    exit 2
  fi
  echo "=== chunk $k: frames [$st,$((st+L))) L=$L start=$(basename $(dirname $START))/$(basename $START) ==="
  LC_START_IMG=$START LC_CTRL=$TMP/ctrl$k.mp4 LC_LEN=$L LC_SEED=$((43+k)) LC_SAVE=$TMP/save$k \
    CUDA_VISIBLE_DEVICES=$GPU bash -c "cd /mnt/d/yunfei/LiveCrowd/third_party/videox_fun && $PY -u $SCRIPT" > $TMP/log$k.txt 2>&1
  mp4=$(ls $TMP/save$k/*.mp4 | head -1)
  mkdir -p $TMP/f$k
  $FF -y -loglevel error -i "$mp4" -start_number 0 $TMP/f$k/%05d.png
  keep=$L
  if [ $((st+CHUNK)) -lt $TOTAL ]; then keep=$((L-1)); fi   # 丢掉与下一块重叠的那一帧
  for j in $(seq 0 $((keep-1))); do
    cp $TMP/f$k/$(printf '%05d' $j).png $FINAL/$(printf '%05d' $n).png
    n=$((n+1))
  done
  prev=$TMP/f$k/$(printf '%05d' $((L-1))).png
  if [ $((st+L)) -ge $TOTAL ]; then break; fi   # 已覆盖到末尾，别再起 1 帧的尾巴块
  k=$((k+1))
  st=$((st+STRIDE))
  echo "chunk $((k-1)) done, total frames $n"
done
$FF -y -loglevel error -framerate 16 -i $FINAL/%05d.png -c:v libx264 -crf 16 -pix_fmt yuv420p $OUT/refined_wan22/${TAG}.mp4
echo "ALL DONE: $n frames -> $FINAL"
