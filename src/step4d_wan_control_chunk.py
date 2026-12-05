#!/usr/bin/env python3
"""Step4-d: Path 4A 的**分块自回归**推理（解决 81 帧漂移）。

问题：一次性跑 81 帧时，`start_image` 只锚定第 0 帧、depth 只保几何 → 约 20 帧后身份/场景漂移
（实测 21 帧 PSNR 23.88 → 81 帧 19.44）。

做法：每块 21 帧、步长 20 帧（1 帧重叠用于衔接），**块 k 的 start_image 用块 k−1 最后合成帧**
（第 0 块才用真正的 I0），控制信号始终是我们的 depth 序列。全程不引入 GT，符合"单帧 + 姿态序列"设定。

  python src/step4d_wan_control_chunk.py --cam camA --chunk 21 --stride 20 --steps 20
输出: refined_wan22/{cam}_ctlA/{i:05d}.png + {cam}_ctlA.mp4
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from PIL import Image

VOX = "/mnt/d/yunfei/LiveCrowd/third_party/videox_fun"
sys.path.insert(0, VOX)
os.environ["IMAGEIO_FFMPEG_EXE"] = "/root/miniconda3/envs/lhmpp/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from omegaconf import OmegaConf  # noqa: E402
from diffusers import FlowMatchEulerDiscreteScheduler  # noqa: E402
from videox_fun.models import (AutoencoderKLWan3_8, AutoTokenizer,  # noqa: E402
                               Wan2_2Transformer3DModel, WanT5EncoderModel)
from videox_fun.pipeline import Wan2_2FunControlPipeline  # noqa: E402
from videox_fun.utils import (apply_gpu_memory_mode, filter_kwargs,  # noqa: E402
                              get_image_to_video_latent, get_video_to_video_latent,
                              save_videos_grid)

WORK = "/mnt/d/yunfei/LiveCrowd"
OUT = os.path.join(WORK, "outputs/01_hugging_clip0")
FFMPEG = os.environ["IMAGEIO_FFMPEG_EXE"]
CFG = os.path.join(WORK, "configs/wan22_fun5b_control.yaml")
MODEL = "/mnt/d/yunfei/models/Wan2.2-Fun-5B-Control"
DTYPE = torch.bfloat16


def build_pipeline(device, cfg):
    transformer = Wan2_2Transformer3DModel.from_pretrained(
        os.path.join(MODEL, cfg["transformer_additional_kwargs"].get("transformer_low_noise_model_subpath", "./")),
        transformer_additional_kwargs=OmegaConf.to_container(cfg["transformer_additional_kwargs"]),
        low_cpu_mem_usage=True, torch_dtype=DTYPE)
    vae = AutoencoderKLWan3_8.from_pretrained(
        os.path.join(MODEL, cfg["vae_kwargs"]["vae_subpath"]),
        additional_kwargs=OmegaConf.to_container(cfg["vae_kwargs"])).to(DTYPE)
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(MODEL, cfg["text_encoder_kwargs"]["tokenizer_subpath"]))
    text_encoder = WanT5EncoderModel.from_pretrained(
        os.path.join(MODEL, cfg["text_encoder_kwargs"]["text_encoder_subpath"]),
        additional_kwargs=OmegaConf.to_container(cfg["text_encoder_kwargs"]),
        low_cpu_mem_usage=True, torch_dtype=DTYPE).eval()
    sch = FlowMatchEulerDiscreteScheduler(
        **filter_kwargs(FlowMatchEulerDiscreteScheduler, OmegaConf.to_container(cfg["scheduler_kwargs"])))
    pipe = Wan2_2FunControlPipeline(transformer=transformer, transformer_2=None, vae=vae,
                                    tokenizer=tokenizer, text_encoder=text_encoder, scheduler=sch)
    # 与 predict_v2v_control_5b.py 完全一致的放置方式（它内部会把 VAE 留 fp32）
    apply_gpu_memory_mode(pipe, "model_cpu_offload", device, DTYPE)
    return pipe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="camA")
    ap.add_argument("--chunk", type=int, default=21)
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guide", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 帧（调试）")
    args = ap.parse_args()

    cfg = OmegaConf.load(CFG)
    n_total = 81 if not args.limit else args.limit
    device = torch.device("cuda:0")

    # 控制信号：我们自己渲染的 depth 帧序列 → 临时 mp4（pipeline 需要一个视频文件）
    ddir = os.path.join(OUT, "coarse_renders", args.cam, "depth")
    tmp = tempfile.mkdtemp(prefix=f"ctl_{args.cam}_")
    for i in range(n_total):
        src = os.path.join(ddir, f"{i:05d}.png")
        os.makedirs(os.path.join(tmp, "d"), exist_ok=True)
        Image.open(src).save(os.path.join(tmp, "d", f"{i:05d}.png"))
    ctrl_mp4 = os.path.join(tmp, "control.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", "16", "-i",
                    os.path.join(tmp, "d", "%05d.png"), "-c:v", "libx264", "-crf", "18",
                    "-pix_fmt", "yuv420p", ctrl_mp4], check=False)

    print("building pipeline ...")
    t0 = time.time()
    pipe = build_pipeline(device, cfg)
    print(f"pipeline ready in {time.time()-t0:.1f}s")

    prompt = cfg.get("prompt") or "Two people hugging naturally in a bright indoor office room, natural fabric folds, consistent lighting, photorealistic, stable camera, sharp details"
    n_prompt = "blurry, distorted hands, identity swap, clothing color bleeding, plastic texture, flickering, morphing limbs, extra arms, low quality"
    boundary = cfg["transformer_additional_kwargs"].get("boundary", 0.875)
    shift = 5.0

    # 第 0 块的锚点 = 真 I0（GT 第 0 帧）；后续块用上一块的最后一帧合成结果
    start_img = Image.open(os.path.join(OUT, "gt", args.cam, "00000.png")).convert("RGB")
    final_dir = os.path.join(OUT, "refined_wan22", f"{args.cam}_ctlA")
    os.makedirs(final_dir, exist_ok=True)
    written = 0
    chunk_idx = 0
    pos = 0
    while pos < n_total:
        end = min(pos + args.chunk, n_total)
        L = end - pos
        # 该块的 depth 子视频
        sub = os.path.join(tmp, f"c{chunk_idx}")
        os.makedirs(sub, exist_ok=True)
        for j in range(L):
            Image.open(os.path.join(ddir, f"{pos+j:05d}.png")).save(os.path.join(sub, f"{j:05d}.png"))
        sub_mp4 = os.path.join(tmp, f"ctrl_{chunk_idx}.mp4")
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", "16", "-i",
                        os.path.join(sub, "%05d.png"), "-c:v", "libx264", "-crf", "18",
                        "-pix_fmt", "yuv420p", sub_mp4], check=False)

        input_video, input_video_mask, _, _ = get_video_to_video_latent(
            sub_mp4, video_length=L, sample_size=[480, 832], fps=16, ref_image=None)
        # I2V 的锚点条件（start_image）→ 必须传 video/mask_video，否则 transformer 通道数对不上
        inpaint_video, inpaint_video_mask, _ = get_image_to_video_latent(
            [start_img], None, video_length=L, sample_size=[480, 832])
        g = torch.Generator(device=device).manual_seed(args.seed + chunk_idx)
        with torch.no_grad():
            sample = pipe(prompt, num_frames=L, negative_prompt=n_prompt,
                          height=480, width=832, generator=g, guidance_scale=args.guide,
                          num_inference_steps=args.steps,
                          video=inpaint_video, mask_video=inpaint_video_mask,
                          control_video=input_video,
                          control_camera_video=None, ref_image=None,
                          boundary=boundary, shift=shift).videos
        arr = ((sample[0].cpu().numpy().transpose(1, 2, 3, 0) + 1) * 127.5).clip(0, 255).astype(np.uint8)
        print(f"  chunk {chunk_idx}: frames [{pos},{end}) -> {arr.shape}")

        keep = L if end >= n_total else L - 1   # 最后一块保留全部，其余丢掉与下一块重叠的那一帧
        for j in range(keep):
            Image.fromarray(arr[j]).save(os.path.join(final_dir, f"{written:05d}.png"))
            written += 1
        start_img = Image.fromarray(arr[-1])    # 自回归锚点
        if end >= n_total:                      # 已经覆盖到序列末尾，别再起一个 1 帧的尾巴块
            break
        pos += args.stride
        chunk_idx += 1

    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", "16", "-i",
                    os.path.join(final_dir, "%05d.png"), "-c:v", "libx264", "-crf", "16",
                    "-pix_fmt", "yuv420p", os.path.join(OUT, "refined_wan22", f"{args.cam}_ctlA.mp4")], check=False)
    print(f"done: {written} frames -> {final_dir}")


if __name__ == "__main__":
    main()
