#!/usr/bin/env python3
"""Step4: Wan 2.2 TI2V-5B 的 **SDEdit 局部加噪 V2V 精修**（Path 4B）。

不重新文生视频，而是把 Step3 的 coarse_rgb 编码进 latent，按 flow matching
  z_t = (1-s)·z0 + s·ε
从 t=s 开始去噪，只用低噪段重绘衣物褶皱/光影，几何与身份由 coarse 锁死。

复用（不重复下载）：
  权重 /mnt/d/yunfei/models/Wan2.2-TI2V-5B（transformer 3 分片 + Wan2.2_VAE.pth）
  T5   /mnt/d/yunfei/dygsa/Gen3R/checkpoints/text_encoder → models/wan22_ckpt/models_t5_umt5-xxl-enc-bf16.pth
  code /mnt/d/yunfei/LiveCrowd/third_party/wan22

用法：
  python src/step4_wan_sdedit.py --cam camA --strength 0.45 --steps 12 --frames 21   # 冒烟测试
  python src/step4_wan_sdedit.py --cam camA --strength 0.45 --steps 30               # 81 帧
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
import yaml

WAN_CODE = "/mnt/d/yunfei/LiveCrowd/third_party/wan22"
sys.path.insert(0, WAN_CODE)

from wan.configs import ti2v_5B  # noqa: E402
from wan.textimage2video import WanTI2V  # noqa: E402
from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler  # noqa: E402
from wan.utils.utils import masks_like  # noqa: E402

WORK = "/mnt/d/yunfei/LiveCrowd"
OUT = os.path.join(WORK, "outputs/01_hugging_clip0")
CKPT = os.path.join(WORK, "models/wan22_ckpt")


def load_frames(cam, n=None, size=(832, 480)):
    d = os.path.join(OUT, "coarse_renders", cam, "coarse")
    fs = sorted(f for f in os.listdir(d) if f.endswith(".png") and not f.startswith("alpha"))
    if n:
        fs = fs[:n]
    arr = []
    for f in fs:
        img = cv2.imread(os.path.join(d, f))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        arr.append(img[..., ::-1].astype(np.float32) / 127.5 - 1.0)  # BGR->RGB, [-1,1]
    v = torch.from_numpy(np.stack(arr)).permute(3, 0, 1, 2).contiguous()  # [3,F,H,W]
    return v, len(fs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="camA")
    ap.add_argument("--strength", type=float, default=0.45)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--guide", type=float, default=5.0)
    ap.add_argument("--shift", type=float, default=5.0)
    ap.add_argument("--frames", type=int, default=0, help="0 = 全部 81 帧")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--offload", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(os.path.join(WORK, "configs/harmony4d_01_hugging.yaml")))
    prompt = cfg["wan"]["prompt"]
    n_prompt = cfg["wan"]["negative_prompt"]

    W, H = 832, 480
    video, n = load_frames(args.cam, args.frames or None, (W, H))
    print(f"{args.cam}: {n} frames {tuple(video.shape)} | strength={args.strength} steps={args.steps}")

    print("loading WanTI2V ...")
    t0 = time.time()
    pipe = WanTI2V(ti2v_5B, CKPT, device_id=0, rank=0, t5_cpu=False,
                   init_on_cpu=True, convert_model_dtype=True)
    print(f"loaded in {time.time()-t0:.1f}s")

    dev = pipe.device
    F = video.shape[1]
    z_stride = pipe.vae_stride
    z_dim = 48
    target_shape = (z_dim, (F - 1) // z_stride[0] + 1, H // z_stride[1], W // z_stride[2])
    seq_len = ((target_shape[2] // pipe.patch_size[1]) * (target_shape[3] // pipe.patch_size[2]) * target_shape[1])
    print("target latent", target_shape, "seq_len", seq_len)

    pipe.text_encoder.model.to(dev)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=pipe.param_dtype):
        context = pipe.text_encoder([prompt], dev)
        context_null = pipe.text_encoder([n_prompt], dev)
        pipe.text_encoder.model.cpu()
        torch.cuda.empty_cache()

        video_dev = video.to(dev)
        z0 = pipe.vae.encode([video_dev])[0]
        print("encoded latent", tuple(z0.shape))

        g = torch.Generator(device=dev).manual_seed(args.seed)
        eps = torch.randn(z0.shape, generator=g, device=dev, dtype=torch.float32)
        s = float(args.strength)
        z_t = (1.0 - s) * z0.float() + s * eps

        sch = FlowUniPCMultistepScheduler(num_train_timesteps=pipe.num_train_timesteps, shift=1,
                                          use_dynamic_shifting=False)
        sch.set_timesteps(args.steps, device=dev, shift=args.shift)
        ts = sch.timesteps
        # scheduler 的 timesteps 在 [0, num_train_timesteps] 量纲（flow matching: t/1000 = 噪声占比）
        keep = [i for i, t in enumerate(ts) if float(t) / pipe.num_train_timesteps <= s + 1e-6]
        ts = ts[keep] if keep else ts[-1:]
        print(f"denoise from t={float(ts[0]):.3f} over {len(ts)} steps (s={s})")

        latents = [z_t]
        mask1, mask2 = masks_like([z_t], zero=False)
        arg_c = {"context": context, "seq_len": seq_len}
        arg_null = {"context": context_null, "seq_len": seq_len}

        pipe.model.to(dev)
        for t in ts:
            timestep = torch.stack([t]).to(dev)
            temp_ts = (mask2[0][0][:, ::2, ::2] * timestep).flatten()
            temp_ts = torch.cat([temp_ts, temp_ts.new_ones(seq_len - temp_ts.size(0)) * timestep])
            timestep = temp_ts.unsqueeze(0)

            n_c = pipe.model(latents, t=timestep, **arg_c)[0]
            n_u = pipe.model(latents, t=timestep, **arg_null)[0]
            n_pred = n_u + args.guide * (n_c - n_u)

            x0 = sch.step(n_pred.unsqueeze(0), t, latents[0].unsqueeze(0),
                          return_dict=False, generator=g)[0]
            latents = [x0.squeeze(0)]

        pipe.model.cpu()
        torch.cuda.empty_cache()
        out_video = pipe.vae.decode(latents)[0]  # [3,F,H,W] in [-1,1]
        print("decoded", tuple(out_video.shape))

    arr = ((out_video.float().cpu().numpy().transpose(1, 2, 3, 0) + 1) * 127.5).clip(0, 255).astype(np.uint8)
    d = os.path.join(OUT, "refined_wan22")
    os.makedirs(d, exist_ok=True)
    tag = f"{args.cam}_s{int(s*100):02d}_st{args.steps}_n{n}"
    for i in range(arr.shape[0]):
        cv2.imwrite(os.path.join(d, f"{tag}_{i:05d}.png"), cv2.cvtColor(arr[i], cv2.COLOR_RGB2BGR))
    ff = "/root/miniconda3/envs/lhmpp/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
    import subprocess
    subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", "16", "-i",
                    os.path.join(d, f"{tag}_%05d.png"), "-c:v", "libx264", "-crf", "16",
                    "-pix_fmt", "yuv420p", os.path.join(OUT, "refined_wan22", f"{tag}.mp4")], check=False)
    print("wrote", os.path.join(OUT, "refined_wan22", f"{tag}.mp4"))


if __name__ == "__main__":
    main()
