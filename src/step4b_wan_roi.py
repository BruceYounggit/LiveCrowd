#!/usr/bin/env python3
"""Step4-b: **ROI-only** Wan SDEdit —— 只在人物裁剪框里精修，再羽化贴回。

动机（第 9 轮消融结论）：全图 SDEdit 会把背景往 Wan 自己的色调/纹理分布拉，
导致 PSNR/SSIM/LPIPS 反而下降、且时序抖动。把精修限制在人物区域，背景直接沿用
已经对齐好的 coarse，可以避免这两件事。

另外提供 `--share_noise`：所有帧共用同一份噪声，显著降低逐帧闪烁。

  python src/step4b_wan_roi.py --cam camA --strength 0.45 --steps 150 --frames 21 --share_noise
输出: refined_wan22/{cam}_roi_s{SS}[_sn]_n{N}[_00000.png ...]
"""
import argparse
import json
import os
import subprocess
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
FFMPEG = "/root/miniconda3/envs/lhmpp/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"


def collect(cam, n):
    """读 coarse 帧 + instance 掩码，求人物并集 bbox 与方形裁剪框。"""
    d = os.path.join(OUT, "coarse_renders", cam, "coarse")
    di = os.path.join(OUT, "coarse_renders", cam, "instance")
    fs = sorted(f for f in os.listdir(d) if f.endswith(".png") and not f.startswith("alpha"))[:n]
    imgs, masks = [], []
    for f in fs:
        imgs.append(cv2.imread(os.path.join(d, f)))
        inst = cv2.imread(os.path.join(di, f))
        masks.append((inst.sum(2) > 0))
    H, W = imgs[0].shape[:2]
    ys, xs = np.where(np.any(np.stack(masks), 0))
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = max(x1 - x0, y1 - y0) * 1.15
    side = int(np.ceil(side / 16) * 16)
    side = max(256, min(side, min(H, W) // 16 * 16))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    cx0 = int(np.clip(cx - side / 2, 0, W - side))
    cy0 = int(np.clip(cy - side / 2, 0, H - side))
    return fs, imgs, masks, (cx0, cy0, side)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="camA")
    ap.add_argument("--strength", type=float, default=0.45)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--guide", type=float, default=5.0)
    ap.add_argument("--shift", type=float, default=5.0)
    ap.add_argument("--frames", type=int, default=21)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--share_noise", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(os.path.join(WORK, "configs/harmony4d_01_hugging.yaml")))
    prompt, n_prompt = cfg["wan"]["prompt"], cfg["wan"]["negative_prompt"]

    fs, imgs, masks, (cx0, cy0, S) = collect(args.cam, args.frames)
    n = len(imgs)
    print(f"{args.cam}: {n} frames | ROI = ({cx0},{cy0}) {S}x{S}")

    crops = []
    for im in imgs:
        c = im[cy0:cy0 + S, cx0:cx0 + S]
        crops.append(cv2.resize(c, (S, S), interpolation=cv2.INTER_AREA)[..., ::-1].astype(np.float32) / 127.5 - 1)
    video = torch.from_numpy(np.stack(crops)).permute(3, 0, 1, 2).contiguous()

    print("loading WanTI2V ...")
    t0 = time.time()
    pipe = WanTI2V(ti2v_5B, CKPT, device_id=0, rank=0, t5_cpu=False, init_on_cpu=True, convert_model_dtype=True)
    print(f"loaded in {time.time()-t0:.1f}s")
    dev = pipe.device

    F = video.shape[1]
    z_stride = pipe.vae_stride
    target_shape = (48, (F - 1) // z_stride[0] + 1, S // z_stride[1], S // z_stride[2])
    seq_len = (target_shape[2] // pipe.patch_size[1]) * (target_shape[3] // pipe.patch_size[2]) * target_shape[1]
    print("latent", target_shape, "seq_len", seq_len)

    pipe.text_encoder.model.to(dev)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=pipe.param_dtype):
        context = pipe.text_encoder([prompt], dev)
        context_null = pipe.text_encoder([n_prompt], dev)
        pipe.text_encoder.model.cpu()
        torch.cuda.empty_cache()

        z0 = pipe.vae.encode([video.to(dev)])[0]
        g = torch.Generator(device=dev).manual_seed(args.seed)
        if args.share_noise:
            e1 = torch.randn((1,) + tuple(z0.shape[1:]), generator=g, device=dev, dtype=torch.float32)
            eps = e1.repeat(z0.shape[0], 1, 1, 1)
        else:
            eps = torch.randn(z0.shape, generator=g, device=dev, dtype=torch.float32)
        s = float(args.strength)
        z_t = (1 - s) * z0.float() + s * eps

        sch = FlowUniPCMultistepScheduler(num_train_timesteps=pipe.num_train_timesteps, shift=1,
                                          use_dynamic_shifting=False)
        sch.set_timesteps(args.steps, device=dev, shift=args.shift)
        ts = sch.timesteps
        keep = [i for i, t in enumerate(ts) if float(t) / pipe.num_train_timesteps <= s + 1e-6]
        ts = ts[keep] if keep else ts[-1:]
        print(f"denoise from t={float(ts[0]):.1f} over {len(ts)} steps (s={s}, share_noise={args.share_noise})")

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
            latents = [sch.step(n_pred.unsqueeze(0), t, latents[0].unsqueeze(0),
                                return_dict=False, generator=g)[0].squeeze(0)]
        pipe.model.cpu()
        torch.cuda.empty_cache()
        out = pipe.vae.decode(latents)[0]

    arr = ((out.float().cpu().numpy().transpose(1, 2, 3, 0) + 1) * 127.5).clip(0, 255).astype(np.uint8)
    print("decoded", arr.shape)

    d = os.path.join(OUT, "refined_wan22")
    os.makedirs(d, exist_ok=True)
    tag = f"{args.cam}_roi_s{int(s*100):02d}{'_sn' if args.share_noise else ''}_n{n}"
    for i in range(n):
        refined = cv2.cvtColor(cv2.resize(arr[i], (S, S), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
        full = imgs[i].copy()
        alpha = cv2.GaussianBlur((masks[i].astype(np.float32) * 255), (0, 0), 7) / 255.0
        alpha = np.clip(alpha[cy0:cy0 + S, cx0:cx0 + S], 0, 1)[..., None]
        roi = full[cy0:cy0 + S, cx0:cx0 + S].astype(np.float32)
        full[cy0:cy0 + S, cx0:cx0 + S] = (alpha * refined.astype(np.float32) + (1 - alpha) * roi).astype(np.uint8)
        cv2.imwrite(os.path.join(d, f"{tag}_{i:05d}.png"), full)

    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", "16", "-i",
                    os.path.join(d, f"{tag}_%05d.png"), "-c:v", "libx264", "-crf", "16",
                    "-pix_fmt", "yuv420p", os.path.join(d, f"{tag}.mp4")], check=False)
    print("wrote", os.path.join(d, f"{tag}.mp4"))


if __name__ == "__main__":
    main()
