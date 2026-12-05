#!/usr/bin/env python3
"""81-frame latent MultiDiffusion inference on the frozen v2 LiveRefiner.

Windows advance 16 frames (4 latent frames) and overlapping latent frames are
linearly cross-faded after every denoise step. The same weight map fuses the
final latents. Camera A anchors only the global frame 0 (mask=0, y_rgb=z_I0);
every other frame and window uses mask=1, y_rgb=z_coarse. Cross-view cameras
never read their own GT frames.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from liverefiner.model import LiveRefinerWan, load_transformer_class

CHECKPOINT = Path("/mnt/d/yunfei/models/Wan2.2-Fun-5B-Control")
CONFIG = WORK / "configs/wan22_fun5b_control.yaml"
WINDOW_LATENTS = 6


def numeric_pngs(directory):
    return sorted(path for path in Path(directory).glob("*.png") if path.stem.isdigit())


def load_video(directory, count, width, height, mode="RGB", pad_to=None, dtype=torch.float32):
    paths = numeric_pngs(directory)
    if len(paths) < count:
        raise FileNotFoundError(f"{directory} has {len(paths)} frames, expected {count}")
    paths = paths[:count]
    if pad_to and pad_to > count:
        paths = paths + [paths[-1]] * (pad_to - count)
    frames = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(path)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        if image.shape[:2] != (height, width):
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        if mode == "L":
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        frames.append(image)
    array = np.stack(frames).astype(np.float32) / 255.0
    if array.ndim == 3:
        return torch.from_numpy(array)[:, None].permute(1, 0, 2, 3).to(dtype)
    return torch.from_numpy(array).permute(3, 0, 1, 2).to(dtype).contiguous()


def load_prompt(prompt_cache):
    cache = torch.load(prompt_cache, map_location="cpu", weights_only=True)
    def batch(key):
        value = cache[key]
        return (value[None] if value.ndim == 2 else value).to(torch.bfloat16)
    return batch("prompt_embeds"), batch("negative_prompt_embeds"), \
        cache["prompt_lengths"].reshape(1), cache["negative_prompt_lengths"].reshape(1), \
        cache["metadata"]["prompt"], cache["metadata"]["negative_prompt"]


@torch.no_grad()
def encode(vae, video):
    return vae.encode(video.unsqueeze(0) * 2.0 - 1.0)[0].mode()


def latent_weights(count=WINDOW_LATENTS, ramp=2.0, device=None):
    index = np.arange(count, dtype=np.float32)
    weight = np.minimum(index + 1.0, count - index) / ramp
    weight = np.clip(weight, 0.0, 1.0)
    return torch.from_numpy(weight)[None, None, :, None, None].to(device)


def build_windows(z, starts, view_type, z_ref_i0):
    if z_ref_i0.ndim != 5 or z_ref_i0.shape[2] != 1:
        raise AssertionError(f'z_ref_i0 must be [B,48,1,H,W], got {tuple(z_ref_i0.shape)}')
    windows = []
    for start in starts:
        end = start + WINDOW_LATENTS
        if end > z["coarse"].shape[2]:
            raise ValueError(f"window [{start}:{end}] exceeds latent length {z['coarse'].shape[2]}")
        z_coarse = z["coarse"][:, :, start:end]
        z_depth = z["depth"][:, :, start:end]
        z_normal = z["normal"][:, :, start:end]
        z_inst = z["inst"][:, :, start:end]
        mask = torch.ones((1, 4, WINDOW_LATENTS, z_coarse.shape[3], z_coarse.shape[4]),
                          device=z_coarse.device, dtype=z_coarse.dtype)
        video = z_coarse.clone()
        anchored = view_type == "same_view" and start == 0
        if anchored:
            mask[:, :, 0] = 0.0
            video[:, :, 0] = z_ref_i0[:, :, 0]
        z_masked = video * (1.0 - mask[:, :1])
        y_inpaint = torch.cat((z_depth, mask, z_masked), dim=1)
        residual = z["zero_conv"](*z["zero_conv_args"](z_coarse, z_normal, z_inst))
        y = torch.cat((z_depth + residual, mask, video), dim=1)
        windows.append({"start": start, "y": y, "y_inpaint": y_inpaint,
                        "anchored": anchored, "weight": latent_weights(device=z_coarse.device),
                        "y_coarse": z_coarse, "z_ref": z_ref_i0})
    return windows


def anchor_timestep(model_timestep, frame_count, height, width):
    mask_conditions = torch.ones((1, 1, frame_count, height, width),
                                 device=model_timestep.device, dtype=model_timestep.dtype)
    mask_conditions[:, :, 0] = 0.0
    first = mask_conditions[:, 0, :, ::2, ::2] * model_timestep.reshape(())
    return first.flatten(1)


def audit_windows(windows, z_gt, view_type, y_rgb_mode):
    report = []
    for window in windows:
        mask = window["y_inpaint"][:, 48:52]
        video = window["y"][:, 52:100]
        entry = {
            "start": window["start"], "anchored": bool(window["anchored"]),
            "mask_min": float(mask.min()), "mask_max": float(mask.max()),
        }
        if window["anchored"]:
            if mask[:, :, 0].max() > 1e-3 or mask[:, :, 1:].min() < 1.0 - 1e-3:
                raise AssertionError("anchored window mask must be f0=0, later=1")
            if not torch.equal(video[:, :, 1:], window["y_coarse"][:, :, 1:]):
                raise AssertionError("anchored window y_rgb f1.. must equal z_coarse")
            if not torch.allclose(video[:, :, 0], window["z_ref"][:, :, 0], atol=1e-3, rtol=1e-3):
                raise AssertionError("anchored window y_rgb f0 must equal z_ref")
        else:
            if mask.min() < 1.0 - 1e-3:
                raise AssertionError("non-anchored window mask must be all 1.0")
            if not torch.equal(video, window["y_coarse"]):
                raise AssertionError("non-anchored window y_rgb must equal z_coarse")
        if z_gt is not None:
            gt = z_gt[:, :, window["start"]:window["start"] + WINDOW_LATENTS]
            if torch.allclose(video.float(), gt.float(), atol=1e-3, rtol=1e-3):
                raise AssertionError(f"window {window['start']} y_rgb leaked GT")
        report.append(entry)
    if view_type == "cross_view" and any(window["anchored"] for window in windows):
        raise AssertionError("cross_view must not anchor")
    return report


def run_multidiffusion(model, z, starts, view_type, prompt, negative_prompt,
                       prompt_lengths, negative_lengths, z_ref_i0, steps, strength,
                       guidance_scale, generator):
    from diffusers import FlowMatchEulerDiscreteScheduler
    scheduler = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000, shift=5.0, use_dynamic_shifting=False)
    scheduler.set_timesteps(steps, device=z["coarse"].device)
    timesteps = scheduler.timesteps
    sigmas = timesteps.float() / 1000.0
    allowed = torch.nonzero(sigmas <= strength + 1e-6).flatten()
    start = int(allowed[0]) if allowed.numel() else len(timesteps) - 1
    sigma_start = float(sigmas[start])
    windows = build_windows(z, starts, view_type, z_ref_i0)
    frame_count, height, width = z["coarse"].shape[2:]
    noise = torch.randn(z["coarse"].shape, device=z["coarse"].device,
                        dtype=z["coarse"].dtype, generator=generator)
    if sigma_start >= 1.0:
        sample = noise
    else:
        sample = ((1.0 - sigma_start) * z["coarse"].float() + sigma_start * noise.float()).to(z["coarse"].dtype)
    if view_type == "same_view":
        sample[:, :, 0] = z_ref_i0[:, :, 0]
    total = torch.zeros(z["coarse"].shape, device=z["coarse"].device, dtype=torch.float32)
    norm = torch.zeros((1, 1, frame_count, 1, 1), device=z["coarse"].device, dtype=torch.float32)
    for window in windows:
        end = window["start"] + WINDOW_LATENTS
        total[:, :, window["start"]:end] += window["weight"].float() * sample[:, :, window["start"]:end].float()
        norm[:, :, window["start"]:end] += window["weight"].float()
    sample = (total / norm).to(sample.dtype)
    if view_type == "same_view":
        sample[:, :, 0] = z_ref_i0[:, :, 0]
    model.transformer.eval()
    for timestep in timesteps[start:]:
        model_timestep = timestep.reshape(1)
        total = torch.zeros_like(sample, dtype=torch.float32)
        norm = torch.zeros((1, 1, frame_count, 1, 1), device=sample.device, dtype=torch.float32)
        for window in windows:
            begin = window["start"]
            end = begin + WINDOW_LATENTS
            local = sample[:, :, begin:end]
            if window["anchored"]:
                local = local.clone()
                local[:, :, 0] = z_ref_i0[:, :, 0]
                step_timestep = anchor_timestep(model_timestep, WINDOW_LATENTS, height, width)
            else:
                step_timestep = model_timestep
            with torch.autocast(device_type=sample.device.type, dtype=torch.bfloat16):
                pred = model.predict_velocity(local, window["y"], prompt, z_ref_i0,
                                              step_timestep, prompt_lengths=prompt_lengths)
                pred_uncond = model.predict_velocity(local, window["y"], negative_prompt,
                                                     z_ref_i0, step_timestep,
                                                     prompt_lengths=negative_lengths)
                pred = pred_uncond + guidance_scale * (pred - pred_uncond)
            # diffusers advances step_index per step() call and each timestep
            # fans out into several windows, so re-sync it from the timestep.
            scheduler._step_index = None
            nxt = scheduler.step(pred, timestep, local).prev_sample
            if window["anchored"]:
                nxt[:, :, 0] = z_ref_i0[:, :, 0]
            del pred, pred_uncond
            total[:, :, begin:end] += window["weight"].float() * nxt.float()
            norm[:, :, begin:end] += window["weight"].float()
        sample = (total / norm).to(sample.dtype)
        if view_type == "same_view":
            sample[:, :, 0] = z_ref_i0[:, :, 0]
    return sample, {"sigma_start": sigma_start, "start_index": start,
                    "windows": [window["start"] for window in windows]}


def psnr(pred, target, mask=None):
    error = pred.astype(np.float64) - target.astype(np.float64)
    if mask is not None:
        error = error[mask]
    return float(10.0 * np.log10(255.0 ** 2 / max(float(np.mean(error * error)), 1e-12)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--coarse-dir", type=Path, required=True)
    parser.add_argument("--depth-dir", type=Path, required=True)
    parser.add_argument("--normal-dir", type=Path, required=True)
    parser.add_argument("--instance-dir", type=Path, required=True)
    parser.add_argument("--alpha-dir", type=Path, default=None)
    parser.add_argument("--ref-path", type=Path, required=True)
    parser.add_argument("--gt-dir", type=Path, default=None)
    parser.add_argument("--view-type", required=True, choices=("same_view", "cross_view"))
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--pad-to", type=int, default=0)
    parser.add_argument("--window-starts", required=True,
                        help="comma separated latent-frame starts, e.g. 0,4,8,12,15")
    parser.add_argument("--prompt-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--strength", type=float, default=0.80)
    parser.add_argument("--guidance-scale", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--y-rgb-mode", default="coarse_anchored",
                        choices=("coarse_anchored",))
    parser.add_argument("--zero-conv-inputs", default="normal_inst", choices=("normal_inst",))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    width, height = 832, 480
    pad_to = args.pad_to or args.frames
    starts = [int(value) for value in args.window_starts.split(",")]
    load_transformer_class()
    from videox_fun.models.wan_vae3_8 import AutoencoderKLWan3_8
    device = torch.device(args.device)
    timings = {}
    started = time.time()
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    vae = AutoencoderKLWan3_8.from_pretrained(
        str(CHECKPOINT / config["vae_kwargs"]["vae_subpath"]),
        additional_kwargs=config["vae_kwargs"]).to(device=device, dtype=torch.float32).eval()
    vae.requires_grad_(False)
    encode_started = time.time()
    def as5d(tensor):
        return tensor[None] if tensor.ndim == 4 else tensor
    z_coarse = as5d(encode(vae, load_video(args.coarse_dir, args.frames, width, height, pad_to=pad_to).to(device))).to(torch.bfloat16)
    z_depth = as5d(encode(vae, load_video(args.depth_dir, args.frames, width, height, "L", pad_to=pad_to).repeat(3, 1, 1, 1).to(device))).to(torch.bfloat16)
    z_normal = as5d(encode(vae, load_video(args.normal_dir, args.frames, width, height, pad_to=pad_to).to(device))).to(torch.bfloat16)
    z_inst = as5d(encode(vae, load_video(args.instance_dir, args.frames, width, height, pad_to=pad_to).to(device))).to(torch.bfloat16)
    expected_latents = (pad_to - 1) // 4 + 1
    if z_coarse.shape[2] != expected_latents:
        raise AssertionError(f"latent length {z_coarse.shape[2]} != expected {expected_latents}")
    z_gt = None
    if args.gt_dir:
        z_gt = as5d(encode(vae, load_video(args.gt_dir, args.frames, width, height, pad_to=pad_to).to(device))).to(torch.bfloat16)
    ref = cv2.imread(str(args.ref_path), cv2.IMREAD_COLOR)
    ref = cv2.cvtColor(cv2.resize(ref, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    ref_video = torch.from_numpy(ref.astype(np.float32) / 255.0).permute(2, 0, 1)[None, :, None].to(device)
    z_ref_i0 = as5d(encode(vae, ref_video[0])).to(torch.bfloat16)
    if z_ref_i0.shape[2] != 1:
        raise AssertionError(f"reference latent must have one temporal frame, got {tuple(z_ref_i0.shape)}")
    timings["vae_encode_sec"] = time.time() - encode_started
    z = {"coarse": z_coarse, "depth": z_depth, "normal": z_normal, "inst": z_inst,
         "zero_conv": None, "zero_conv_args": None}
    prompt, negative_prompt, prompt_lengths, negative_lengths, prompt_text, negative_text = \
        load_prompt(args.prompt_cache)
    prompt, negative_prompt = prompt.to(device), negative_prompt.to(device)
    del vae
    torch.cuda.empty_cache()
    model = LiveRefinerWan(device=args.device, y_rgb_mode=args.y_rgb_mode,
                           zero_conv_inputs=args.zero_conv_inputs)
    payload = model.load_checkpoint(args.checkpoint)
    model.eval()
    z["zero_conv"] = model.zero_conv
    z["zero_conv_args"] = model.zero_conv_args
    generator = torch.Generator(device=device).manual_seed(args.seed)
    denoise_started = time.time()
    with torch.no_grad():
        latent, denoise_info = run_multidiffusion(
            model, z, starts, args.view_type, prompt, negative_prompt,
            prompt_lengths, negative_lengths, z_ref_i0, args.steps, args.strength,
            args.guidance_scale, generator)
    timings["denoise_sec"] = time.time() - denoise_started
    audit = audit_windows(build_windows(z, starts, args.view_type, z_ref_i0),
                          z_gt, args.view_type, args.y_rgb_mode)
    del model, z
    torch.cuda.empty_cache()
    vae = AutoencoderKLWan3_8.from_pretrained(
        str(CHECKPOINT / config["vae_kwargs"]["vae_subpath"]),
        additional_kwargs=config["vae_kwargs"]).to(device=device, dtype=torch.float32).eval()
    vae.requires_grad_(False)
    decode_started = time.time()
    with torch.no_grad():
        decoded = vae.decode(latent.float()).sample.float().clamp(-1, 1)
    timings["vae_decode_sec"] = time.time() - decode_started
    decoded = decoded[0, :, :args.frames].cpu()
    pred_dir = args.output_dir / "pred_rgb"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_frames = []
    for frame in range(decoded.shape[1]):
        rgb = ((decoded[:, frame].permute(1, 2, 0) + 1.0) * 0.5).clamp(0, 1).numpy()
        rgb = (rgb * 255).round().astype(np.uint8)
        pred_frames.append(rgb)
        cv2.imwrite(str(pred_dir / f"{frame:05d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    torch.save(latent[0].to(torch.bfloat16).cpu(), args.output_dir / "pred_latent.pt")
    del vae, latent, decoded
    torch.cuda.empty_cache()
    metrics = {}
    if args.gt_dir:
        from skimage.metrics import structural_similarity
        import lpips
        loss_fn = lpips.LPIPS(net="alex").to(device).eval()
        gt_frames = [cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
                     for path in numeric_pngs(args.gt_dir)[:args.frames]]
        coarse_frames = [cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
                         for path in numeric_pngs(args.coarse_dir)[:args.frames]]
        alpha_dir = args.alpha_dir or args.coarse_dir
        masks = []
        for index in range(args.frames):
            path = alpha_dir / f"alpha_{index:05d}.png"
            masks.append(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 127 if path.exists() else None)
        def tensor(image):
            return torch.from_numpy(image.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None].to(device)
        def evaluate(frames):
            full, fg, ssim_values, lpips_values = [], [], [], []
            for index, image in enumerate(frames):
                gt = gt_frames[index]
                mask = masks[index]
                full.append(psnr(image, gt))
                if mask is not None:
                    fg.append(psnr(image, gt, mask))
                ssim_values.append(float(structural_similarity(
                    image, gt, channel_axis=2, data_range=255)))
                with torch.no_grad():
                    lpips_values.append(float(loss_fn(tensor(image), tensor(gt)).item()))
            return full, fg, ssim_values, lpips_values
        pred_full, pred_fg, pred_ssim, pred_lpips = evaluate(pred_frames)
        coarse_full, coarse_fg, coarse_ssim, coarse_lpips = evaluate(coarse_frames)
        def temporal_l1(frames):
            values = []
            for index in range(1, len(frames)):
                delta = frames[index].astype(np.float64) - frames[index - 1].astype(np.float64)
                gt_delta = gt_frames[index].astype(np.float64) - gt_frames[index - 1].astype(np.float64)
                values.append(float(np.abs(delta - gt_delta).mean()))
            return values
        pred_temporal = temporal_l1(pred_frames)
        coarse_temporal = temporal_l1(coarse_frames)
        metrics = {
            "pred": {"psnr": float(np.mean(pred_full)),
                     "fg_psnr": float(np.mean(pred_fg)) if pred_fg else None,
                     "ssim": float(np.mean(pred_ssim)), "lpips": float(np.mean(pred_lpips)),
                     "temporal_l1": float(np.mean(pred_temporal)),
                     "per_frame_psnr": [round(v, 3) for v in pred_full]},
            "coarse": {"psnr": float(np.mean(coarse_full)),
                       "fg_psnr": float(np.mean(coarse_fg)) if coarse_fg else None,
                       "ssim": float(np.mean(coarse_ssim)), "lpips": float(np.mean(coarse_lpips)),
                       "temporal_l1": float(np.mean(coarse_temporal))},
        }
        del loss_fn
        torch.cuda.empty_cache()
    timings["total_sec"] = time.time() - started
    summary = {
        "checkpoint": str(args.checkpoint), "checkpoint_step": payload["step"],
        "view_type": args.view_type, "y_rgb_mode": args.y_rgb_mode,
        "zero_conv_inputs": args.zero_conv_inputs,
        "frames": args.frames, "pad_to": pad_to,
        "window_starts_latent": denoise_info["windows"],
        "window_starts_frames": [start * 4 for start in denoise_info["windows"]],
        "window_latents": WINDOW_LATENTS, "blend": "linear_crossfade_every_step",
        "strength": args.strength, "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "sigma_start": denoise_info["sigma_start"], "start_index": denoise_info["start_index"],
        "prompt": prompt_text, "negative_prompt": negative_text,
        "ref_path": str(args.ref_path),
        "sources": {"coarse": str(args.coarse_dir), "depth": str(args.depth_dir),
                    "normal": str(args.normal_dir), "instance": str(args.instance_dir),
                    "gt": str(args.gt_dir) if args.gt_dir else None},
        "contract_audit": audit, "timings": timings, "metrics": metrics,
    }
    (args.output_dir / "inference_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in
                      ("frames", "window_starts_frames", "sigma_start", "timings", "metrics")},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
