#!/usr/bin/env python3
"""Autoregressive clean-frame continuation inference on the frozen v2 refiner.

Pure-128-gray foreground inputs for every view (CamA drops the SD-inpaint
background plate; CamB/orbit are gray already). The 81-frame sequence is cut
into contiguous 21-pixel-frame windows aligned to the Wan2.2 VAE (1+4k) layout:
[0:21], [20:41], [40:61], [60:81]; adjacent windows share exactly one pixel
frame. 48-frame orbits use [0:21], [20:41], [27:48].

Within a window there is NO cross-window averaging. Window 0 of CamA hard-
anchors the clean CamA frame-0 foreground latent (mask f0=0, y_rgb f0=z_I0_fg);
every later window re-encodes the previous window's decoded boundary frame and
hard-anchors it the same way. Cross-view cameras leave window 0 unanchored
(mask all 1, y_rgb=z_coarse) and join the same continuation from window 1.
Nothing loaded here comes from the target view's GT except the CamA frame-0
reference, which the protocol allows for every view.
"""
import argparse
import hashlib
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
from liverefiner.infer_multidiffusion import anchor_timestep, load_prompt, psnr

CHECKPOINT = Path("/mnt/d/yunfei/models/Wan2.2-Fun-5B-Control")
CONFIG = WORK / "configs/wan22_fun5b_control.yaml"
WINDOW_PIXELS = 21
WINDOW_LATENTS = 6
GRAY = 128.0


def sha256_file(path):
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def load_frames(directory, indices, width, height, mode="RGB"):
    frames = []
    for index in indices:
        path = Path(directory) / f"{index:05d}.png"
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
    return np.stack(frames)


def to_video(array):
    """uint8 [T,H,W,C] or [T,H,W] -> float tensor [3,T,H,W] in [0,1]."""
    tensor = torch.from_numpy(array.astype(np.float32) / 255.0)
    if tensor.ndim == 4:
        return tensor.permute(3, 0, 1, 2).contiguous()
    return tensor[:, None].permute(1, 0, 2, 3).contiguous().repeat(3, 1, 1, 1)


@torch.no_grad()
def encode(vae, video):
    return vae.encode(video.unsqueeze(0) * 2.0 - 1.0)[0].mode()


@torch.no_grad()
def encode_frames(vae, array, device):
    return encode(vae, to_video(array).to(device)).to(torch.bfloat16)


def build_window_y(z_coarse, z_depth, z_normal, z_inst, zero_conv, zero_conv_args,
                   anchor):
    mask = torch.ones((1, 4, WINDOW_LATENTS, z_coarse.shape[3], z_coarse.shape[4]),
                      device=z_coarse.device, dtype=z_coarse.dtype)
    video = z_coarse.clone()
    if anchor is not None:
        mask[:, :, 0] = 0.0
        video[:, :, 0] = anchor[:, :, 0]
    z_masked = video * (1.0 - mask[:, :1])
    y_inpaint = torch.cat((z_depth, mask, z_masked), dim=1)
    residual = zero_conv(*zero_conv_args(z_coarse, z_normal, z_inst))
    y = torch.cat((z_depth + residual, mask, video), dim=1)
    return {"y": y, "y_inpaint": y_inpaint, "mask": mask, "video": video,
            "z_coarse": z_coarse, "anchored": anchor is not None}


def make_scheduler(steps, device):
    from diffusers import FlowMatchEulerDiscreteScheduler
    scheduler = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000, shift=5.0, use_dynamic_shifting=False)
    scheduler.set_timesteps(steps, device=device)
    return scheduler


def run_window(model, window, anchor, z_ref_i0, prompt, negative_prompt,
               prompt_lengths, negative_lengths, steps, strength, guidance_scale,
               generator):
    device = window["y"].device
    scheduler = make_scheduler(steps, device)
    timesteps = scheduler.timesteps
    sigmas = timesteps.float() / 1000.0
    allowed = torch.nonzero(sigmas <= strength + 1e-6).flatten()
    start = int(allowed[0]) if allowed.numel() else len(timesteps) - 1
    sigma_start = float(sigmas[start])
    z_coarse = window["z_coarse"]
    noise = torch.randn(z_coarse.shape, device=device, dtype=z_coarse.dtype,
                        generator=generator)
    if sigma_start >= 1.0:
        sample = noise
    else:
        sample = ((1.0 - sigma_start) * z_coarse.float() + sigma_start * noise.float()
                  ).to(z_coarse.dtype)
    if anchor is not None:
        sample[:, :, 0] = anchor[:, :, 0]
    height, width = z_coarse.shape[3], z_coarse.shape[4]
    model.transformer.eval()
    for timestep in timesteps[start:]:
        model_timestep = timestep.reshape(1)
        local = sample
        if anchor is not None:
            local = sample.clone()
            local[:, :, 0] = anchor[:, :, 0]
            token_timestep = anchor_timestep(model_timestep, WINDOW_LATENTS, height, width)
        else:
            token_timestep = model_timestep
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            pred = model.predict_velocity(local, window["y"], prompt, z_ref_i0,
                                          token_timestep, prompt_lengths=prompt_lengths)
            pred_uncond = model.predict_velocity(local, window["y"], negative_prompt,
                                                 z_ref_i0, token_timestep,
                                                 prompt_lengths=negative_lengths)
            pred = pred_uncond + guidance_scale * (pred - pred_uncond)
        # diffusers advances step_index per step(); reset for every window.
        scheduler._step_index = None
        nxt = scheduler.step(pred, timestep, local).prev_sample
        if anchor is not None:
            nxt[:, :, 0] = anchor[:, :, 0]
        del pred, pred_uncond, local
        sample = nxt
    return sample, {"sigma_start": sigma_start, "start_index": start}


def decode_frames(vae, latent):
    decoded = vae.decode(latent.float()).sample.float().clamp(-1, 1)[0].cpu()
    frames = []
    for index in range(decoded.shape[1]):
        rgb = ((decoded[:, index].permute(1, 2, 0) + 1.0) * 0.5).clamp(0, 1).numpy()
        frames.append((rgb * 255).round().astype(np.uint8))
    return frames


def audit_window(window, anchor, provenance):
    mask = window["y_inpaint"][:, 48:52]
    video = window["y"][:, 52:100]
    if window["anchored"]:
        if mask[:, :, 0].max() > 1e-3 or mask[:, :, 1:].min() < 1.0 - 1e-3:
            raise AssertionError("anchored window mask must be f0=0, later=1")
        if not torch.equal(video[:, :, 1:], window["z_coarse"][:, :, 1:]):
            raise AssertionError("anchored window y_rgb f1.. must equal z_coarse")
        if not torch.equal(video[:, :, 0], anchor[:, :, 0]):
            raise AssertionError("anchored window y_rgb f0 must equal the anchor latent")
    else:
        if mask.min() < 1.0 - 1e-3:
            raise AssertionError("non-anchored window mask must be all 1.0")
        if not torch.equal(video, window["z_coarse"]):
            raise AssertionError("non-anchored window y_rgb must equal z_coarse")
    return {"anchored": bool(window["anchored"]), "anchor_provenance": provenance,
            "mask_f0": float(mask[:, :, 0].max()),
            "mask_later_min": float(mask[:, :, 1:].min())}


def composite(image, mask):
    return np.where(mask[..., None], image, np.uint8(GRAY)).astype(np.uint8)


def boundary_report(frames, gt_frames, boundaries):
    report = []
    for boundary in boundaries:
        pred = frames[boundary].astype(np.float64)
        gt = gt_frames[boundary].astype(np.float64)
        d = lambda a, b: float(np.abs(a - b).mean())
        pred_prev = d(pred, frames[boundary - 1].astype(np.float64))
        pred_next = d(pred, frames[boundary + 1].astype(np.float64))
        gt_prev = d(gt, gt_frames[boundary - 1].astype(np.float64))
        gt_next = d(gt, gt_frames[boundary + 1].astype(np.float64))
        err_prev = d(pred - frames[boundary - 1].astype(np.float64),
                     gt - gt_frames[boundary - 1].astype(np.float64))
        err_next = d(pred - frames[boundary + 1].astype(np.float64),
                     gt - gt_frames[boundary + 1].astype(np.float64))
        report.append({
            "boundary_frame": boundary,
            "pred_diff_prev": round(pred_prev, 3), "pred_diff_next": round(pred_next, 3),
            "gt_diff_prev": round(gt_prev, 3), "gt_diff_next": round(gt_next, 3),
            "ratio_prev": round(pred_prev / max(gt_prev, 1e-6), 4),
            "ratio_next": round(pred_next / max(gt_next, 1e-6), 4),
            "delta_err_prev": round(err_prev, 3), "delta_err_next": round(err_next, 3)})
    return report


def compute_metrics(frames, gt_frames, masks, device, stats_segments):
    from skimage.metrics import structural_similarity
    import lpips
    loss_fn = lpips.LPIPS(net="alex").to(device).eval()

    def tensor(image):
        return torch.from_numpy(image.astype(np.float32) / 127.5 - 1.0
                                ).permute(2, 0, 1)[None].to(device)

    per = {"psnr": [], "fg_psnr": [], "ssim": [], "fg_ssim": [], "lpips": [], "fg_lpips": []}
    for index, image in enumerate(frames):
        gt = gt_frames[index]
        mask = masks[index]
        per["psnr"].append(psnr(image, gt))
        per["fg_psnr"].append(psnr(image, gt, mask))
        per["ssim"].append(float(structural_similarity(image, gt, channel_axis=2, data_range=255)))
        per["fg_ssim"].append(float(structural_similarity(
            composite(image, mask), composite(gt, mask), channel_axis=2, data_range=255)))
        with torch.no_grad():
            per["lpips"].append(float(loss_fn(tensor(image), tensor(gt)).item()))
            per["fg_lpips"].append(float(loss_fn(
                tensor(composite(image, mask)), tensor(composite(gt, mask))).item()))
    temporal = []
    for index in range(1, len(frames)):
        delta = frames[index].astype(np.float64) - frames[index - 1].astype(np.float64)
        gt_delta = gt_frames[index].astype(np.float64) - gt_frames[index - 1].astype(np.float64)
        temporal.append(float(np.abs(delta - gt_delta).mean()))
    del loss_fn
    torch.cuda.empty_cache()

    def aggregate(indices):
        return {
            "psnr": float(np.mean([per["psnr"][i] for i in indices])),
            "fg_psnr": float(np.mean([per["fg_psnr"][i] for i in indices])),
            "ssim": float(np.mean([per["ssim"][i] for i in indices])),
            "fg_ssim": float(np.mean([per["fg_ssim"][i] for i in indices])),
            "lpips": float(np.mean([per["lpips"][i] for i in indices])),
            "fg_lpips": float(np.mean([per["fg_lpips"][i] for i in indices])),
            "temporal_l1": float(np.mean([temporal[i - 1] for i in indices if i > 0]))
            if len(indices) > 1 else None,
        }

    result = {name: aggregate(list(range(start, end + 1)))
              for name, (start, end) in stats_segments.items()}
    result["per_frame_psnr"] = [round(v, 3) for v in per["psnr"]]
    result["per_frame_fg_psnr"] = [round(v, 3) for v in per["fg_psnr"]]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--coarse-dir", type=Path, required=True)
    parser.add_argument("--depth-dir", type=Path, required=True)
    parser.add_argument("--normal-dir", type=Path, required=True)
    parser.add_argument("--instance-dir", type=Path, required=True)
    parser.add_argument("--mask-dir", type=Path, default=None,
                        help="binary alpha masks used for FG metrics and GT-FG compositing")
    parser.add_argument("--gt-dir", type=Path, default=None)
    parser.add_argument("--ref-path", type=Path, required=True)
    parser.add_argument("--ref-guard", type=Path, required=True,
                        help="CamA I0_fg file; the provided --ref-path must match its sha256")
    parser.add_argument("--view-type", required=True, choices=("same_view", "cross_view"))
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--window-starts", required=True,
                        help="comma separated pixel-frame starts, e.g. 0,20,40,60")
    parser.add_argument("--prompt-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--strength", type=float, default=0.80)
    parser.add_argument("--guidance-scale", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--y-rgb-mode", default="coarse_anchored",
                        choices=("coarse_anchored",))
    parser.add_argument("--zero-conv-inputs", default="normal_inst",
                        choices=("normal_inst", "coarse_normal_inst"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    width, height = 832, 480
    starts = [int(value) for value in args.window_starts.split(",")]
    if starts[0] != 0:
        raise ValueError("window starts must begin at frame 0")
    for previous, current in zip(starts, starts[1:]):
        if not (previous < current <= previous + WINDOW_PIXELS - 1):
            raise ValueError(f"window start {current} must be within ({previous}, "
                             f"{previous + WINDOW_PIXELS - 1}]")
    if starts[-1] + WINDOW_PIXELS < args.frames:
        raise ValueError("last window does not cover the sequence tail")
    ref_sha = sha256_file(args.ref_path)
    if ref_sha != sha256_file(args.ref_guard):
        raise AssertionError("--ref-path must be the CamA I0_fg reference")

    load_transformer_class()
    from videox_fun.models.wan_vae3_8 import AutoencoderKLWan3_8
    device = torch.device(args.device)
    timings = {"windows": []}
    started = time.time()
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))

    vae = AutoencoderKLWan3_8.from_pretrained(
        str(CHECKPOINT / config["vae_kwargs"]["vae_subpath"]),
        additional_kwargs=config["vae_kwargs"]).to(device=device, dtype=torch.float32).eval()
    vae.requires_grad_(False)
    model = LiveRefinerWan(device=args.device, y_rgb_mode=args.y_rgb_mode,
                           zero_conv_inputs=args.zero_conv_inputs)
    payload = model.load_checkpoint(args.checkpoint)
    model.eval()

    prompt, negative_prompt, prompt_lengths, negative_lengths, prompt_text, negative_text = \
        load_prompt(args.prompt_cache)
    prompt, negative_prompt = prompt.to(device), negative_prompt.to(device)

    ref_image = cv2.imread(str(args.ref_path), cv2.IMREAD_COLOR)
    if ref_image is None:
        raise FileNotFoundError(args.ref_path)
    ref = cv2.cvtColor(cv2.resize(ref_image, (width, height), interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2RGB)
    z_ref_i0 = encode_frames(vae, ref[None], device)
    if z_ref_i0.shape[2] != 1:
        raise AssertionError(f"reference latent must be one frame, got {tuple(z_ref_i0.shape)}")

    generator = torch.Generator(device=device).manual_seed(args.seed)
    pred_frames = []
    prev_decoded = None      # (start, list of 21 uint8 frames)
    prev_end = -1
    window_records = []
    audit = []
    scheduler_info = None
    for position, start in enumerate(starts):
        indices = list(range(start, start + WINDOW_PIXELS))
        if indices[-1] >= args.frames:
            raise ValueError(f"window {indices[0]}..{indices[-1]} exceeds {args.frames} frames")
        window_timing = {"start": start, "frames": [indices[0], indices[-1]]}
        encode_started = time.time()
        z_coarse = encode_frames(vae, load_frames(args.coarse_dir, indices, width, height), device)
        z_depth = encode_frames(vae, load_frames(args.depth_dir, indices, width, height, "L"), device)
        z_normal = encode_frames(vae, load_frames(args.normal_dir, indices, width, height), device)
        z_inst = encode_frames(vae, load_frames(args.instance_dir, indices, width, height), device)
        for name, latent in (("coarse", z_coarse), ("depth", z_depth),
                             ("normal", z_normal), ("instance", z_inst)):
            if latent.shape[2] != WINDOW_LATENTS:
                raise AssertionError(f"{name} window latent length {latent.shape[2]} != {WINDOW_LATENTS}")
        window_timing["encode_sec"] = time.time() - encode_started

        anchor = None
        if position == 0:
            provenance = "camA_i0_fg" if args.view_type == "same_view" else "none_cross_view_init"
            if args.view_type == "same_view":
                anchor = z_ref_i0
        else:
            if start > prev_end:
                raise AssertionError(f"window start {start} is past previous coverage {prev_end}")
            boundary = prev_decoded[1][start - prev_decoded[0]]
            anchor_started = time.time()
            anchor = encode_frames(vae, boundary[None], device)
            window_timing["anchor_encode_sec"] = time.time() - anchor_started
            provenance = f"decoded_frame_{start:05d}"
        window = build_window_y(z_coarse, z_depth, z_normal, z_inst, model.zero_conv,
                                model.zero_conv_args, anchor)
        audit.append({"window": position,
                      **audit_window(window, anchor if anchor is not None else z_coarse,
                                     provenance)})

        denoise_started = time.time()
        with torch.no_grad():
            latent, info = run_window(model, window, anchor, z_ref_i0, prompt,
                                      negative_prompt, prompt_lengths, negative_lengths,
                                      args.steps, args.strength, args.guidance_scale,
                                      generator)
        window_timing["denoise_sec"] = time.time() - denoise_started
        scheduler_info = info

        decode_started = time.time()
        with torch.no_grad():
            decoded = decode_frames(vae, latent)
        window_timing["decode_sec"] = time.time() - decode_started
        prev_decoded = (start, decoded)
        if position == 0:
            kept = list(range(WINDOW_PIXELS))
        else:
            # drop frames already covered by earlier windows (and the anchor duplicate)
            kept = [local for local in range(WINDOW_PIXELS) if start + local > prev_end]
        prev_end = start + WINDOW_PIXELS - 1
        for local in kept:
            pred_frames.append(decoded[local])
        window_timing["kept_global"] = [start + local for local in kept]
        window_records.append(window_timing)
        print(f"window {position} frames {indices[0]}..{indices[-1]} kept "
              f"{window_timing['kept_global'][0]}..{window_timing['kept_global'][-1]} "
              f"({window_timing['denoise_sec']:.0f}s)", flush=True)
        del window, latent, z_coarse, z_depth, z_normal, z_inst
        torch.cuda.empty_cache()
    if len(pred_frames) != args.frames:
        raise AssertionError(f"assembled {len(pred_frames)} frames, expected {args.frames}")

    pred_dir = args.output_dir / "pred_rgb"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for index, rgb in enumerate(pred_frames):
        cv2.imwrite(str(pred_dir / f"{index:05d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    del model
    torch.cuda.empty_cache()

    metrics = {}
    if args.gt_dir:
        gt_frames_list = [cv2.cvtColor(cv2.imread(str(args.gt_dir / f"{index:05d}.png")),
                                       cv2.COLOR_BGR2RGB) for index in range(args.frames)]
        masks = [cv2.imread(str(args.mask_dir / f"{index:05d}.png"), cv2.IMREAD_GRAYSCALE) > 127
                 for index in range(args.frames)]
        coarse_frames = [cv2.cvtColor(cv2.imread(str(args.coarse_dir / f"{index:05d}.png")),
                                      cv2.COLOR_BGR2RGB) for index in range(args.frames)]
        late = min(40, args.frames - 1)
        segments = {"all_frames": [0, args.frames - 1],
                    f"from_f{late:02d}": [late, args.frames - 1]}
        metrics["pred"] = compute_metrics(pred_frames, gt_frames_list, masks, device, segments)
        metrics["coarse"] = compute_metrics(coarse_frames, gt_frames_list, masks, device, segments)
        boundaries = [s for s in starts[1:]]
        metrics["boundary_pred"] = boundary_report(pred_frames, gt_frames_list, boundaries)
        metrics["boundary_coarse"] = boundary_report(coarse_frames, gt_frames_list, boundaries)
        metrics["boundary_note"] = ("diff = mean|frame_b - frame_b±1| in 0-255; "
                                    "ratio = pred/gt drift at the continuation seam; "
                                    "delta_err compares frame differences against GT")
        del gt_frames_list, coarse_frames
        torch.cuda.empty_cache()

    timings["total_sec"] = time.time() - started
    summary = {
        "checkpoint": str(args.checkpoint), "checkpoint_step": payload["step"],
        "method": "autoregressive_clean_frame_continuation",
        "view_type": args.view_type, "y_rgb_mode": args.y_rgb_mode,
        "zero_conv_inputs": args.zero_conv_inputs,
        "frames": args.frames, "window_pixels": WINDOW_PIXELS, "window_latents": WINDOW_LATENTS,
        "window_starts_frames": [int(s) for s in starts],
        "latent_alignment": "each window is VAE-encoded independently at temporal phase 0 "
                            "(21 pixels -> 6 latents)",
        "blend": "none (clean boundary frame re-encoded and hard-anchored)",
        "strength": args.strength, "steps": args.steps,
        "guidance_scale": args.guidance_scale, "seed": args.seed,
        "sigma_start": scheduler_info["sigma_start"] if scheduler_info else None,
        "start_index": scheduler_info["start_index"] if scheduler_info else None,
        "prompt": prompt_text, "negative_prompt": negative_text,
        "ref_path": str(args.ref_path), "ref_sha256": ref_sha,
        "sources": {"coarse": str(args.coarse_dir), "depth": str(args.depth_dir),
                    "normal": str(args.normal_dir), "instance": str(args.instance_dir),
                    "gt": str(args.gt_dir) if args.gt_dir else None,
                    "mask": str(args.mask_dir) if args.mask_dir else None},
        "contract_audit": audit, "window_timings": window_records,
        "timings": timings, "metrics": metrics,
    }
    (args.output_dir / "inference_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in
                      ("frames", "window_starts_frames", "sigma_start", "timings")},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
