#!/usr/bin/env python3
"""Single-window VRAM/time probe for V4 resolution planning (no training).

Runs the frozen v2 checkpoint through one 21-frame window at several spatial
resolutions and records encode/denoise/decode time plus peak VRAM. Uses the
hugging camA pure-gray foreground conditions from Round 48 so the probe is
directly comparable to the delivered AR-FG pipeline.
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
from liverefiner.infer_multidiffusion import load_prompt
from liverefiner.infer_autoregressive import (
    CHECKPOINT, CONFIG, WINDOW_PIXELS, build_window_y, decode_frames,
    encode_frames, load_frames, run_window)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--conditions", type=Path,
                        default=WORK / "outputs/liverefiner/phase3/video_ar_fg_v2_81f/_conditions/hugging")
    parser.add_argument("--ref-path", type=Path, default=None)
    parser.add_argument("--prompt-cache", type=Path,
                        default=WORK / "outputs/liverefiner/latent_cache_test/test/test_hugging_camB.pt")
    parser.add_argument("--resolutions", default="832x480,1024x576,1152x640")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--strength", type=float, default=0.80)
    parser.add_argument("--guidance-scale", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--output-dir", type=Path,
                        default=WORK / "outputs/liverefiner/v4_prep/resolution_probe")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ref_path = args.ref_path or (args.conditions / "ref_i0_fg.png")
    cond = args.conditions

    load_transformer_class()
    from videox_fun.models.wan_vae3_8 import AutoencoderKLWan3_8
    device = torch.device(args.device)
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    vae = AutoencoderKLWan3_8.from_pretrained(
        str(CHECKPOINT / config["vae_kwargs"]["vae_subpath"]),
        additional_kwargs=config["vae_kwargs"]).to(device=device, dtype=torch.float32).eval()
    vae.requires_grad_(False)
    model = LiveRefinerWan(device=args.device, y_rgb_mode="coarse_anchored",
                           zero_conv_inputs="normal_inst")
    model.load_checkpoint(args.checkpoint)
    model.eval()
    prompt, negative_prompt, prompt_lengths, negative_lengths, _, _ = load_prompt(
        args.prompt_cache)
    prompt, negative_prompt = prompt.to(device), negative_prompt.to(device)

    records = []
    for spec in args.resolutions.split(","):
        width, height = (int(v) for v in spec.lower().split("x"))
        record = {"resolution": [width, height], "steps": args.steps}
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            base_alloc = torch.cuda.memory_allocated(device) / 2**30

            ref_image = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
            ref = cv2.cvtColor(cv2.resize(ref_image, (width, height),
                                          interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            z_ref_i0 = encode_frames(vae, ref[None], device)

            indices = list(range(WINDOW_PIXELS))
            enc0 = time.time()
            z_coarse = encode_frames(vae, load_frames(cond / "coarse_fggray/camA", indices, width, height), device)
            z_depth = encode_frames(vae, load_frames(
                WORK / "outputs/01_hugging_clip0/coarse_renders_backdistilled_v2/camA/depth",
                indices, width, height, "L"), device)
            z_normal = encode_frames(vae, load_frames(
                WORK / "outputs/01_hugging_clip0/coarse_renders_backdistilled_v2/camA/normal",
                indices, width, height), device)
            z_inst = encode_frames(vae, load_frames(
                WORK / "outputs/01_hugging_clip0/coarse_renders_backdistilled_v2/camA/instance",
                indices, width, height), device)
            encode_sec = time.time() - enc0
            record["latent_shape"] = list(z_coarse.shape)
            tokens = int(np.prod(z_coarse.shape[2:]))
            record["latent_tokens"] = tokens

            window = build_window_y(z_coarse, z_depth, z_normal, z_inst, model.zero_conv,
                                    model.zero_conv_args, z_ref_i0)
            generator = torch.Generator(device=device).manual_seed(args.seed)
            den0 = time.time()
            with torch.no_grad():
                latent, info = run_window(model, window, z_ref_i0, z_ref_i0, prompt,
                                          negative_prompt, prompt_lengths,
                                          negative_lengths, args.steps, args.strength,
                                          args.guidance_scale, generator)
            denoise_sec = time.time() - den0
            dec0 = time.time()
            frames = decode_frames(vae, latent)
            decode_sec = time.time() - dec0
            for name, index in (("f000", 0), ("f010", 10), ("f020", 20)):
                cv2.imwrite(str(args.output_dir / f"probe_{width}x{height}_{name}.png"),
                            cv2.cvtColor(frames[index], cv2.COLOR_RGB2BGR))
            torch.cuda.synchronize(device)
            record.update({
                "encode_sec": round(encode_sec, 2),
                "denoise_sec": round(denoise_sec, 2),
                "decode_sec": round(decode_sec, 2),
                "total_sec": round(encode_sec + denoise_sec + decode_sec, 2),
                "sigma_start": info["sigma_start"],
                "start_index": info["start_index"],
                "peak_alloc_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
                "peak_reserved_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 2),
                "base_alloc_gib": round(base_alloc, 2),
                "status": "ok",
            })
            del z_coarse, z_depth, z_normal, z_inst, z_ref_i0, window, latent, frames
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError as error:
            torch.cuda.empty_cache()
            record.update({"status": "oom", "error": str(error).splitlines()[0]})
        except Exception as error:  # noqa: BLE001 - probe must record failures
            torch.cuda.empty_cache()
            record.update({"status": "error", "error": repr(error)})
        records.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)

    summary = {"checkpoint": str(args.checkpoint), "conditions": str(cond),
               "ref_path": str(ref_path), "records": records,
               "note": "single window [0:21], 50-step CFG6 s=0.80 inside 21-frame Wan VAE window"}
    (args.output_dir / "resolution_probe.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
