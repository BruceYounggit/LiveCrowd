"""Held-out test evaluation runner for the frozen V4 inference contract.

Runs one checkpoint over a cache manifest under the V4 contract, decodes
pred/GT/coarse latents with the Wan VAE, and stores PNG frames plus GT-derived
foreground masks for the metric summarizer. GT frames are used only after
decoding, for evaluation.
"""
import argparse
import hashlib
import json
import sys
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


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def decode_video(vae, latent, device):
    with torch.no_grad():
        decoded = vae.decode(latent.float()).sample.float().clamp(-1, 1)
    frames = []
    for frame in range(decoded.shape[2]):
        rgb = ((decoded[0, :, frame].permute(1, 2, 0) + 1.0) * 0.5).cpu()
        frames.append((rgb.clamp(0, 1).numpy() * 255).round().astype(np.uint8))
    del decoded
    torch.cuda.empty_cache()
    return frames


def fg_mask_from_gt(frame, threshold=10):
    return (np.abs(frame.astype(np.int16) - 128).max(axis=2) > threshold).astype(np.uint8) * 255


def write_frames(directory, frames):
    directory.mkdir(parents=True, exist_ok=True)
    for index, rgb in enumerate(frames):
        cv2.imwrite(str(directory / f"{index:05d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--strength-same", type=float, default=1.0)
    parser.add_argument("--strength-cross", type=float, default=0.7)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=6.0)
    parser.add_argument("--seed-base", type=int, default=20261130)
    parser.add_argument("--y-rgb-mode", default="coarse_anchored")
    parser.add_argument("--zero-conv-inputs", default="coarse_normal_inst",
                        choices=("normal_inst", "coarse_normal_inst"))
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    records = [json.loads(line) for line in
               args.cache_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.max_pairs:
        records = records[:args.max_pairs]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    load_transformer_class()
    model = LiveRefinerWan(device=args.device, y_rgb_mode=args.y_rgb_mode,
                           zero_conv_inputs=args.zero_conv_inputs)
    payload = model.load_checkpoint(args.checkpoint)
    model.eval()
    vae = load_vae(device)

    rows = []
    for index, record in enumerate(records):
        cache = torch.load(record["cache_path"], map_location="cpu", weights_only=True)
        tensors = {key: cache[key][None].to(device) for key in (
            "z_coarse", "z_depth", "z_normal", "z_inst", "z_ref_i0",
            "y_inpaint", "prompt_embeds", "negative_prompt_embeds")}
        prompt_lengths = cache["prompt_lengths"].to(device)
        negative_prompt_lengths = cache["negative_prompt_lengths"].to(device)
        strength = (args.strength_same if record["view_type"] == "same_view"
                    else args.strength_cross)
        generator = torch.Generator(device=device).manual_seed(args.seed_base + index)
        with torch.no_grad():
            latent = model.infer(
                tensors["z_coarse"], tensors["z_depth"], tensors["z_normal"],
                tensors["z_inst"], tensors["z_ref_i0"], tensors["y_inpaint"],
                tensors["prompt_embeds"], view_type=record["view_type"],
                prompt_lengths=prompt_lengths, steps=args.steps,
                generator=generator, strength=strength,
                negative_prompt_embeds=tensors["negative_prompt_embeds"],
                negative_prompt_lengths=negative_prompt_lengths,
                guidance_scale=args.guidance_scale)
        pair_dir = args.output_dir / record["pair_id"]
        pred = decode_video(vae, latent[0][None].to(device), device)
        gt = decode_video(vae, cache["z_gt"].unsqueeze(0).to(device), device)
        coarse = decode_video(vae, cache["z_coarse"].unsqueeze(0).to(device), device)
        write_frames(pair_dir / "pred_rgb", pred)
        write_frames(pair_dir / "gt_rgb", gt)
        write_frames(pair_dir / "coarse_rgb", coarse)
        mask_dir = pair_dir / "masks"
        mask_dir.mkdir(parents=True, exist_ok=True)
        for frame_index, frame in enumerate(gt):
            cv2.imwrite(str(mask_dir / f"{frame_index:05d}.png"), fg_mask_from_gt(frame))
        rows.append({"pair_id": record["pair_id"], "view_type": record["view_type"],
                     "sequence": record.get("sequence"), "view": record.get("view"),
                     "strength": strength, "frames": len(pred),
                     "crop_box_xyxy": (record.get("roi") or {}).get("crop_box_xyxy"),
                     "roi_margin": record.get("roi_margin")})
        del cache, tensors
        print("infer+decode", index + 1, "/", len(records), record["pair_id"], flush=True)
    summary = {
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_step": payload["step"], "y_rgb_mode": args.y_rgb_mode,
        "zero_conv_inputs": args.zero_conv_inputs,
        "strength_same": args.strength_same, "strength_cross": args.strength_cross,
        "steps": args.steps, "guidance_scale": args.guidance_scale,
        "seed_base": args.seed_base, "cache_manifest": str(args.cache_manifest),
        "cache_manifest_sha256": sha256_file(args.cache_manifest),
        "pairs": rows,
    }
    (args.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2),
                                                      encoding="utf-8")
    print("done", flush=True)


def load_vae(device):
    from videox_fun.models.wan_vae3_8 import AutoencoderKLWan3_8
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    vae = AutoencoderKLWan3_8.from_pretrained(
        str(CHECKPOINT / config["vae_kwargs"]["vae_subpath"]),
        additional_kwargs=config["vae_kwargs"]).to(device=device,
                                                   dtype=torch.float32).eval()
    vae.requires_grad_(False)
    return vae


if __name__ == "__main__":
    main()
