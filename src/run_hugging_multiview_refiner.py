#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from refiner_sd_turbo.model import SDTurboRefiner


def load_rgb(path):
    image = Image.open(path).convert("RGB")
    if image.size != (512, 512):
        image = image.resize((512, 512), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default=str(WORK / "outputs/01_hugging_clip0/multiview_refiner_inputs"))
    parser.add_argument("--checkpoint", default=str(WORK / "outputs/thuman21_refiner/checkpoints/best.pt"))
    parser.add_argument("--output-dir", default=str(WORK / "outputs/01_hugging_clip0/multiview_refiner_pseudo_gt"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"refiner checkpoint not found: {checkpoint}")
    input_root = Path(args.input_dir)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = SDTurboRefiner().to(device)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "generator" in payload:
        model.load_state_dict(payload["generator"], strict=False)
    else:
        model.load_checkpoint(checkpoint)
    model.eval()
    summary = {}
    for person_dir in sorted(p for p in input_root.iterdir() if p.is_dir() and p.name.startswith("person_")):
        output_person = output_root / person_dir.name
        output_person.mkdir(parents=True, exist_ok=True)
        view_dirs = sorted(p for p in person_dir.iterdir() if p.is_dir() and p.name.startswith("view_"))
        for start in range(0, len(view_dirs), args.batch_size):
            chunk = view_dirs[start:start + args.batch_size]
            coarse = torch.stack([load_rgb(p / "coarse_rgb.jpg") for p in chunk]).to(device)
            normal = torch.stack([load_rgb(p / "smplx_normal.png") for p in chunk]).to(device)
            generator = torch.Generator(device=device).manual_seed(args.seed + start)
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pred = model.infer(coarse, normal, generator=generator).float().cpu()
            for view_dir, tensor in zip(chunk, pred):
                output_view = output_person / view_dir.name
                output_view.mkdir(parents=True, exist_ok=True)
                array = (tensor.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                Image.fromarray(array).save(output_view / "pseudo_gt_rgb.jpg", quality=95)
        summary[person_dir.name] = {"views": len(view_dirs), "checkpoint": args.checkpoint}
        print(person_dir.name, summary[person_dir.name], flush=True)
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
