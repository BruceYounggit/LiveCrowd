#!/usr/bin/env python3
"""Summarize unified-mask three-way patched-v2 evaluation."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, required=True)
    args = parser.parse_args()
    methods = [("coarse_4dgs", "Coarse 4DGS"),
               ("old_backdistilled_v2", "Old Back-Distilled v2"),
               ("patched_backdistilled_v2", "Patched Back-Distilled v2")]
    rows = []
    for view in ("camA", "camB"):
        for label, name in methods:
            matches = sorted(args.eval_dir.glob(f"metrics_{view}_{label}_*.json"))
            if len(matches) != 1:
                raise RuntimeError(f"expected one metric file for {view}/{label}, got {matches}")
            data = json.loads(matches[0].read_text())
            data.update(view=view, method=name, label=label)
            rows.append(data)
    payload = dict(mask_policy="Cam B uses cached 81-frame SAM2 RGB masks; Cam A keeps full-image protocol",
                   n_frames=81, rows=rows)
    (args.eval_dir / "three_way_81frame.json").write_text(json.dumps(payload, indent=1))
    lines = ["# Patched Back-Distilled v2: unified 81-frame evaluation", "",
             "Cam B foreground metrics and panel compositing use `masks_sam2_camB/`.", "",
             "| View | Method | PSNR | SSIM | LPIPS | FG-PSNR | FG-LPIPS | Brightness Δ | CLIP-I macro | Temporal-L1 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['view']} | {row['method']} | {row['psnr']:.4f} | {row['ssim']:.5f} | "
                     f"{row['lpips']:.5f} | {row['fg_psnr']:.4f} | {row['fg_lpips']:.5f} | "
                     f"{row['fg_brightness_delta']:+.4f} | {row['clip_i_macro']:.5f} | {row['temporal_l1']:.4f} |")
    (args.eval_dir / "three_way_81frame.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
