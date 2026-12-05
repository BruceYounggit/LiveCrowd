#!/usr/bin/env python3
"""Three-way metric table: Patched v2 4DGS (FG) vs v2 MultiDiffusion (Sec 47) vs v2 AR-FG."""
import json
from pathlib import Path

import cv2
import numpy as np

from liverefiner.infer_autoregressive import boundary_report, compute_metrics

WORK = Path("/mnt/d/yunfei/LiveCrowd")
OUT = WORK / "outputs/liverefiner/phase3/video_ar_fg_v2_81f"
OLD = WORK / "outputs/liverefiner/phase3/video_preview_v2_81f"
COND = OUT / "_conditions"
SCENES = {
    "hugging": {"root": WORK / "outputs/01_hugging_clip0", "frames": 81},
    "legoassemble": {"root": WORK / "outputs/ego_legoassemble_clip0", "frames": 81},
}
BOUNDARIES = [20, 40, 60]
SEGMENTS = {"all_frames": [0, 80], "from_f40": [40, 80]}


def read_frames(directory, count):
    frames = []
    for index in range(count):
        path = Path(directory) / f"{index:05d}.png"
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return frames


def main():
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detail = {}
    for scene, meta in SCENES.items():
        root = meta["root"]
        count = meta["frames"]
        cond = COND / scene
        detail[scene] = {}
        for cam in ("A", "B"):
            gt = read_frames(root / f"gt/cam{cam}", count)
            masks = [cv2.imread(str(cond / f"masks/cam{cam}/{index:05d}.png"),
                                cv2.IMREAD_GRAYSCALE) > 127 for index in range(count)]
            methods = {
                "Patched v2 4DGS (FG)": read_frames(cond / f"coarse_fggray/cam{cam}", count),
                "v2 MultiDiffusion (Sec 47)": read_frames(OLD / scene / f"cam{cam}/pred_rgb", count),
                "v2 AR-FG (Ours)": read_frames(OUT / scene / f"cam{cam}/pred_rgb", count),
            }
            detail[scene][f"cam{cam}"] = {}
            for name, frames in methods.items():
                metrics = compute_metrics(frames, gt, masks, device, SEGMENTS)
                boundaries = boundary_report(frames, gt, BOUNDARIES)
                detail[scene][f"cam{cam}"][name] = {"metrics": metrics,
                                                    "boundaries": boundaries}
                print(f"{scene} cam{cam} {name}: all PSNR {metrics['all_frames']['psnr']:.2f} "
                      f"FG-PSNR {metrics['all_frames']['fg_psnr']:.2f}", flush=True)

    (OUT / "metrics_detail.json").write_text(json.dumps(detail, indent=2), encoding="utf-8")

    keys = [("psnr", "PSNR"), ("fg_psnr", "FG-PSNR"), ("ssim", "SSIM"),
            ("fg_ssim", "FG-SSIM"), ("lpips", "LPIPS"), ("fg_lpips", "FG-LPIPS"),
            ("temporal_l1", "Temporal-L1")]
    lines = ["# AR-FG vs MultiDiffusion 指标（冻结 v2 step1000，零训练）", ""]
    lines.append("FG 口径：mask = 4DGS alpha>=1 的 3x3 闭运算，GT-FG/预测-FG 同 mask 合成到 128 灰底；"
                 "FG-SSIM/FG-LPIPS 在灰底合成图上计算。Temporal-L1 为全帧相邻差误差（0-255）。"
                 "CamB 指标仅供 review（跨视角 GT 不回灌推理）。")
    for segment, label in (("all_frames", "全部 81 帧"), ("from_f40", "f40–f80")):
        lines += ["", f"## {label}", "",
                  "| 场景 | 视角 | 方法 | PSNR | FG-PSNR | SSIM | FG-SSIM | LPIPS | FG-LPIPS | Temporal-L1 |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for scene in SCENES:
            for cam in ("A", "B"):
                for name in ("Patched v2 4DGS (FG)", "v2 MultiDiffusion (Sec 47)", "v2 AR-FG (Ours)"):
                    metrics = detail[scene][f"cam{cam}"][name]["metrics"][segment]
                    view = f"cam{cam}" + (" (review)" if cam == "B" else "")
                    cells = [f"{metrics[key]:.3f}" for key, _ in keys]
                    lines.append(f"| {scene} | {view} | {name} | " + " | ".join(cells) + " |")
    lines += ["", "## 接力边界检查（f19→f20→f21, f39→f40→f41, f59→f60→f61）", "",
              "diff = 相邻帧平均绝对差；ratio = 预测 diff / GT diff。ratio≈1 表示接缝处的帧间变化与 GT 一致，"
              "明显 >1 即跳变/闪烁。", "",
              "| 场景 | 视角 | 方法 | 边界 | pred 前差 | pred 后差 | GT 前差 | GT 后差 | ratio 前 | ratio 后 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for scene in SCENES:
        for cam in ("A", "B"):
            for name in ("Patched v2 4DGS (FG)", "v2 MultiDiffusion (Sec 47)", "v2 AR-FG (Ours)"):
                for entry in detail[scene][f"cam{cam}"][name]["boundaries"]:
                    view = f"cam{cam}" + (" (review)" if cam == "B" else "")
                    lines.append(
                        f"| {scene} | {view} | {name} | f{entry['boundary_frame']} | "
                        f"{entry['pred_diff_prev']:.2f} | {entry['pred_diff_next']:.2f} | "
                        f"{entry['gt_diff_prev']:.2f} | {entry['gt_diff_next']:.2f} | "
                        f"{entry['ratio_prev']:.2f} | {entry['ratio_next']:.2f} |")
    (OUT / "metrics_ar_vs_md.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", OUT / "metrics_ar_vs_md.md", flush=True)


if __name__ == "__main__":
    main()
