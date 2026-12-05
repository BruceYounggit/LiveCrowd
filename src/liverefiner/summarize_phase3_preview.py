#!/usr/bin/env python3
"""Aggregate v2 81f/48f preview metrics and timings into one Markdown table."""
import json
from pathlib import Path

WORK = Path("/mnt/d/yunfei/LiveCrowd")
OUT = WORK / "outputs/liverefiner/phase3/video_preview_v2_81f"

ROWS = [("hugging", "camA", "81"), ("hugging", "camB", "81"),
        ("hugging", "camC", "48"),
        ("legoassemble", "camA", "81"), ("legoassemble", "camB", "81"),
        ("legoassemble", "camC", "48")]


def fmt(value, digits=3):
    return "—" if value is None else f"{value:.{digits}f}"


def main():
    lines = ["| scene | cam | frames | ours PSNR | ours FG-PSNR | ours SSIM | ours LPIPS | ours T-L1 | coarse PSNR | coarse SSIM | coarse LPIPS | coarse T-L1 | encode s | denoise s | decode s | total s |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    detail = {}
    for scene, cam, frames in ROWS:
        path = OUT / scene / cam / "inference_summary.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        timings = data["timings"]
        detail[f"{scene}/{cam}"] = {
            "windows": data["window_starts_latent"],
            "sigma_start": data["sigma_start"],
            "steps": data["steps"],
            "strength": data["strength"],
            "guidance_scale": data["guidance_scale"],
            "timings": timings,
            "metrics": data.get("metrics", {}),
        }
        metrics = data.get("metrics") or {}
        pred = metrics.get("pred", {})
        coarse = metrics.get("coarse", {})
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {:.1f} | {:.1f} | {:.1f} | {:.1f} |".format(
            scene, cam, frames,
            fmt(pred.get("psnr")), fmt(pred.get("fg_psnr")), fmt(pred.get("ssim")),
            fmt(pred.get("lpips")), fmt(pred.get("temporal_l1")),
            fmt(coarse.get("psnr")), fmt(coarse.get("ssim")),
            fmt(coarse.get("lpips")), fmt(coarse.get("temporal_l1")),
            timings["vae_encode_sec"], timings["denoise_sec"],
            timings["vae_decode_sec"], timings["total_sec"]))
    table = "\n".join(lines)
    (OUT / "metrics_summary.md").write_text(table + "\n", encoding="utf-8")
    (OUT / "metrics_detail.json").write_text(json.dumps(detail, indent=2), encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
