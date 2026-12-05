"""Aggregate V4 ROI AR-FG inference metrics with the Sec 48 v2 AR reference."""
import json
from pathlib import Path

WORK = Path("/mnt/d/yunfei/LiveCrowd")
OUT = WORK / "outputs/liverefiner/v4_heldout_eval/ar"
OLD_METRICS = WORK / "outputs/liverefiner/phase3/video_ar_fg_v2_81f/metrics_detail.json"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    old = load(OLD_METRICS)
    rows = []
    for scene in ("hugging", "legoassemble"):
        for cam in ("camA", "camB"):
            summary = load(OUT / scene / cam / "inference_summary.json")
            metrics = summary["metrics"]
            old_cam = old[scene][cam]
            old_key = "v2 AR-FG (Ours)"
            boundaries = [b["ratio_prev"] for b in metrics["boundary_pred"]] + \
                         [b["ratio_next"] for b in metrics["boundary_pred"]]
            rows.append({
                "scene": scene, "cam": cam, "view_type": summary["view_type"],
                "strength": summary["strength"], "frames": summary["frames"],
                "v4_psnr": metrics["pred"]["all_frames"]["psnr"],
                "v4_fg_psnr": metrics["pred"]["all_frames"]["fg_psnr"],
                "v4_fg_ssim": metrics["pred"]["all_frames"]["fg_ssim"],
                "v4_fg_lpips": metrics["pred"]["all_frames"]["fg_lpips"],
                "v4_temporal_l1": metrics["pred"]["all_frames"]["temporal_l1"],
                "v4_fg_psnr_late": metrics["pred"]["from_f40"]["fg_psnr"],
                "v4_fg_ssim_late": metrics["pred"]["from_f40"]["fg_ssim"],
                "v4_fg_lpips_late": metrics["pred"]["from_f40"]["fg_lpips"],
                "coarse_fg_psnr": metrics["coarse"]["all_frames"]["fg_psnr"],
                "coarse_fg_psnr_late": metrics["coarse"]["from_f40"]["fg_psnr"],
                "max_seam_ratio": float(max(boundaries)) if boundaries else None,
                "v2_full_frame_fg_psnr": old_cam[old_key]["metrics"]["all_frames"]["fg_psnr"],
                "v2_full_frame_fg_psnr_late":
                    old_cam[old_key]["metrics"]["from_f40"]["fg_psnr"],
            })
    orbit = []
    for scene in ("hugging", "legoassemble"):
        summary = load(OUT / scene / "camC" / "inference_summary.json")
        orbit.append({"scene": scene, "frames": summary["frames"],
                      "strength": summary["strength"],
                      "timings": summary["timings"]["total_sec"]})
    lines = ["| scene | cam | view | s | FG-PSNR V4 / coarse | FG-SSIM V4 | FG-LPIPS V4 | "
             "f40-80 FG-PSNR V4 / coarse | f40-80 FG-LPIPS V4 | max seam ratio | "
             "v2 full-frame FG-PSNR (all / f40-80) |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(
            f"| {row['scene']} | {row['cam']} | {row['view_type']} | "
            f"{row['strength']:.1f} | {row['v4_fg_psnr']:.2f} / {row['coarse_fg_psnr']:.2f} | "
            f"{row['v4_fg_ssim']:.4f} | {row['v4_fg_lpips']:.4f} | "
            f"{row['v4_fg_psnr_late']:.2f} / {row['coarse_fg_psnr_late']:.2f} | "
            f"{row['v4_fg_lpips_late']:.4f} | {row['max_seam_ratio']:.3f} | "
            f"{row['v2_full_frame_fg_psnr']:.2f} / {row['v2_full_frame_fg_psnr_late']:.2f} |")
    text = "\n".join(lines) + "\n"
    (OUT / "ar_metrics.md").write_text(text, encoding="utf-8")
    (OUT / "ar_metrics.json").write_text(json.dumps(
        {"rows": rows, "orbit_timings": orbit}, indent=2), encoding="utf-8")
    print(text)
    print(json.dumps(orbit, indent=2))


if __name__ == "__main__":
    main()
