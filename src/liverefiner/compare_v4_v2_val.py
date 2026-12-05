import argparse
import json
from pathlib import Path

import cv2
import numpy as np

TILE_W, TILE_H = 416, 240


def load_summary(directory):
    rows = json.loads((Path(directory) / "gate_summary.json").read_text(encoding="utf-8"))
    return {row["pair_id"]: row for row in rows}


def crop_panel(panel_path):
    image = cv2.imread(panel_path)
    if image is None:
        raise FileNotFoundError(panel_path)
    rows = []
    for row in range(3):
        y0 = row * TILE_H
        rows.append([image[y0:y0 + TILE_H, col * TILE_W:(col + 1) * TILE_W] for col in range(3)])
    return rows


def add_header(width, labels):
    strip = np.zeros((34, width, 3), dtype=np.uint8)
    for index, text in enumerate(labels):
        cv2.putText(strip, text, (index * TILE_W + 10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)
    return strip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v4-dir", type=Path, required=True)
    parser.add_argument("--v2-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--v4-label", default="V4 step1000 (s1.0/0.7)")
    parser.add_argument("--v2-label", default="v2 step1000")
    args = parser.parse_args()
    v4 = load_summary(args.v4_dir)
    v2 = load_summary(args.v2_dir)
    missing = sorted(set(v4) ^ set(v2))
    if missing:
        raise ValueError(f"pair mismatch: {missing}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    comparison = []
    written = set()
    for pair_id, record in v4.items():
        other = v2[pair_id]
        pair_tag = pair_id.split("_cam")[-1][0]
        sequence = pair_id.split("_cam")[0].removeprefix("v4_")
        v4_rows = crop_panel(record["panel"])
        v2_rows = crop_panel(other["panel"])
        body = []
        for row in range(3):
            body.append([v4_rows[row][0], v4_rows[row][1], v2_rows[row][1], v4_rows[row][2]])
        body = [np.concatenate(line, axis=1) for line in body]
        header = add_header(TILE_W * 4, ["Coarse", args.v4_label, args.v2_label, "GT"])
        image = np.vstack([header] + body)
        out_path = args.out_dir / f"panel_v4_vs_v2_{sequence}_{pair_tag}.jpg"
        if out_path.name in written:
            raise ValueError(f"duplicate panel name: {out_path.name}")
        written.add(out_path.name)
        cv2.imwrite(str(out_path), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        comparison.append({
            "pair_id": pair_id,
            "view_type": record["view_type"],
            "v4_strength": record["strength"],
            "v2_strength": other["strength"],
            "coarse_fg_psnr": record["coarse_fg_psnr"],
            "v4_fg_psnr": record["pred_fg_psnr"],
            "v2_fg_psnr": other["pred_fg_psnr"],
            "v4_psnr": record["pred_psnr"],
            "v2_psnr": other["pred_psnr"],
            "v4_bg_frac_dev_gt12": record["pred_bg_frac_dev_gt12"],
            "v2_bg_frac_dev_gt12": other["pred_bg_frac_dev_gt12"],
            "panel": str(out_path),
        })
    by_view = {}
    for view in ("same_view", "cross_view"):
        rows = [r for r in comparison if r["view_type"] == view]
        if not rows:
            continue
        by_view[view] = {
            "n": len(rows),
            "coarse_fg_psnr": float(np.mean([r["coarse_fg_psnr"] for r in rows])),
            "v4_fg_psnr": float(np.mean([r["v4_fg_psnr"] for r in rows])),
            "v2_fg_psnr": float(np.mean([r["v2_fg_psnr"] for r in rows])),
            "v4_minus_v2": float(np.mean([r["v4_fg_psnr"] - r["v2_fg_psnr"] for r in rows])),
            "v4_minus_coarse": float(np.mean([r["v4_fg_psnr"] - r["coarse_fg_psnr"] for r in rows])),
            "v2_minus_coarse": float(np.mean([r["v2_fg_psnr"] - r["coarse_fg_psnr"] for r in rows])),
        }
    summary = {"v4_dir": str(args.v4_dir), "v2_dir": str(args.v2_dir),
               "by_view": by_view, "pairs": comparison}
    (args.out_dir / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = ["| pair | view | coarse FG | V4 FG | v2 FG | V4−v2 | V4−coarse | v2−coarse |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in comparison:
        lines.append(
            f"| {row['pair_id']} | {row['view_type']} | {row['coarse_fg_psnr']:.2f} | "
            f"{row['v4_fg_psnr']:.2f} (s{row['v4_strength']:.1f}) | "
            f"{row['v2_fg_psnr']:.2f} (s{row['v2_strength']:.1f}) | "
            f"{row['v4_fg_psnr'] - row['v2_fg_psnr']:+.2f} | "
            f"{row['v4_fg_psnr'] - row['coarse_fg_psnr']:+.2f} | "
            f"{row['v2_fg_psnr'] - row['coarse_fg_psnr']:+.2f} |")
    for view, stats in by_view.items():
        lines.append(f"| **{view} mean** | {view} | {stats['coarse_fg_psnr']:.2f} | "
                     f"{stats['v4_fg_psnr']:.2f} | {stats['v2_fg_psnr']:.2f} | "
                     f"{stats['v4_minus_v2']:+.2f} | {stats['v4_minus_coarse']:+.2f} | "
                     f"{stats['v2_minus_coarse']:+.2f} |")
    (args.out_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
