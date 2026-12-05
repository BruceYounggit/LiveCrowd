import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def frames(directory):
    paths = sorted(Path(directory).glob("*.png"))
    if not paths:
        raise FileNotFoundError(directory)
    return paths


def load(path):
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def masks(directory, size):
    paths = sorted(Path(directory).glob("*_union.png"))
    if not paths:
        raise FileNotFoundError(directory)
    result = []
    for path in paths:
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask.shape != size:
            mask = cv2.resize(mask, (size[1], size[0]), interpolation=cv2.INTER_NEAREST)
        result.append(mask > 127)
    return result


def sharpness(image, mask):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F)[mask].var())


def brightness(image, mask):
    return float(image[mask].mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    rows = []
    for record in records:
        pred_paths = frames(args.output_root / record["pair_id"] / "pred_rgb")
        coarse_paths = frames(record["coarse_rgb_dir"])
        gt_paths = frames(record["gt_rgb_dir"])
        if not (len(pred_paths) == len(coarse_paths) == len(gt_paths)):
            raise AssertionError(f'{record["pair_id"]}: frame counts differ')
        mask_list = masks(record["fg_mask_dir"], load(pred_paths[0]).shape[:2])
        if len(mask_list) != len(pred_paths):
            raise AssertionError(f'{record["pair_id"]}: mask count differs')
        stats = {"pred": [], "coarse": [], "gt": []}
        lights = {"pred": [], "coarse": [], "gt": []}
        for pred_path, coarse_path, gt_path, mask in zip(pred_paths, coarse_paths, gt_paths, mask_list):
            for key, path in (("pred", pred_path), ("coarse", coarse_path), ("gt", gt_path)):
                image = load(path)
                stats[key].append(sharpness(image, mask))
                lights[key].append(brightness(image, mask))
        row = {"pair_id": record["pair_id"], "view_type": record["view_type"],
               "frames": len(pred_paths)}
        for key in ("pred", "coarse", "gt"):
            row[f"{key}_sharpness"] = float(np.mean(stats[key]))
            row[f"{key}_fg_brightness"] = float(np.mean(lights[key]))
        row["pred_over_coarse"] = row["pred_sharpness"] / row["coarse_sharpness"]
        row["pred_over_gt"] = row["pred_sharpness"] / row["gt_sharpness"]
        rows.append(row)
        print(f'{record["pair_id"]:28s} {record["view_type"]:10s} sharp pred/coarse/gt '
              f'{row["pred_sharpness"]:7.1f}/{row["coarse_sharpness"]:7.1f}/{row["gt_sharpness"]:7.1f} '
              f'ratio {row["pred_over_coarse"]:.3f}', flush=True)
    summary = {}
    for view_type in ("same_view", "cross_view"):
        selected = [row for row in rows if row["view_type"] == view_type]
        if selected:
            summary[view_type] = {
                key: float(np.mean([row[key] for row in selected]))
                for key in ("pred_sharpness", "coarse_sharpness", "gt_sharpness",
                            "pred_over_coarse", "pred_over_gt")
            }
    args.json.write_text(json.dumps({"pairs": rows, "summary": summary}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
