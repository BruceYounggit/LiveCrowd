#!/usr/bin/env python3
"""Build strict single-image LORM samples from HuGe100K frontal images."""
import argparse
import glob
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

WORK = Path("/mnt/d/yunfei/LiveCrowd")
OUT = WORK / "outputs/01_hugging_clip0"
DATASET = Path("/mnt/d/Datasets/HuGe100K")


def foreground_mask(image):
    border = np.concatenate([image[:20].reshape(-1, 3), image[-20:].reshape(-1, 3),
                             image[:, :20].reshape(-1, 3), image[:, -20:].reshape(-1, 3)])
    background = np.median(border, axis=0)
    distance = np.linalg.norm(image.astype(np.float32) - background, axis=2)
    mask = (distance > 42).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        raise ValueError("foreground mask is empty")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = (labels == largest).astype(np.uint8)
    ys, xs = np.where(mask)
    return mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def fit_person(image, mask, canvas_w=840, canvas_h=504):
    scale = (canvas_h - 24) / image.shape[0]
    size = (max(1, round(image.shape[1] * scale)), canvas_h - 24)
    person = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    person_mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    canvas = np.full((canvas_h, canvas_w, 3), 255, np.uint8)
    canvas_mask = np.zeros((canvas_h, canvas_w), np.uint8)
    x = (canvas_w - size[0]) // 2
    y = 12
    canvas[y:y + size[1], x:x + size[0]] = person
    canvas_mask[y:y + size[1], x:x + size[0]] = person_mask
    return canvas, canvas_mask


def transformed_mask(mask, rng):
    scale = float(rng.uniform(0.55, 1.25))
    height = max(40, int(mask.shape[0] * scale))
    width = max(20, int(mask.shape[1] * scale))
    resized = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    angle = float(rng.uniform(-25, 25))
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w = int(height * sin + width * cos) + 4
    new_h = int(height * cos + width * sin) + 4
    matrix[0, 2] += new_w / 2 - width / 2
    matrix[1, 2] += new_h / 2 - height / 2
    return cv2.warpAffine(resized, matrix, (new_w, new_h), flags=cv2.INTER_NEAREST)


def fill_random_components(clean, occlusion_mask, rng):
    count, labels = cv2.connectedComponents((occlusion_mask > 0).astype(np.uint8))
    occluded = clean.copy()
    for label in range(1, count):
        occluded[labels == label] = rng.integers(0, 256, size=3).astype(np.uint8)
    return occluded


def make_occlusion(clean, target_mask, donor_mask, rng):
    desired = float(rng.uniform(0.10, 0.70))
    best = None
    for _ in range(40):
        cutout = transformed_mask(donor_mask, rng)
        center_x = int(rng.integers(300, 540))
        center_y = int(rng.integers(90, 390))
        x = center_x - cutout.shape[1] // 2
        y = center_y - cutout.shape[0] // 2
        placed = np.zeros_like(target_mask)
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(840, x + cutout.shape[1]), min(504, y + cutout.shape[0])
        if x1 <= x0 or y1 <= y0:
            continue
        placed[y0:y1, x0:x1] = cutout[y0 - y:y1 - y, x0 - x:x1 - x]
        overlap = float(np.logical_and(placed > 0, target_mask > 0).sum() / max((target_mask > 0).sum(), 1))
        score = abs(overlap - desired)
        if best is None or score < best[0]:
            best = (score, placed, overlap)
    if best is None or best[2] < 0.05:
        cutout = transformed_mask(donor_mask, rng)
        placed = np.zeros_like(target_mask)
        h, w = cutout.shape
        y, x = max(0, 252 - h // 2), max(0, 420 - w // 2)
        placed[y:min(504, y + h), x:min(840, x + w)] = cutout[:min(504 - y, h), :min(840 - x, w)]
        overlap = float(np.logical_and(placed > 0, target_mask > 0).sum() / max((target_mask > 0).sum(), 1))
    else:
        _, placed, overlap = best
    occluded = fill_random_components(clean, placed, rng)
    return occluded, placed, overlap


def panel(run, records):
    indices = np.linspace(0, len(records) - 1, 8).astype(int)
    tile_w, tile_h, label_h = 210, 126, 24
    canvas = np.full((2 * (tile_h + label_h + 4) + 4, 8 * (tile_w + 4) + 4, 3), 25, np.uint8)
    for column, index in enumerate(indices):
        record = records[int(index)]
        for row, key in enumerate(("clean", "occluded")):
            image = cv2.imread(str(run / record[key]))
            image = cv2.resize(image, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            x, y = 4 + column * (tile_w + 4), 4 + row * (tile_h + label_h + 4)
            cv2.rectangle(canvas, (x, y), (x + tile_w, y + label_h), (45, 45, 45), -1)
            cv2.putText(canvas, f"{key} | occ {record['occlusion_ratio']:.2f}", (x + 4, y + 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            canvas[y + label_h:y + label_h + tile_h, x:x + tile_w] = image
    cv2.imwrite(str(run / "panel_m1a_data.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 94])


def refresh_occlusions(run, records, seed):
    for record in records:
        index = int(record["index"])
        clean = cv2.imread(str(run / record["clean"]))
        mask = cv2.imread(str(run / record["occlusion_mask"]), cv2.IMREAD_GRAYSCALE)
        if clean is None or mask is None:
            raise FileNotFoundError(record)
        rng = np.random.default_rng(seed + index)
        occluded = fill_random_components(clean, mask, rng)
        cv2.imwrite(str(run / record["occluded"]), occluded, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if index % 200 == 0:
            print("refreshed", index, flush=True)
    panel(run, records)
    summary_path = run / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"samples": len(records)}
    summary.update({"occlusion_fill": "random_per_component", "occlusion_refresh_seed": seed,
                    "occlusion_refreshed_at": datetime.now(timezone.utc).isoformat()})
    json.dump(summary, open(summary_path, "w"), indent=1)
    json.dump({"step": run.name, "status": "completed", "gate_passed": True,
               "completed_at": datetime.now(timezone.utc).isoformat(), "summary": summary,
               "artifacts": ["manifest.jsonl", "summary.json", "panel_m1a_data.jpg"]},
              open(run / "status.json", "w"), indent=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="run_m1a_data")
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--refresh-occluded", action="store_true")
    parser.add_argument("--exclude-manifest")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    run = OUT / "runs" / args.run_name
    run.mkdir(parents=True, exist_ok=True)
    (run / "logs").mkdir(exist_ok=True)
    if args.refresh_occluded:
        records = [json.loads(line) for line in open(run / "manifest.jsonl")]
        refresh_occlusions(run, records, args.seed)
        return
    status_path = run / "status.json"
    if (run / "manifest.jsonl").exists() and status_path.exists() and not args.force:
        print("already completed", run)
        return

    sources = sorted(glob.glob(str(DATASET / "flux_batch*" / "images*" / "videos" / "*.jpg")))
    forbidden = [path for path in sources if "01_hugging" in path]
    excluded = set()
    if args.exclude_manifest:
        excluded = {json.loads(line)["source"] for line in open(args.exclude_manifest)}
        sources = [path for path in sources if path not in excluded]
    if forbidden:
        raise RuntimeError("held-out source found in HuGe100K list")
    if len(sources) < args.samples:
        raise ValueError(f"only {len(sources)} sources")
    selected_indices = rng.choice(len(sources), size=args.samples, replace=False)
    selected = [sources[int(index)] for index in selected_indices]
    records = []
    for index, source in enumerate(selected):
        stem = f"{index:06d}"
        paths = {key: run / f"{prefix}_{stem}.{suffix}" for key, prefix, suffix in (
            ("clean", "clean", "jpg"), ("occluded", "occluded", "jpg"),
            ("target_mask", "target_mask", "png"), ("occlusion_mask", "occlusion_mask", "png"))}
        if all(path.exists() for path in paths.values()):
            target_mask = cv2.imread(str(paths["target_mask"]), cv2.IMREAD_GRAYSCALE)
            occlusion_mask = cv2.imread(str(paths["occlusion_mask"]), cv2.IMREAD_GRAYSCALE)
            ratio = float(np.logical_and(target_mask > 0, occlusion_mask > 0).sum() /
                          max((target_mask > 0).sum(), 1))
            donor_source = None
        else:
            image = cv2.imread(source)
            if image is None:
                raise FileNotFoundError(source)
            clean, target_mask = fit_person(image, foreground_mask(image))
            cv2.imwrite(str(paths["clean"]), clean, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(paths["target_mask"]), target_mask * 255)
            candidates = [donor for donor in range(index) if (run / f"target_mask_{donor:06d}.png").exists()]
            if not candidates:
                candidates = [index]
            sample_rng = np.random.default_rng(args.seed + index)
            donor = int(sample_rng.choice(candidates))
            donor_mask = cv2.imread(str(run / f"target_mask_{donor:06d}.png"), cv2.IMREAD_GRAYSCALE)
            occluded, occlusion_mask, ratio = make_occlusion(clean, target_mask, donor_mask, sample_rng)
            cv2.imwrite(str(paths["occluded"]), occluded, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(paths["occlusion_mask"]), occlusion_mask * 255)
            donor_source = selected[donor]
        records.append(dict(index=index, source=source, donor_source=donor_source,
                            clean=paths["clean"].name, occluded=paths["occluded"].name,
                            target_mask=paths["target_mask"].name, occlusion_mask=paths["occlusion_mask"].name,
                            occlusion_ratio=ratio, source_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest()))
        if index % 200 == 0:
            print("sample", index, flush=True)

    with open(run / "manifest.jsonl", "w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    panel(run, records)
    ratios = np.asarray([record["occlusion_ratio"] for record in records])
    summary = dict(samples=len(records), seed=args.seed, source_pool=len(sources),
                   occlusion_ratio_mean=float(ratios.mean()), occlusion_ratio_min=float(ratios.min()),
                   occlusion_ratio_max=float(ratios.max()), held_out_sources_used=0,
                   harmony4d_sources_used=0, excluded_training_sources=len(excluded),
                   resolution=[840, 504], occlusion_fill="random_per_component",
                   manifest=str(run / "manifest.jsonl"), panel=str(run / "panel_m1a_data.jpg"))
    json.dump(summary, open(run / "summary.json", "w"), indent=1)
    json.dump({"step": args.run_name, "status": "completed", "gate_passed": True,
               "completed_at": datetime.now(timezone.utc).isoformat(), "summary": summary,
               "artifacts": ["manifest.jsonl", "summary.json", "panel_m1a_data.jpg"]},
              open(status_path, "w"), indent=1)
    print("saved", run, summary, flush=True)


if __name__ == "__main__":
    main()
