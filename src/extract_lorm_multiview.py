#!/usr/bin/env python3
"""Extract real multi-view LORM targets from HuGe100K orbit MP4s."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

WORK = Path("/mnt/d/yunfei/LiveCrowd")
OUT = WORK / "outputs/01_hugging_clip0"


def parse_views(value):
    return sorted({int(part) for part in value.split(",")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="run_m1a_data")
    parser.add_argument("--views", default="0,3,6,9,12,15,18,19,21,23")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    views = parse_views(args.views)
    if any(view < 0 or view >= 24 for view in views):
        raise ValueError("HuGe100K orbit views must be in 0..23")
    run = OUT / "runs" / args.run_name
    manifest_path = run / "manifest.jsonl"
    status_path = run / "multiview_status.json"
    if status_path.exists() and not args.force:
        print("already completed", run)
        return
    records = [json.loads(line) for line in open(manifest_path)]
    target_root = run / "multiview"
    target_root.mkdir(exist_ok=True)
    front_errors = []
    for record in records:
        index = record["index"]
        mp4 = Path(record["source"]).with_suffix(".mp4")
        cap = cv2.VideoCapture(str(mp4))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open {mp4}")
        frames = {}
        for view in views:
            cap.set(cv2.CAP_PROP_POS_FRAMES, view)
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"cannot read {mp4} view {view}")
            frames[view] = frame
        cap.release()
        directory = target_root / f"{index:06d}"
        directory.mkdir(exist_ok=True)
        target_paths = []
        for view, frame in frames.items():
            path = directory / f"view_{view:02d}.jpg"
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            target_paths.append(str(path.relative_to(run)))
        record["target_views"] = target_paths
        record["target_view_indices"] = views
        if 19 in frames and index < 128:
            front = cv2.imread(record["source"])
            reference = cv2.resize(frames[19], (front.shape[1], front.shape[0]))
            front_errors.append(float(np.abs(front.astype(np.float32) - reference.astype(np.float32)).mean()))
        if index % 200 == 0:
            print("sample", index, flush=True)

    with open(run / "manifest_multiview.jsonl", "w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    panel_records = [records[int(index)] for index in np.linspace(0, len(records) - 1, 4).astype(int)]
    panel_views = [0, 6, 12, 18, 19, 23]
    tile_w, tile_h, label_h, pad = 213, 298, 24, 4
    canvas = np.full((4 * (tile_h + label_h + pad) + pad, 6 * (tile_w + pad) + pad, 3), 25, np.uint8)
    for row, record in enumerate(panel_records):
        for column, view in enumerate(panel_views):
            path = run / "multiview" / f"{record['index']:06d}" / f"view_{view:02d}.jpg"
            image = cv2.imread(str(path))
            image = cv2.resize(image, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            x, y = pad + column * (tile_w + pad), pad + row * (tile_h + label_h + pad)
            cv2.rectangle(canvas, (x, y), (x + tile_w, y + label_h), (45, 45, 45), -1)
            cv2.putText(canvas, f"sample {record['index']:04d} | view {view:02d}", (x + 4, y + 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            canvas[y + label_h:y + label_h + tile_h, x:x + tile_w] = image
    cv2.imwrite(str(run / "panel_m1a_multiview.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 94])
    summary = dict(samples=len(records), views=views, targets_per_sample=len(views),
                   front19_mae_mean=float(np.mean(front_errors)) if front_errors else None,
                   front19_mae_max=float(np.max(front_errors)) if front_errors else None,
                   manifest=str(run / "manifest_multiview.jsonl"),
                   panel=str(run / "panel_m1a_multiview.jpg"))
    json.dump(summary, open(run / "multiview_summary.json", "w"), indent=1)
    json.dump({"step": "m1a_multiview_targets", "status": "completed",
               "completed_at": datetime.now(timezone.utc).isoformat(), "gate_passed": True,
               "summary": summary}, open(status_path, "w"), indent=1)
    print("saved", run, summary, flush=True)


if __name__ == "__main__":
    main()
