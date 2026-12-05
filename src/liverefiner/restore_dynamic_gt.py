#!/usr/bin/env python3
"""Restore pruned gt/{tag}/{frame:05d}.png for dynamic clips.

prune_cached() removed the rectified GT frames but kept gt/cameras.json, which
still carries K_fisheye, dist, K_out, out_size and the source_frame list. That is
everything prepare_dynamic_clip.py used to rectify the raw exo frames, so the GT
can be regenerated without re-running the reconstruction pipeline.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def restore_clip(clip, dataset_root, dry_run=False):
    payload = json.loads((clip / "gt/cameras.json").read_text())
    scene = payload["scene"]
    source = Path(dataset_root) / scene
    cams = payload["cams"]
    written, missing = 0, []
    for tag, camera in cams.items():
        K = np.asarray(camera["K_fisheye"], np.float64)
        D = np.asarray(camera["dist"], np.float64).reshape(4, 1)
        K_out = np.asarray(camera["K_out"], np.float64)
        width, height = camera["out_size"]
        map_x, map_y = cv2.fisheye.initUndistortRectifyMap(
            K, D, np.eye(3), K_out, (width, height), cv2.CV_32FC1)
        destination = clip / "gt" / tag
        if not dry_run:
            destination.mkdir(parents=True, exist_ok=True)
        for index, source_frame in enumerate(camera["source_frame"]):
            image_path = source / f"exo/{camera['source_cam']}/images/{source_frame:05d}.jpg"
            image = cv2.imread(str(image_path))
            if image is None:
                missing.append(str(image_path))
                continue
            if dry_run:
                written += 1
                continue
            rectified = cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            cv2.imwrite(str(destination / f"{index:05d}.png"), rectified)
            written += 1
    return {"clip": clip.name, "scene": scene, "written": written, "missing": missing}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip", type=Path, action="append", default=None)
    parser.add_argument("--clip-list", type=Path, default=None)
    parser.add_argument("--dataset-root", type=Path, default=Path("/mnt/d/Datasets"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    clips = list(args.clip or [])
    if args.clip_list:
        clips += [Path(line.strip()) for line in
                  args.clip_list.read_text().splitlines() if line.strip()]
    results = [restore_clip(clip.resolve(), args.dataset_root, args.dry_run) for clip in clips]
    print(json.dumps({"clips": len(results),
                      "written": sum(r["written"] for r in results),
                      "missing": sum(len(r["missing"]) for r in results),
                      "failed": [r for r in results if r["missing"]]}, indent=2))


if __name__ == "__main__":
    main()
