#!/usr/bin/env python3
"""Plan high-motion non-overlapping Harmony4D 21-frame windows for v4.

For every eligible training sequence, score all stride-40 windows by 3D keypoint
motion, then keep at most one window per sequence. For the kept window pick a
rotating quality camA and three 45-135 degree target cameras whose bounding
boxes stay fully inside the image for all 21 frames.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from prepare_egohumans_clip import parse_cameras, parse_images, pose_matrix  # noqa: E402

GRAY = 128
HIDDEN_SCENES = {"01_hugging", "06_sword3", "08_ballroom2"}
MIN_START, MARGIN_PX = 1, 12


def frame_list(seq):
    poses = seq / "processed_data/poses3d"
    if not poses.is_dir():
        return []
    return sorted(int(path.stem) for path in poses.glob("*.npy"))


def load_poses(seq, frames):
    tracks = {}
    for frame in frames:
        data = np.load(seq / f"processed_data/poses3d/{frame:05d}.npy", allow_pickle=True)
        data = data.item() if isinstance(data, np.ndarray) and data.shape == () else data
        if not isinstance(data, dict):
            continue
        for person, joints in data.items():
            joints = np.asarray(joints, np.float64)
            xyz = joints[:, :3] if joints.ndim == 2 and joints.shape[1] >= 3 else None
            if xyz is None:
                continue
            tracks.setdefault(person, {})[frame] = xyz
    return tracks


def motion_score(tracks, frames):
    scores = []
    for person, per_frame in tracks.items():
        for prev, cur in zip(frames, frames[1:]):
            if prev in per_frame and cur in per_frame:
                scores.append(float(np.linalg.norm(per_frame[cur] - per_frame[prev], axis=1).mean()))
    return float(np.median(scores)) if scores else 0.0


def bbox_at(seq, camera, frame):
    for sub in ("bbox", "bboxes"):
        path = seq / f"processed_data/{sub}/{camera}/{frame:05d}.npy"
        if path.exists():
            data = np.load(path, allow_pickle=True)
            data = data.item() if isinstance(data, np.ndarray) and data.shape == () else data
            boxes = {}
            if isinstance(data, dict):
                for name, box in data.items():
                    box = np.asarray(box, np.float64).reshape(-1)
                    if box.size >= 4:
                        boxes[str(name)] = box[:4]
            elif isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and "bbox" in item:
                        boxes[str(item.get("human_name", item.get("name")))] = \
                            np.asarray(item["bbox"], np.float64).reshape(-1)[:4]
            return boxes
    return {}


def camera_views(seq, cameras, records):
    rows = {}
    for record in records:
        camera = record["name"].split("/")[0]
        if not camera.startswith("cam") or camera in rows:
            continue
        w2c = pose_matrix(record)
        axis = w2c[2, :3]
        rows[camera] = {
            "axis": axis / max(np.linalg.norm(axis), 1e-9),
            "camera_id": record["camera_id"],
            "width": cameras[record["camera_id"]]["width"],
            "height": cameras[record["camera_id"]]["height"],
        }
    return rows


def window_visibility(seq, views, frames):
    stats = {}
    for camera, view in views.items():
        inside, areas = 0, []
        for frame in frames:
            boxes = bbox_at(seq, camera, frame)
            if not boxes:
                inside = -1
                break
            ok = True
            for box in boxes.values():
                x0, y0, x1, y1 = box
                if (x0 < MARGIN_PX or y0 < MARGIN_PX
                        or x1 > view["width"] - 1 - MARGIN_PX
                        or y1 > view["height"] - 1 - MARGIN_PX):
                    ok = False
                areas.append(max(x1 - x0, 0) * max(y1 - y0, 0))
            if not ok:
                inside = -1
                break
            inside += 1
        mean_area = float(np.mean(areas)) / (view["width"] * view["height"]) if areas else 0.0
        stats[camera] = {"full_frames": max(inside, 0), "n_frames": len(frames),
                         "area_ratio": mean_area,
                         "visible": inside == len(frames)}
    return stats


def choose_cameras(views, stats, rotate):
    visible = [camera for camera, st in stats.items() if st["visible"]]
    if len(visible) < 4:
        return None
    ranked = sorted(visible, key=lambda camera: (-stats[camera]["area_ratio"], camera))
    primary_candidates = ranked[:3]
    primary = primary_candidates[rotate % len(primary_candidates)]
    targets, best = [], None
    rest = [camera for camera in visible if camera != primary]
    for i in range(len(rest)):
        for j in range(i + 1, len(rest)):
            for k in range(j + 1, len(rest)):
                combo = (rest[i], rest[j], rest[k])
                angles = [angle_deg(views[primary]["axis"], views[c]["axis"]) for c in combo]
                if not all(45.0 <= a <= 135.0 for a in angles):
                    continue
                angles.sort()
                coverage = angles[1] - angles[0] + angles[2] - angles[1]
                score = (round(min(abs(a - 90.0) for a in angles), 3),
                         -round(coverage, 3), combo)
                if best is None or score < best[0]:
                    best = (score, combo, angles)
    if best is None:
        return None
    combo, angles = best[1], best[2]
    return {"camA": primary, **{f"cam{chr(ord('A') + n)}": combo[n - 1] for n in (1, 2, 3)}}, angles


def angle_deg(source, target):
    cosine = float(np.clip(np.dot(source, target), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path,
                        default=WORK / "outputs/liverefiner/v4_dataset_fg_roi/source_inventory.json")
    parser.add_argument("--output", type=Path,
                        default=WORK / "outputs/liverefiner/v4_dataset_fg_roi/plans/windows_train.jsonl")
    parser.add_argument("--stride", type=int, default=40)
    parser.add_argument("--windows", type=int, default=95)
    parser.add_argument("--per-sequence", type=int, default=1)
    parser.add_argument("--split", default="train")
    parser.add_argument("--sequences", default="",
                        help="comma separated '<scene>/<sequence>' filters")
    parser.add_argument("--allow-isolated", action="store_true")
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text())
    filters = {item.strip() for item in args.sequences.split(",") if item.strip()}
    sequences = [row for row in inventory["sequences"]
                 if row["split"] == args.split
                 and (args.allow_isolated or not row["isolated"])
                 and (not filters or f"{row['scene']}/{row['sequence']}" in filters)
                 and (row["eligible_21f"] or (args.allow_isolated and row["isolated"])) and row["has_smpl"] and row["calibrated"]]
    planned = []
    rotate_index = 0
    for row in sequences:
        seq = Path(row["path"])
        frame_counts = row.get("frames_per_camera") or {}
        counts = [count for camera, count in frame_counts.items() if camera.startswith("cam")]
        frames_available = min(counts) if counts else row.get("frames_max", 0)
        last_start = frames_available - 21
        if last_start < MIN_START:
            continue
        frames = frame_list(seq)
        if len(frames) < 21:
            continue
        tracks = load_poses(seq, frames)
        starts = list(range(MIN_START, last_start + 1, args.stride))
        scored = []
        for start in starts:
            span = [frame for frame in frames if start <= frame < start + 21]
            if len(span) < 21:
                continue
            scored.append((motion_score(tracks, span), start, span))
        if not scored:
            continue
        scored.sort(key=lambda item: item[0], reverse=True)
        cameras = parse_cameras(seq / "colmap/workplace/cameras.txt")
        records = parse_images(seq / "colmap/workplace/images.txt")
        views = camera_views(seq, cameras, records)
        kept = 0
        for motion, start, span in scored:
            if kept >= args.per_sequence:
                break
            stats = window_visibility(seq, views, span)
            choice = choose_cameras(views, stats, rotate=rotate_index)
            if choice is None:
                continue
            rotate_index += 1
            spec, angles = choice
            planned.append({
                "dataset": "harmony4d", "split": args.split,
                "scene": row["scene"], "sequence": row["sequence"],
                "source": str(seq), "start": start, "frames": 21,
                "motion": round(motion, 5),
                "cameras": spec, "angles_deg": [round(a, 2) for a in angles],
                "tag": f"harmony4d_{row['scene'].split('_', 1)[-1]}_"
                       f"{row['sequence'].split('_', 1)[0]}_{start:03d}",
            })
            kept += 1
    planned.sort(key=lambda item: item["motion"], reverse=True)
    planned = planned[:args.windows]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(item) + "\n" for item in planned))
    scenes = {}
    for item in planned:
        scenes[item["scene"]] = scenes.get(item["scene"], 0) + 1
    summary = {"windows": len(planned), "scenes": scenes,
               "motion_min": planned[-1]["motion"] if planned else None,
               "motion_max": planned[0]["motion"] if planned else None}
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
