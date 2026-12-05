#!/usr/bin/env python3
"""Round 50 Step 1 inventory for the V4 FG-ROI dataset.

Scans local Harmony4D (train + test, isolated scenes excluded) and the local
THuman2.1 Y-up pool, then writes source_inventory.json plus a short markdown
summary under outputs/liverefiner/v4_dataset_fg_roi/.
"""
import json
import os
import shutil
import time
from pathlib import Path

WORK = Path("/mnt/d/yunfei/LiveCrowd")
HARMONY = Path("/mnt/d/Datasets/Harmony4D")
THUMAN_MODEL = Path("/mnt/d/Datasets/THuman2.1/model")
THUMAN_SMPLX = Path("/mnt/d/Datasets/THuman2.1_smplx/extract/smplx")
THUMAN_SPLIT = WORK / "outputs/thuman21_refiner/split_manifest.json"
OLD_V4 = WORK / "outputs/liverefiner/v4_dataset"
OLD_DYNAMIC = WORK / "outputs/liverefiner/dynamic"
OUTPUT = WORK / "outputs/liverefiner/v4_dataset_fg_roi"

HARMONY_ISOLATED = {"01_hugging", "08_ballroom2", "06_sword3"}
THUMAN_YUP_MAX = 525


def disk():
    usage = shutil.disk_usage("/mnt/d")
    return {"mount": "/mnt/d", "total_gb": round(usage.total / 1e9, 1),
            "used_gb": round(usage.used / 1e9, 1),
            "free_gb": round(usage.free / 1e9, 1),
            "used_pct": round(100.0 * usage.used / usage.total, 1)}


def camera_count(cameras_txt):
    if not cameras_txt.exists():
        return 0
    for line in cameras_txt.read_text(errors="ignore").splitlines():
        if line.startswith("# Number of cameras:"):
            return int(line.rsplit(":", 1)[1].strip())
    return 0


def exo_frame_stats(sequence):
    counts = {}
    exo = sequence / "exo"
    if not exo.exists():
        return counts
    for cam in sorted(exo.iterdir()):
        images = cam / "images"
        if images.is_dir():
            counts[cam.name] = sum(1 for entry in os.scandir(images)
                                   if entry.is_file() and entry.name.lower().endswith(
                                       (".png", ".jpg", ".jpeg")))
    return counts


def harmony_sequences():
    rows = []
    for split in ("train", "test"):
        root = HARMONY / split
        if not root.exists():
            continue
        for scene in sorted(root.iterdir()):
            if not scene.is_dir():
                continue
            for sequence in sorted(scene.iterdir()):
                if not sequence.is_dir():
                    continue
                colmap = sequence / "colmap/workplace"
                cameras = colmap / "cameras.txt"
                row = {
                    "split": split, "scene": scene.name, "sequence": sequence.name,
                    "path": str(sequence),
                    "isolated": scene.name in HARMONY_ISOLATED,
                    "n_cameras": camera_count(cameras),
                    "has_smpl": (sequence / "processed_data/smpl").exists(),
                    "has_ego": (sequence / "ego").exists(),
                    "calibrated": all((colmap / name).exists() for name in
                                      ("cameras.txt", "images.txt", "points3D.txt")),
                }
                frames = exo_frame_stats(sequence)
                row["exo_cameras_with_images"] = len(frames)
                row["frames_max"] = max(frames.values()) if frames else 0
                row["frames_min"] = min(frames.values()) if frames else 0
                row["frames_per_camera"] = frames
                row["eligible_21f"] = bool(
                    not row["isolated"] and row["calibrated"] and row["has_smpl"]
                    and row["exo_cameras_with_images"] >= 4 and row["frames_min"] >= 21)
                row["eligible_62f"] = row["eligible_21f"] and row["frames_min"] >= 62
                rows.append(row)
    return rows


def prior_harmony_usage():
    used = {}
    for manifest in sorted((OLD_V4 / "pair_manifests").glob("dyn_*.jsonl")):
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            used.setdefault(record.get("source_clip", ""), []).append(
                record.get("pair_id", manifest.stem))
    clips = {}
    if OLD_DYNAMIC.exists():
        for clip in sorted(OLD_DYNAMIC.iterdir()):
            if clip.is_dir() and (clip / "gt/cameras.json").exists():
                clips[clip.name] = str(clip)
    return {"old_pair_manifests": len(list((OLD_V4 / "pair_manifests").glob("dyn_*.jsonl"))),
            "old_complete_clips": len(clips), "old_clip_dirs": clips,
            "old_manifest_source_clips": sorted(used)}


def thuman_pool():
    split = json.loads(THUMAN_SPLIT.read_text())
    held_out = sorted(split["val"])
    ids = sorted((path.name for path in THUMAN_MODEL.iterdir()
                  if path.is_dir() and path.name.isdigit()))
    yup = [sid for sid in ids if int(sid) <= THUMAN_YUP_MAX]
    missing = []
    for sid in yup:
        need = [THUMAN_MODEL / sid / f"{sid}.obj",
                THUMAN_MODEL / sid / "material0.jpeg",
                THUMAN_SMPLX / sid / "smplx_param.pkl",
                THUMAN_SMPLX / sid / "mesh_smplx.obj"]
        absent = [str(path) for path in need if not path.exists()]
        if absent:
            missing.append({"subject": sid, "missing": absent})
    usable = [sid for sid in yup if sid not in set(held_out)]
    return {"model_root": str(THUMAN_MODEL), "smplx_root": str(THUMAN_SMPLX),
            "numeric_subjects": len(ids), "yup_pool": len(yup),
            "yup_min": yup[0] if yup else None, "yup_max": yup[-1] if yup else None,
            "held_out_val": held_out, "usable_after_val": len(usable),
            "missing_assets": missing, "split_manifest": str(THUMAN_SPLIT)}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = harmony_sequences()
    eligible = [row for row in rows if row["eligible_21f"]]
    per_scene = {}
    per_split = {}
    for row in rows:
        key = f"{row['split']}/{row['scene']}"
        entry = per_scene.setdefault(key, {"sequences": 0, "eligible": 0,
                                           "frames_max": 0})
        entry["sequences"] += 1
        entry["eligible"] += int(row["eligible_21f"])
        entry["frames_max"] = max(entry["frames_max"], row["frames_max"])
        split_entry = per_split.setdefault(row["split"], {"sequences": 0, "eligible": 0})
        split_entry["sequences"] += 1
        split_entry["eligible"] += int(row["eligible_21f"])
    summary = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "disk": disk(),
        "harmony4d": {
            "root": str(HARMONY), "isolated_scenes": sorted(HARMONY_ISOLATED),
            "sequences_scanned": len(rows),
            "eligible_21f": len(eligible),
            "eligible_62f": sum(row["eligible_62f"] for row in rows),
            "eligible_102f": sum(row["eligible_21f"] and row["frames_min"] >= 102
                                 for row in rows),
            "eligible_142f": sum(row["eligible_21f"] and row["frames_min"] >= 142
                                 for row in rows),
            "per_split": per_split, "per_scene": per_scene,
            "max_windows_stride40": {row["path"]: max(0, (row["frames_min"] - 21) // 40 + 1)
                                     for row in eligible},
            "prior_usage": prior_harmony_usage(),
        },
        "thuman21": thuman_pool(),
        "sequences": rows,
    }
    path = OUTPUT / "source_inventory.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    totals = summary["harmony4d"]
    windows = sum(totals["max_windows_stride40"].values())
    lines = [
        "# V4 FG-ROI dataset inventory",
        "",
        f"Generated: {summary['generated']}",
        "",
        "## Disk",
        f"- {summary['disk']['mount']}: {summary['disk']['free_gb']} GB free "
        f"of {summary['disk']['total_gb']} GB ({summary['disk']['used_pct']}% used)",
        "",
        "## Harmony4D",
        f"- Scanned sequences (train + test): {totals['sequences_scanned']}",
        f"- Eligible 21-frame sequences: {totals['eligible_21f']} "
        f"(>=62f: {totals['eligible_62f']}, >=102f: {totals['eligible_102f']}, "
        f">=142f: {totals['eligible_142f']})",
        f"- Max non-overlapping 21-frame windows at stride 40: {windows}",
        f"- Isolated scenes: {', '.join(totals['isolated_scenes'])}",
        f"- Prior complete dynamic clips: {totals['prior_usage']['old_complete_clips']}",
        "",
        "| Split/Scene | Sequences | Eligible | Max frames |",
        "|---|---:|---:|---:|",
    ]
    for key in sorted(totals["per_scene"]):
        entry = totals["per_scene"][key]
        lines.append(f"| {key} | {entry['sequences']} | {entry['eligible']} | "
                     f"{entry['frames_max']} |")
    thuman = summary["thuman21"]
    lines += [
        "",
        "## THuman2.1",
        f"- Y-up pool {thuman['yup_min']}-{thuman['yup_max']}: {thuman['yup_pool']} subjects",
        f"- Held-out val: {', '.join(thuman['held_out_val'])}",
        f"- Usable after val: {thuman['usable_after_val']}",
        f"- Missing assets: {len(thuman['missing_assets'])}",
        "",
    ]
    (OUTPUT / "source_inventory.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"json": str(path), "eligible": totals["eligible_21f"],
                      "windows": windows, "free_gb": summary["disk"]["free_gb"],
                      "thuman_usable": thuman["usable_after_val"]}, indent=2))


if __name__ == "__main__":
    main()
