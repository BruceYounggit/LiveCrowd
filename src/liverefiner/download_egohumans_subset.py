#!/usr/bin/env python3
"""Resumably download EgoHumans training archives and strip ego/Aria raw media.

Blacklisted or non-whitelisted scenes are rejected before any remote request.
The default workflow is one sequence at a time:
download -> verify archive -> list hierarchy -> extract without ego -> validate
exo/calibration/SMPL-X/bboxes -> delete the source archive.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path("/mnt/d/Datasets/EgoHumans")
WORK = Path("/mnt/d/yunfei/LiveCrowd")
DRIVE_REMOTE = "grive"
DRIVE_ROOT_FOLDER_ID = "1JD963urzuzV_R_6FOVOtlx8UupwUuknR"
ALLOWED_SCENES = {"04_basketball", "05_volleyball"}
FORBIDDEN_SCENES = {
    "01_tagging", "02_lego", "02_legoassemble", "03_fencing",
}
SEQUENCE_RE = re.compile(r"^(\d{3})_(.+)\.tar\.gz$")
MIN_FREE_PER_COMPRESSED_BYTE = 3.0
RESERVE_BYTES = 8 * 1024 ** 3


def run(command, *, check=True, log=None, text_output=False):
    printable = [str(item) for item in command]
    if log:
        log.write(json.dumps({"command": printable}) + "\n")
        log.flush()
    if text_output:
        return subprocess.run(printable, check=check, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return subprocess.run(printable, check=check, stdout=log, stderr=subprocess.STDOUT)


def request_scene(scene):
    if scene in FORBIDDEN_SCENES:
        raise PermissionError(f"scene is permanently excluded: {scene}")
    if scene not in ALLOWED_SCENES:
        raise PermissionError(f"scene is not in the incremental training whitelist: {scene}")


def local_sequence_dir(scene, sequence):
    request_scene(scene)
    if "_" not in scene:
        raise ValueError(f"scene name must be NN_activity: {scene}")
    activity = scene.split("_", 1)[1]
    return (ROOT / scene /
            "media/rawalk/disk1/rawalk/datasets/ego_exo/camera_ready" /
            scene / f"{sequence}_{activity}")


def count_exo_frames(sequence_dir):
    counts = {}
    for camera in sorted((sequence_dir / "exo").glob("cam*")):
        images = camera / "images"
        if images.is_dir():
            counts[camera.name] = sum(1 for _ in images.glob("*.jpg"))
    return counts


def local_sequence_ready(scene, sequence):
    sequence_dir = local_sequence_dir(scene, sequence)
    workplace = sequence_dir / "colmap/workplace"
    smpl_dir = sequence_dir / "processed_data/smpl"
    calibration_ok = all((workplace / name).is_file() for name in
                         ("cameras.txt", "images.txt", "colmap_from_aria_transforms.pkl"))
    frame_counts = count_exo_frames(sequence_dir)
    return (sequence_dir.is_dir() and calibration_ok and
            smpl_dir.is_dir() and len(list(smpl_dir.glob("*.npy"))) >= 62 and
            (sequence_dir / "processed_data/bboxes").is_dir() and
            sum(1 for count in frame_counts.values() if count >= 62) >= 3), {
                "sequence_dir": str(sequence_dir),
                "calibration_ok": calibration_ok,
                "exo_camera_frame_counts": frame_counts,
            }


def remote_archives(scene):
    request_scene(scene)
    result = run([
        "rclone", "lsjson", f"{DRIVE_REMOTE}:{scene}",
        "--drive-root-folder-id", DRIVE_ROOT_FOLDER_ID,
    ], check=True, text_output=True)
    try:
        entries = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"invalid rclone JSON for {scene}: {error}") from error
    archives = []
    for entry in entries:
        name = entry.get("Name", "")
        match = SEQUENCE_RE.fullmatch(name)
        if not entry.get("IsDir") and match:
            archives.append({
                "scene": scene,
                "sequence": match.group(1),
                "name": name,
                "size": int(entry.get("Size", 0)),
                "remote_dir": f"{DRIVE_REMOTE}:{scene}",
                "remote": f"{DRIVE_REMOTE}:{scene}/{name}",
                "local_sequence_dir": str(local_sequence_dir(scene, match.group(1))),
            })
    return sorted(archives, key=lambda item: (item["size"], item["name"]))


def parse_target_specs(values):
    targets = []
    for value in values:
        if ":" not in value:
            raise ValueError(f"target must be scene:sequence, got {value}")
        scene, sequence = value.split(":", 1)
        request_scene(scene)
        if not re.fullmatch(r"\d{3}", sequence):
            raise ValueError(f"sequence must be three digits, got {sequence}")
        targets.append({"scene": scene, "sequence": sequence})
    if not targets:
        raise ValueError("--targets was given without values")
    return targets


def choose_remote(archives, skip_local, max_size_gib):
    chosen = []
    for archive in archives:
        if max_size_gib and archive["size"] > max_size_gib * 1024 ** 3:
            continue
        ready, _ = local_sequence_ready(archive["scene"], archive["sequence"])
        if ready and skip_local:
            continue
        chosen.append(archive)
    return chosen


def select_by_size(scene_groups, total, per_scene):
    pending = {scene: list(entries) for scene, entries in scene_groups.items()}
    chosen = []
    while len(chosen) < total:
        added = False
        for scene, entries in pending.items():
            if per_scene and sum(item["scene"] == scene for item in chosen) >= per_scene:
                continue
            if entries:
                chosen.append(entries.pop(0))
                added = True
                if len(chosen) >= total:
                    break
        if not added:
            break
    return sorted(chosen, key=lambda item: (item["scene"], item["sequence"]))


def ensure_disk_room(archive_size, destination):
    usage = shutil.disk_usage(destination)
    required = int(archive_size * MIN_FREE_PER_COMPRESSED_BYTE + RESERVE_BYTES)
    if usage.free < required:
        raise OSError(
            f"insufficient free space: have {usage.free / 1024**3:.1f} GiB, "
            f"reserved estimate {required / 1024**3:.1f} GiB")


def download_archive(archive, temp_dir, log, log_path):
    temp_dir.mkdir(parents=True, exist_ok=True)
    local = temp_dir / archive["name"]
    if local.exists() and local.stat().st_size == archive["size"]:
        print(f"[download] existing verified archive: {local}", flush=True)
        return local
    ensure_disk_room(archive["size"], temp_dir)
    command = [
        "rclone", "copy", archive["remote_dir"], temp_dir,
        "--include", archive["name"],
        "--drive-root-folder-id", DRIVE_ROOT_FOLDER_ID,
        "--size-only",
        "--transfers", "4",
        "--checkers", "16",
        "--retries", "10",
        "--low-level-retries", "30",
        "--timeout", "300s",
        "--contimeout", "60s",
        "--retries-sleep", "10s",
        "--multi-thread-streams", "4",
        "-P",
    ]
    print(f"[download] {archive['remote']} -> {local} "
          f"({archive['size'] / 1024**3:.2f} GiB)", flush=True)
    try:
        run(command, log=log)
    except subprocess.CalledProcessError as error:
        if log_path and "downloadQuotaExceeded" in log_path.read_text(errors="ignore"):
            raise RuntimeError(
                "Google Drive file download quota exceeded; stop this batch until reset") from error
        raise
    if not local.is_file() or local.stat().st_size != archive["size"]:
        raise RuntimeError(f"download size mismatch for {archive['name']}")
    return local


def tar_members(path):
    result = run(["tar", "-tzf", path], check=True, text_output=True)
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def detect_extract_base(members, scene, sequence):
    marker = f"{local_sequence_dir(scene, sequence).name}/"
    expected = local_sequence_dir(scene, sequence)
    bases = set()
    for member in members:
        normalized = member.lstrip("./")
        index = normalized.find(marker)
        if index < 0:
            continue
        archive_path = Path(normalized[:index + len(marker) - 1])
        if expected.as_posix().endswith("/" + archive_path.as_posix()):
            removable = len(archive_path.parts)
            base_parts = expected.parts[:-removable]
            bases.add(Path(*base_parts))
    if len(bases) != 1:
        raise RuntimeError(f"cannot infer one archive base for {scene}/{sequence}; bases={bases}")
    return next(iter(bases))


def is_excluded(member):
    parts = Path(member.lstrip("./")).parts
    if not parts:
        return False
    for name in parts:
        lowered = name.lower()
        if lowered == "ego" or lowered.startswith("aria0") or lowered in {"aria", "recordings"}:
            return True
    return False


def extract_archive(archive_path, base, log):
    base.mkdir(parents=True, exist_ok=True)
    command = [
        "tar", "-xzf", archive_path, "-C", base,
        "--exclude=ego", "--exclude=ego/*",
        "--exclude=*/ego", "--exclude=*/ego/*",
        "--exclude=aria", "--exclude=aria/*",
        "--exclude=*/aria", "--exclude=*/aria/*",
        "--exclude=Aria", "--exclude=Aria/*",
        "--exclude=*/Aria", "--exclude=*/Aria/*",
        "--exclude=*/recordings", "--exclude=*/recordings/*",
    ]
    print(f"[extract] stripping ego/Aria raw media into {base}", flush=True)
    run(command, log=log)


def validate_sequence(scene, sequence, required_window_starts=(1, 41)):
    ready, details = local_sequence_ready(scene, sequence)
    sequence_dir = Path(details["sequence_dir"])
    if not ready:
        return False, details
    smpl_dir = sequence_dir / "processed_data/smpl"
    missing_smpl = [start for start in required_window_starts
                    if not (smpl_dir / f"{start:05d}.npy").is_file()]
    missing_exo = []
    for start in required_window_starts:
        for camera, frame_count in details["exo_camera_frame_counts"].items():
            if not (sequence_dir / f"exo/{camera}/images/{start:05d}.jpg").is_file():
                missing_exo.append({"start": start, "camera": camera})
                break
    bbox_cameras = sum(1 for path in (sequence_dir / "processed_data/bboxes").glob("cam*")
                       if (path / "rgb").is_dir())
    details.update({
        "missing_smpl_window_starts": missing_smpl,
        "missing_exo_window_starts": missing_exo,
        "bbox_rgb_camera_count": bbox_cameras,
    })
    return not missing_smpl and not missing_exo and bbox_cameras >= 3, details


def process_one(archive, temp_dir, log_dir, keep_archive, validate_only):
    scene = archive["scene"]
    sequence = archive["sequence"]
    request_scene(scene)
    ready, details = local_sequence_ready(scene, sequence)
    if ready:
        return {"status": "skipped_local", "scene": scene, "sequence": sequence,
                **details}
    if validate_only:
        return {"status": "missing_local", "scene": scene, "sequence": sequence,
                **details}
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{scene}_{sequence}.log"
    with log_path.open("a", encoding="utf-8") as log:
        archive_path = download_archive(archive, temp_dir, log, log_path)
        sequence_dir_name = local_sequence_dir(scene, sequence).name
        members = tar_members(archive_path)
        sequence_members = [m for m in members if f"{sequence_dir_name}/" in m]
        if not sequence_members:
            raise RuntimeError(f"archive does not contain {sequence_dir_name}")
        base = detect_extract_base(members, scene, sequence)
        kept = [m for m in sequence_members if not is_excluded(m)]
        dropped = len(sequence_members) - len(kept)
        log.write(json.dumps({
            "members": len(members), "sequence_members": len(sequence_members),
            "kept_members": len(kept), "dropped_ego_or_aria_members": dropped,
            "extract_base": str(base),
        }) + "\n")
        print(f"[tar] members={len(members)} sequence={len(sequence_members)} "
              f"strip_ego_aria={dropped} base={base}", flush=True)
        if not kept:
            raise RuntimeError("exclusion rules would remove every required file")
        extract_archive(archive_path, base, log)

    valid, validation = validate_sequence(scene, sequence)
    result = {
        "status": "completed" if valid else "extracted_invalid",
        "scene": scene,
        "sequence": sequence,
        "archive_bytes": archive["size"],
        "archive_GiB": archive["size"] / 1024 ** 3,
        "strip_ego_or_aria_members": dropped,
        "extract_base": str(base),
        "log": str(log_path),
        **validation,
    }
    if valid:
        if not keep_archive:
            archive_path.unlink()
            result["archive_deleted"] = True
        else:
            result["archive_deleted"] = False
        result["archive_path_if_kept"] = str(archive_path)
    else:
        result["archive_path_if_kept"] = str(archive_path)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="+", default=["04_basketball", "05_volleyball"])
    parser.add_argument("--sequences", nargs="*", default=None,
                        help="sequence IDs applied to every --scenes entry")
    parser.add_argument("--targets", nargs="*", default=None,
                        help="explicit scene:sequence targets, e.g. 04_basketball:004")
    parser.add_argument("--select-by-size", action="store_true")
    parser.add_argument("--total", type=int, default=8)
    parser.add_argument("--per-scene", type=int, default=4)
    parser.add_argument("--max-size-gib", type=float, default=0)
    parser.add_argument("--skip-local", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--keep-archive", action="store_true")
    parser.add_argument("--temp-dir", type=Path, default=ROOT / ".incremental_tmp")
    parser.add_argument("--log-dir", type=Path, default=WORK / "logs/egohumans_incremental")
    parser.add_argument("--json-summary", type=Path, default=None)
    args = parser.parse_args()

    target_specs = parse_target_specs(args.targets) if args.targets else None
    scenes = ([item["scene"] for item in target_specs] if target_specs
              else list(args.scenes))
    for scene in scenes:
        request_scene(scene)
    scene_groups = {}
    for scene in sorted(set(scenes)):
        scene_groups[scene] = remote_archives(scene)
    if target_specs:
        wanted = {(item["scene"], item["sequence"]) for item in target_specs}
        targets = []
        for scene, entries in scene_groups.items():
            targets += [entry for entry in entries
                        if (scene, entry["sequence"]) in wanted]
        if len(targets) != len(wanted):
            found = {(entry["scene"], entry["sequence"]) for entry in targets}
            raise RuntimeError(f"remote targets not found: {sorted(wanted - found)}")
        targets.sort(key=lambda item: (item["scene"], item["sequence"]))
    elif args.sequences:
        wanted = set(args.sequences)
        targets = []
        for scene, entries in scene_groups.items():
            targets += [entry for entry in entries if entry["sequence"] in wanted]
    elif args.select_by_size:
        targets = []
        for scene, entries in scene_groups.items():
            targets.extend(choose_remote(entries, args.skip_local, args.max_size_gib))
        by_scene = {}
        for item in targets:
            by_scene.setdefault(item["scene"], []).append(item)
        for scene, entries in by_scene.items():
            entries.sort(key=lambda item: (item["size"], item["name"]))
        targets = select_by_size(by_scene, args.total, args.per_scene)
    else:
        raise ValueError("pass --targets, --sequences, or --select-by-size")

    if args.plan_only:
        summary = {
            "selected": targets,
            "selected_compressed_GiB": sum(item["size"] for item in targets) / 1024 ** 3,
            "local_free_GiB": shutil.disk_usage(ROOT).free / 1024 ** 3,
        }
        print(json.dumps(summary, indent=2))
        return

    results = []
    for target in targets:
        try:
            result = process_one(target, args.temp_dir, args.log_dir,
                                 args.keep_archive, args.validate_only)
        except Exception as error:
            result = {"status": "failed", "scene": target["scene"],
                      "sequence": target["sequence"], "error": str(error)}
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if result["status"] in {"failed", "extracted_invalid"}:
            break
    summary = {"results": results, "local_free_GiB": shutil.disk_usage(ROOT).free / 1024 ** 3}
    if args.json_summary:
        args.json_summary.parent.mkdir(parents=True, exist_ok=True)
        args.json_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if any(result["status"] in {"failed", "extracted_invalid"} for result in results):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
