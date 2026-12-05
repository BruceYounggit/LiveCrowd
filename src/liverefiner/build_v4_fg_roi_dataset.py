#!/usr/bin/env python3
"""Build the isolated V4 full-gray ROI tight-crop latent-cache expansion.

This wrapper intentionally uses a separate output tree from the legacy
outputs/liverefiner/v4_dataset. It can resume at step granularity:

  reconstruction -> ROI pair conversion -> VAE latent cache -> validation
  -> QC retention -> per-window intermediate cleanup -> train_manifest.jsonl

The final training contract is the cleaned latent cache, not the PNG tree.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/mnt/d/yunfei/LiveCrowd")
LIVE_DIR = WORK / "src/liverefiner"
sys.path.insert(0, str(LIVE_DIR))
from download_egohumans_subset import local_sequence_ready  # noqa: E402

PY = "/root/miniconda3/envs/lhmpp/bin/python"
OUTPUT = WORK / "outputs/liverefiner/v4_dataset_fg_roi"
HARMONY_TRAIN = Path("/mnt/d/Datasets/Harmony4D/train")
EGO_ROOT = Path("/mnt/d/Datasets/EgoHumans")
EGO_CAMERA_READY = Path("media/rawalk/disk1/rawalk/datasets/ego_exo/camera_ready")
EGO_SCENES = ("04_basketball", "05_volleyball")
HIDDEN_ACTIONS = {"01_hugging", "08_ballroom2", "06_sword3"}
DOMAIN = "v4_gray128_roi_tightcrop"
TARGET_RESOLUTION = (832, 480)
RECON_KEYS = ("z_gt", "z_coarse", "z_depth", "z_normal", "z_inst",
              "z_ref_i0", "y_inpaint", "fg_mask_latent")


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message):
    print(f"[{now()}] {message}", flush=True)


def run_command(command, log_path, env=None, check=True):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    printable = [str(item) for item in command]
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time": now(), "command": printable}) + "\n")
        handle.flush()
        result = subprocess.run(printable, cwd=WORK, env=env, check=False,
                                stdout=handle, stderr=subprocess.STDOUT)
        handle.write(json.dumps({"time": now(), "returncode": result.returncode}) + "\n")
    if check and result.returncode:
        raise subprocess.CalledProcessError(result.returncode, printable)
    return result.returncode


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                 for row in rows), encoding="utf-8")
    temporary.replace(path)


def append_jsonl_once(path, rows):
    existing = read_jsonl(path)
    seen = {row["pair_id"] for row in existing}
    added = []
    for row in rows:
        if row["pair_id"] in seen:
            continue
        existing.append(row)
        seen.add(row["pair_id"])
        added.append(row["pair_id"])
    write_jsonl(path, existing)
    return added


def frame_count(sequence):
    counts = []
    for camera in sorted((sequence / "exo").glob("cam*")):
        images = camera / "images"
        if images.is_dir():
            counts.append(sum(1 for _ in images.glob("*.jpg")) +
                          sum(1 for _ in images.glob("*.png")))
    return min(counts) if counts else 0


def camera_starts(frames, stride):
    if frames < 21 or stride < 40:
        raise ValueError("window stride must be at least 40 and sequence at least 21 frames")
    last_start = frames - 21
    return [1 + index * stride for index in range(0, (last_start - 1) // stride + 1)
            if 1 + index * stride <= last_start]


def harmony_jobs(args):
    jobs = []
    if args.skip_harmony or not HARMONY_TRAIN.exists():
        return jobs
    scene_entries = sorted(path for path in HARMONY_TRAIN.iterdir()
                           if path.is_dir() and path.name not in HIDDEN_ACTIONS)
    if args.harmony_limit:
        scene_entries = scene_entries[:args.harmony_limit]
    for scene in scene_entries:
        for sequence in sorted(path for path in scene.iterdir() if path.is_dir()):
            if not (sequence / "processed_data/smpl").exists():
                continue
            if not (sequence / "colmap/workplace/cameras.txt").exists():
                continue
            frames = frame_count(sequence)
            if frames < args.min_frames:
                continue
            scene_label = scene.name.split("_", 1)[-1]
            sequence_label = sequence.name.split("_", 1)[0]
            sequence_id = f"{scene.name}_{sequence.name}"
            for start in camera_starts(frames, args.window_stride)[:args.windows_per_sequence]:
                tag = f"harmony4d_{scene_label}_{sequence_label}_{start:03d}"
                jobs.append({
                    "id": f"dyn_{tag}", "dataset": "harmony4d", "source": sequence,
                    "sequence": sequence_id, "start": start, "frames": 21,
                    "clip": OUTPUT / "dynamic" / tag,
                    "raw_pair_root": OUTPUT / "raw_pairs",
                    "pair_manifest": OUTPUT / "pair_manifests" / f"{tag}.jsonl",
                    "cache_manifest": OUTPUT / "cache_manifests" / f"{tag}.jsonl",
                    "reconstruction_log": OUTPUT / "logs" / f"{tag}_reconstruct.log",
                    "convert_log": OUTPUT / "logs" / f"{tag}_convert.log",
                    "cache_log": OUTPUT / "logs" / f"{tag}_cache.log",
                })
                if args.harmony_limit and len(jobs) >= args.harmony_limit:
                    return jobs
    return jobs


def ego_jobs(args):
    jobs = []
    scenes = [args.ego_scene] if args.ego_scene else list(EGO_SCENES)
    for scene in scenes:
        request = EGO_ROOT / scene / EGO_CAMERA_READY / scene
        if not request.is_dir():
            continue
        for sequence_dir in sorted(request.glob(f"{'0' if args.ego_sequence else '[0-9][0-9][0-9]'}*")):
            if args.ego_sequence and sequence_dir.name != f"{args.ego_sequence}_{scene.split('_', 1)[1]}":
                continue
            sequence_label = sequence_dir.name.split("_", 1)[0]
            ready, _ = local_sequence_ready(scene, sequence_label)
            if not ready:
                continue
            frames = frame_count(sequence_dir)
            if frames < args.min_frames:
                continue
            sequence_id = f"{scene}_{sequence_label}"
            for start in camera_starts(frames, args.window_stride)[:args.windows_per_sequence]:
                tag = f"egohumans_{scene}_{sequence_label}_{start:03d}"
                jobs.append({
                    "id": f"dyn_{tag}", "dataset": "egohumans", "source": sequence_dir,
                    "sequence": sequence_id, "start": start, "frames": 21,
                    "clip": OUTPUT / "dynamic" / tag,
                    "raw_pair_root": OUTPUT / "raw_pairs",
                    "pair_manifest": OUTPUT / "pair_manifests" / f"{tag}.jsonl",
                    "cache_manifest": OUTPUT / "cache_manifests" / f"{tag}.jsonl",
                    "reconstruction_log": OUTPUT / "logs" / f"{tag}_reconstruct.log",
                    "convert_log": OUTPUT / "logs" / f"{tag}_convert.log",
                    "cache_log": OUTPUT / "logs" / f"{tag}_cache.log",
                })
    return jobs


def discover_existing_complete_clips(job):
    source = Path(job["source"])
    start = f"{job['start']:03d}"
    candidates = []
    legacy_root = WORK / "outputs/liverefiner/dynamic"
    if job["dataset"] == "egohumans":
        # sequence is "<scene>_<NNN>", for example "04_basketball_001".
        scene = job["sequence"].rsplit("_", 1)[0]
        sequence_id = job["sequence"].rsplit("_", 1)[1]
        activity = scene.split("_", 1)[-1]
        candidates += [
            legacy_root / f"egohumans_{scene}_{sequence_id}_{start}",
            legacy_root / f"egohumans_{scene}_{sequence_id}",
            legacy_root / f"egohumans_{activity}_{sequence_id}_{start}",
            legacy_root / f"egohumans_{activity}_{sequence_id}",
            legacy_root / f"egohumans_{scene}_{sequence_id}_{start}_new",
            legacy_root / f"egohumans_{activity}_{sequence_id}_{start}_new",
        ]
        candidates += list(legacy_root.glob(f"egohumans_{scene}_{sequence_id}_{start}*"))
    elif job["dataset"] == "harmony4d":
        # sequence is "<scene_dir>_<sequence_dir>", for example
        # "03_grappling2_001_grappling2".
        parts = job["sequence"].split("_")
        scene_number = parts[0]
        sequence_number = next((item for item in parts if re.fullmatch(r"\d{3}", item)), "")
        action = "_".join(parts[1:-2]) if len(parts) > 3 else parts[1]
        candidates += [
            legacy_root / f"harmony4d_{action}_{sequence_number}_{start}",
            legacy_root / f"harmony4d_{scene_number}_{action}_{sequence_number}_{start}",
        ]
        candidates += list(legacy_root.glob(f"harmony4d_*{sequence_number}*_{start}"))
    for clip in candidates:
        cameras_path = clip / "gt/cameras.json"
        if not cameras_path.exists() or not (clip / "liverefiner_conditions/render_summary.json").exists():
            continue
        try:
            cameras = json.loads(cameras_path.read_text())["cams"]
        except Exception:
            continue
        if len(cameras) < 3:
            continue
        if all((clip / f"liverefiner_conditions/{tag}/coarse").is_dir()
               for tag in cameras):
            return clip
    return None


def complete_clip(clip):
    cameras_path = clip / "gt/cameras.json"
    if not cameras_path.exists():
        return None
    try:
        cameras = json.loads(cameras_path.read_text())["cams"]
    except Exception:
        return None
    tags = [tag for tag in ("camA", "camB", "camC", "camD") if tag in cameras]
    if len(tags) < 3:
        return None
    if not (clip / "liverefiner_conditions/render_summary.json").exists():
        return None
    if not all((clip / f"liverefiner_conditions/{tag}/coarse").is_dir() for tag in tags):
        return None
    if not (clip / "runs/run_bg_strict/camA_i0_inpaint.png").exists():
        return None
    return tags


def reconstruct(job, gpu, force):
    clip = job["clip"]
    tags = complete_clip(clip)
    if tags and not force:
        log(f"[reconstruct] reuse {clip.name}")
        return tags
    if clip.exists() and any(clip.iterdir()) and not force:
        clip = discover_existing_complete_clips(job)
        tags = complete_clip(clip) if clip else None
        if tags:
            job["reused_legacy_clip"] = clip
            log(f"[reconstruct] reuse legacy {clip.name}")
            return tags
        raise FileExistsError(f"partial output exists; pass --force-stage to replace: {job['clip']}")
    if force and clip.exists():
        shutil.rmtree(clip)
    command = [PY, "-u", LIVE_DIR / "run_dynamic_clip.py",
               "--source", job["source"], "--output", clip,
               "--pair-root", job["raw_pair_root"], "--dataset", job["dataset"],
               "--sequence", job["sequence"], "--start", job["start"],
               "--frames", job["frames"], "--stride", 1, "--gpu", gpu,
               "--anti-bleed-dilate", "9", "--resume"]
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": str(gpu),
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "CUDA_HOME": "/usr/local/cuda-12.4",
                "TORCH_CUDA_ARCH_LIST": "8.9",
                "OPENBLAS_CORETYPE": "Haswell"})
    log(f"[reconstruct] {job['id']} gpu={gpu}")
    run_command(command, job["reconstruction_log"], env=env)
    tags = complete_clip(clip)
    if not tags:
        raise RuntimeError(f"reconstruction finished without complete conditions: {clip}")
    return tags


def convert(job, clip, views, force):
    manifest = job["pair_manifest"]
    rows = read_jsonl(manifest)
    if rows and not force:
        if all((Path(row["gt_rgb_dir"]) / "00000.png").is_file() for row in rows):
            log(f"[convert] reuse {manifest.name}")
            return rows
        log(f"[convert] manifest points to cleaned pair dirs; rebuilding: {manifest.name}")
        manifest.unlink(missing_ok=True)
        rows = []
    if manifest.exists() and force and rows:
        manifest.unlink()
        pair_root = OUTPUT / "pairs"
        for row in rows:
            shutil.rmtree(pair_root / row["pair_id"], ignore_errors=True)
    if (clip / "scene_manifest.json").exists() is False:
        raise FileNotFoundError(f"not a completed dynamic clip: {clip}")
    start = int(job["start"])
    sequence_arg = job["sequence"] if start <= 1 else f"{job['sequence']}_{start:03d}"
    command = [PY, "-u", LIVE_DIR / "build_v4_pairs.py",
               "--layout", "dynamic", "--clip-root", clip, "--views", ",".join(views),
               "--output-root", OUTPUT / "pairs", "--manifest", manifest,
               "--dataset", job["dataset"], "--sequence", sequence_arg,
               "--split", "train", "--width", TARGET_RESOLUTION[0],
               "--height", TARGET_RESOLUTION[1], "--margin", "0.12", "--filter-dirty"]
    log(f"[convert] {job['id']} -> {TARGET_RESOLUTION[0]}x{TARGET_RESOLUTION[1]}")
    run_command(command, job["convert_log"])
    rows = read_jsonl(manifest)
    if not rows:
        raise RuntimeError(f"ROI conversion produced no pairs: {manifest}")
    if rows[0].get("status") == "skipped_dirty":
        raise RuntimeError(f"ROI conversion skipped dirty SAM2 collapse: {rows[0]}")
    for row in rows:
        if tuple(row.get("resolution", [])) != TARGET_RESOLUTION:
            raise AssertionError(f"pair resolution is not {TARGET_RESOLUTION}: {row['pair_id']}")
        if row.get("domain") != DOMAIN:
            raise AssertionError(f"wrong ROI domain: {row['pair_id']}")
    return rows


def cache(job, pair_rows, gpu, force):
    if force:
        for row in pair_rows:
            path = OUTPUT / "latents" / "train" / f"{row['pair_id']}.pt"
            path.unlink(missing_ok=True)
    command = [PY, "-u", LIVE_DIR / "cache_latents.py",
               "--manifest", job["pair_manifest"], "--output-root", OUTPUT / "latents"]
    if force:
        command.append("--force")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    log(f"[cache] {job['id']} pairs={len(pair_rows)} gpu={gpu}")
    run_command(command, job["cache_log"], env=env)
    # Do not read the shared latents/cache_manifest.jsonl: concurrent builders and
    # other sessions overwrite it per run. Records are deterministic; existence and
    # contract are checked by validate_cache_rows.
    rows = []
    for row in pair_rows:
        record = dict(row)
        record["cache_path"] = str(OUTPUT / "latents" / "train" / f"{row['pair_id']}.pt")
        record["status"] = "written"
        rows.append(record)
    write_jsonl(job["cache_manifest"], rows)
    return rows


def validate_cache_rows(rows):
    import torch

    report = []
    for row in rows:
        cache_path = Path(row["cache_path"])
        if not cache_path.is_file():
            raise FileNotFoundError(cache_path)
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        if payload["metadata"].get("pair_id") != row["pair_id"]:
            raise AssertionError(f"cache metadata pair mismatch: {row['pair_id']}")
        shapes = {key: tuple(payload[key].shape) for key in RECON_KEYS}
        latent_shape = tuple(payload["z_gt"].shape)
        if len(latent_shape) != 4 or latent_shape[0] < 1:
            raise AssertionError(f"bad latent shape: {row['pair_id']} {latent_shape}")
        if payload["z_gt"].dtype != torch.bfloat16:
            raise AssertionError(f"z_gt is not bf16: {row['pair_id']}")
        for key in ("z_coarse", "z_depth", "z_normal", "z_inst"):
            if payload[key].shape != payload["z_gt"].shape:
                raise AssertionError(f"{key} shape mismatch: {row['pair_id']}")
            if payload[key].dtype != torch.bfloat16:
                raise AssertionError(f"{key} is not bf16: {row['pair_id']}")
        channels = payload["z_gt"].shape[0]
        if payload["y_inpaint"].shape[0] != channels * 2 + 4:
            raise AssertionError(f"unexpected y_inpaint channels: {row['pair_id']} "
                                 f"{tuple(payload['y_inpaint'].shape)}")
        if payload["y_inpaint"].shape[2:] != payload["z_gt"].shape[2:]:
            raise AssertionError(f"y_inpaint spatial shape mismatch: {row['pair_id']}")
        if payload["z_ref_i0"].shape != (channels, 1) + tuple(payload["z_gt"].shape[2:]):
            raise AssertionError(f"unexpected z_ref_i0 shape: {row['pair_id']} "
                                 f"{tuple(payload['z_ref_i0'].shape)}")
        if row["view_type"] == "cross_view":
            hidden = payload["y_inpaint"][channels:]
            if hidden.abs().sum().item() > 0:
                raise AssertionError(f"cross-view y_inpaint leaks a video latent: {row['pair_id']}")
        if row.get("domain") != DOMAIN or tuple(row.get("resolution", [])) != TARGET_RESOLUTION:
            raise AssertionError(f"manifest contract mismatch: {row['pair_id']}")
        report.append({"pair_id": row["pair_id"], "latent_shape": list(latent_shape),
                       "cache_bytes": cache_path.stat().st_size,
                       "view_type": row["view_type"], "crop_box": row["crop_box_xyxy"]})
        del payload
    return report


def write_roi_qc_montage(pair_rows, qc_dir):
    from PIL import Image

    qc_dir.mkdir(parents=True, exist_ok=True)
    montage_path = qc_dir / "roi_pairs_gt_f0_gt_f10_coarse_f10_mask_f10.jpg"
    tile_size = (416, 240)
    gap = 4
    panel = Image.new("RGB", (4 * tile_size[0] + 5 * gap,
                              len(pair_rows) * tile_size[1] + (len(pair_rows) + 1) * gap),
                     (255, 255, 255))
    for row_index, row in enumerate(sorted(pair_rows, key=lambda item: item["view"])):
        images = [
            Path(row["gt_rgb_dir"]) / "00000.png",
            Path(row["gt_rgb_dir"]) / "00010.png",
            Path(row["coarse_rgb_dir"]) / "00010.png",
            Path(row["fg_mask_dir"]) / "00010_union.png",
        ]
        for column, path in enumerate(images):
            if not path.is_file():
                raise FileNotFoundError(path)
            image = Image.open(path)
            image = image.convert("L" if path.name.endswith("_union.png") else "RGB")
            image = image.resize(tile_size, Image.LANCZOS)
            if path.name.endswith("_union.png"):
                image = image.convert("RGB")
            panel.paste(image, (gap + column * (tile_size[0] + gap),
                                 gap + row_index * (tile_size[1] + gap)))
    panel.save(montage_path, quality=92)
    return montage_path


def copy_qc(job, clip, pair_rows):
    qc_dir = OUTPUT / "qc" / job["id"]
    for path in qc_dir.glob("*.jpg"):
        path.unlink()
    montage_path = write_roi_qc_montage(pair_rows, qc_dir)
    summary = {
        "job_id": job["id"],
        "qc_dir": str(qc_dir),
        "files": [str(montage_path)],
        "layout": "rows: camA-D; columns: GT f0, GT f10, coarse f10, union mask f10",
        "generated": now(),
    }
    (qc_dir / "qc_index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def clean_window(job, rows, delete_reused_clip):
    removed = []
    sizes = {}
    legacy_clip = job.get("reused_legacy_clip")
    output_clip = Path(job["clip"])
    for clip in filter(None, (output_clip, legacy_clip if delete_reused_clip else None)):
        if Path(clip).is_dir():
            sizes[str(clip)] = directory_bytes(clip)
            shutil.rmtree(clip)
            removed.append(str(clip))
    for row in rows:
        for name in ("raw_pairs", "pairs"):
            path = OUTPUT / name / row["pair_id"]
            if path.is_dir():
                sizes[str(path)] = directory_bytes(path)
                shutil.rmtree(path)
                removed.append(str(path))
    return {"removed_directories": removed, "removed_bytes": sum(sizes.values()),
            "removed_bytes_GiB": sum(sizes.values()) / 1024 ** 3}


def directory_bytes(path):
    total = 0
    for entry in Path(path).rglob("*"):
        if entry.is_file():
            try:
                total += entry.stat().st_size
            except OSError:
                pass
    return total


def final_record(cache_row):
    return {
        "pair_id": cache_row["pair_id"], "split": "train",
        "dataset": cache_row["dataset"], "sequence": cache_row["sequence"],
        "view": cache_row["view"], "view_type": cache_row["view_type"],
        "cache_path": cache_row["cache_path"], "resolution": list(TARGET_RESOLUTION),
        "domain": DOMAIN, "crop_box_xyxy": cache_row["crop_box_xyxy"],
        "crop_scale": cache_row["crop_scale"],
        "ref_file_path": cache_row.get("ref_file_path"),
        "source_clip": cache_row.get("source_clip"),
        "built_at": now(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-egohumans", action="store_true")
    parser.add_argument("--skip-harmony", action="store_true")
    parser.add_argument("--harmony-limit", type=int, default=0)
    parser.add_argument("--ego-scene", default=None)
    parser.add_argument("--ego-sequence", default=None, help="three-digit sequence ID")
    parser.add_argument("--window-stride", type=int, default=40)
    parser.add_argument("--windows-per-sequence", type=int, default=2)
    parser.add_argument("--min-frames", type=int, default=62)
    parser.add_argument("--gpus", default="0,2,3,6,7")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--skip-reconstruct", action="store_true")
    parser.add_argument("--skip-cache", action="store_true")
    parser.add_argument("--cleanup", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--delete-reused-clip", action=argparse.BooleanOptionalAction,
                        default=False, help="delete a complete legacy dynamic clip after caching")
    parser.add_argument("--force-stage", action="store_true")
    parser.add_argument("--train-manifest", type=Path, default=OUTPUT / "train_manifest.jsonl")
    args = parser.parse_args()

    if args.window_stride < 40:
        raise ValueError("--window-stride must be >= 40")
    if (args.ego_sequence or args.ego_scene) and not args.only_egohumans:
        args.skip_harmony = True
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for sub in ("dynamic", "raw_pairs", "pairs", "pair_manifests", "cache_manifests",
                "logs", "qc"):
        (OUTPUT / sub).mkdir(parents=True, exist_ok=True)

    jobs = ego_jobs(args)
    if not args.only_egohumans:
        jobs += harmony_jobs(args)
    seen = set()
    unique_jobs = []
    for job in jobs:
        if job["id"] in seen:
            continue
        seen.add(job["id"])
        unique_jobs.append(job)
    jobs = unique_jobs
    if args.limit:
        jobs = jobs[:args.limit]
    if args.plan_only:
        print(json.dumps({"jobs": len(jobs), "output": str(OUTPUT),
                          "resolution": TARGET_RESOLUTION, "domain": DOMAIN,
                          "jobs_detail": [{k: str(v) for k, v in job.items()}
                                          for job in jobs[:20]]}, indent=2))
        return
    if not jobs:
        raise RuntimeError("no eligible jobs")

    gpus = [item for item in args.gpus.split(",") if item.strip()]
    failures = []
    for index, job in enumerate(jobs):
        gpu = gpus[index % len(gpus)]
        try:
            prior_path = OUTPUT / "job_summaries" / f"{job['id']}.json"
            if not args.force_stage and prior_path.is_file():
                try:
                    prior = json.loads(prior_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    prior = {}
                if prior.get("status") == "ok":
                    log(f"[job] skip, already complete: {job['id']}")
                    continue
            if args.skip_reconstruct:
                clip = job["clip"]
                tags = complete_clip(clip)
                if tags is None:
                    clip = discover_existing_complete_clips(job)
                    tags = complete_clip(clip) if clip else None
                if tags is None:
                    raise RuntimeError(f"no complete clip and --skip-reconstruct is set: {job['id']}")
                job["reused_legacy_clip"] = clip
            else:
                tags = reconstruct(job, gpu, args.force_stage)
                clip = job.get("reused_legacy_clip", job["clip"])
            rows = convert(job, Path(clip), tags, args.force_stage)
            if args.skip_cache:
                log(f"[cache] skipped for smoke plan: {job['id']}")
                cleaned = rows
                validation = []
            else:
                cleaned = cache(job, rows, gpu, args.force_stage)
                validation = validate_cache_rows(cleaned)
            qc = copy_qc(job, Path(clip), cleaned)
            train_rows = [final_record(row) for row in cleaned]
            added = append_jsonl_once(args.train_manifest, train_rows)
            if not added and not args.skip_cache:
                log(f"[manifest] already present: {job['id']}")
            cleanup = (clean_window(job, train_rows, args.delete_reused_clip)
                       if args.cleanup and not args.skip_cache else {
                "removed_directories": [], "removed_bytes": 0, "removed_bytes_GiB": 0.0,
                "note": "cache skipped; intermediates retained"})
            summary = {
                "job": job["id"], "status": "ok", "clip": str(clip),
                "views": tags, "pairs": len(train_rows), "added": added,
                "validation": validation, "qc": qc, "cleanup": cleanup,
                "local_free_GiB": shutil.disk_usage(WORK).free / 1024 ** 3,
            }
            (OUTPUT / "job_summaries" / f"{job['id']}.json").parent.mkdir(
                parents=True, exist_ok=True)
            (OUTPUT / "job_summaries" / f"{job['id']}.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8")
            log(f"[job] ok {job['id']} added={added} free={summary['local_free_GiB']:.1f} GiB")
        except Exception as error:
            failures.append({"job": job["id"], "error": str(error)})
            (OUTPUT / "job_failures" / f"{job['id']}.json").parent.mkdir(parents=True, exist_ok=True)
            (OUTPUT / "job_failures" / f"{job['id']}.json").write_text(json.dumps(
                {"job": job["id"], "error": str(error), "time": now()}, indent=2),
                encoding="utf-8")
            log(f"[job] FAILED {job['id']}: {error}")
            continue
    summary = {"planned": len(jobs), "completed": len(read_jsonl(args.train_manifest)),
               "failures": failures, "train_manifest": str(args.train_manifest),
               "local_free_GiB": shutil.disk_usage(WORK).free / 1024 ** 3}
    write_jsonl(OUTPUT / "run_summary.json", [summary])
    print(json.dumps(summary, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
