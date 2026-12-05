#!/usr/bin/env python3
"""Expand the V4 training set: select windows, reconstruct clips, convert domain.

The plan is deterministic (seeded). Dynamic clips come from Harmony4D train/train
and the four EgoHumans training scenes; THuman2.1 contributes single-subject
orbits plus two-subject occlusion composites. Every finished clip is converted
to pure-128 gray foreground + crowd-bbox tight crop before the next stage.
"""
import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from prepare_egohumans_clip import (nearest_record, parse_cameras,  # noqa: E402
                                    parse_images, pose_matrix)

PY = "/root/miniconda3/envs/lhmpp/bin/python"
HARMONY = Path("/mnt/d/Datasets/Harmony4D/train")
EGO = Path("/mnt/d/Datasets/EgoHumans")
THUMAN_SPLIT = WORK / "outputs/thuman21_refiner/split_manifest.json"
OUTPUT = WORK / "outputs/liverefiner/v4_dataset"
DYNAMIC = WORK / "outputs/liverefiner/dynamic"
PAIRS = OUTPUT / "pairs"
PAIR_MANIFESTS = OUTPUT / "pair_manifests"
CLIP_MANIFEST = OUTPUT / "clip_jobs.json"
STATUS = OUTPUT / "status.json"

HIDDEN_ACTIONS = {"01_hugging", "08_ballroom2"}
EGO_SCENES = {
    "03_fencing": "media/rawalk/disk1/rawalk/datasets/ego_exo/camera_ready/03_fencing/001_fencing",
    "04_basketball": "media/rawalk/disk1/rawalk/datasets/ego_exo/camera_ready/04_basketball/001_basketball",
    "05_volleyball": "media/rawalk/disk1/rawalk/datasets/ego_exo/camera_ready/05_volleyball/001_volleyball",
    "07_tennis": "001_tennis",
}

LOCK = threading.Lock()
STATE = {"jobs": {}, "started": time.time()}


def write_status():
    with LOCK:
        STATUS.parent.mkdir(parents=True, exist_ok=True)
        STATUS.write_text(json.dumps(STATE, indent=2), encoding="utf-8")


def frame_count(sequence):
    counts = []
    for cam in (sequence / "exo").iterdir():
        images = cam / "images"
        if images.exists():
            counts.append(len(list(images.glob("*.jpg"))) + len(list(images.glob("*.png"))))
    return max(counts) if counts else 0


def select_harmony(limit=0):
    pool = []
    for action in sorted(HARMONY.iterdir()):
        if not action.is_dir() or action.name in HIDDEN_ACTIONS:
            continue
        for sequence in sorted(action.iterdir()):
            if not sequence.is_dir():
                continue
            if not (sequence / "processed_data/smpl").exists():
                continue
            if not (sequence / "colmap/workplace/cameras.txt").exists():
                continue
            if frame_count(sequence) < 62:
                continue
            pool.append((sequence, 1))
    return pool[:limit] if limit else pool


def select_ego():
    jobs = []
    for scene, sub in EGO_SCENES.items():
        sequence = EGO / scene / sub
        if not (sequence / "colmap/workplace/cameras.txt").exists():
            continue
        for start in (1, 41):
            jobs.append((sequence, start))
    return jobs


def thuman_subjects(need=200, seed=20261203):
    split = json.loads(THUMAN_SPLIT.read_text())
    held_out = set(split["val"])
    used = set()
    for path in (WORK / "outputs/liverefiner").glob("thuman_orbits*/pairs_thuman_orbits.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                used.add(json.loads(line)["sequence"])
    pool_dir = Path("/mnt/d/Datasets/THuman2.1_smplx/extract/smplx")
    all_subjects = sorted(path.name for path in pool_dir.iterdir()
                          if path.is_dir() and path.name.isdigit()
                          and int(path.name) <= 525)
    fresh = [subject for subject in all_subjects
             if subject not in held_out and subject not in used]
    reuse = [subject for subject in all_subjects
             if subject not in held_out and subject in used]
    rng = random.Random(seed)
    rng.shuffle(fresh)
    rng.shuffle(reuse)
    return (fresh + reuse)[:need]


def run_logged(command, log_path, env, cwd=WORK):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(json.dumps({"command": [str(item) for item in command]}) + "\n")
        log.flush()
        subprocess.run([str(item) for item in command], cwd=cwd, env=env,
                       check=True, stdout=log, stderr=subprocess.STDOUT)


def convert(job, manifest):
    extra = []
    if job["kind"] == "dynamic":
        clip = Path(job["output"])
        cameras = json.loads((clip / "gt/cameras.json").read_text())["cams"]
        extra = ["--layout", "dynamic", "--clip-root", str(clip),
                 "--views", ",".join(cameras.keys()),
                 "--dataset", job["dataset"], "--sequence", job["sequence"],
                 "--filter-dirty"]
    else:
        extra = ["--layout", "thuman", "--pair-manifest",
                 str(Path(job["output"]) / "pairs_thuman_orbits.jsonl"),
                 "--dataset", "THuman2.1"]
    run_logged([PY, "-u", WORK / "src/liverefiner/build_v4_pairs.py",
                "--output-root", PAIRS, "--manifest", manifest,
                "--width", str(job["width"]), "--height", str(job["height"]),
                "--margin", "0.12", *extra],
               Path(job["log"]).with_suffix(".convert.log"), os.environ.copy())


def camera_axes(source, camera_names, middle_frame):
    colmap = Path(source) / "colmap/workplace"
    records = parse_images(colmap / "images.txt")
    axes = {}
    for name in camera_names:
        try:
            record = nearest_record(records, name, middle_frame)
        except ValueError:
            return None
        axis = pose_matrix(record)[2, :3]
        norm = float(np.linalg.norm(axis))
        if norm == 0.0:
            return None
        axes[name] = axis / norm
    return axes


def rotated_cameras(previous_clip, source, start):
    """Rotate camA onto a new physical camera while keeping >=2 valid target angles."""
    cameras = json.loads((Path(previous_clip) / "gt/cameras.json").read_text())["cams"]
    order = ["camA", "camB", "camC", "camD"]
    names = {tag: cameras[tag]["source_cam"] for tag in order if tag in cameras}
    if len(set(names.values())) < 4:
        return None
    axes = camera_axes(source, list(names.values()), start + 10)
    if axes is None:
        return None
    preference = [names["camB"], names["camA"], names["camC"], names["camD"]]
    for new_a in preference:
        if new_a not in axes:
            continue
        targets = [names[tag] for tag in ("camB", "camC", "camD") if names[tag] != new_a]
        if names["camA"] != new_a:
            targets.append(names["camA"])
        if len(targets) != 3:
            continue
        valid = 0
        for name in targets:
            angle = float(np.degrees(np.arccos(np.clip(np.dot(axes[new_a], axes[name]), -1, 1))))
            if 45.0 <= angle <= 135.0:
                valid += 1
        if valid >= 2:
            mapping = [f"camA={new_a}"] + [
                f"{tag}={name}" for tag, name in zip(("camB", "camC", "camD"), targets)]
            return ",".join(mapping)
    return None


def run_duals(count=50, seed=20261202):
    raw_root = WORK / "outputs/liverefiner/thuman_orbits_v4"
    rows, seen = [], set()
    for path in sorted(raw_root.glob("*/pairs_thuman_orbits.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["pair_id"] in seen:
                continue
            seen.add(row["pair_id"])
            rows.append(row)
    if len(rows) < 2:
        raise ValueError("need at least two raw THuman orbit pairs for duals")
    raw_manifest = OUTPUT / "raw_manifests/thuman_singles.jsonl"
    raw_manifest.parent.mkdir(parents=True, exist_ok=True)
    raw_manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    dual_raw = OUTPUT / "thuman_dual_raw"
    dual_manifest = OUTPUT / "raw_manifests/thuman_dual.jsonl"
    run_logged([PY, "-u", WORK / "src/liverefiner/make_dual_thuman_pairs.py",
                "--pair-root", raw_root, "--pair-manifest", raw_manifest,
                "--output-root", dual_raw, "--manifest", dual_manifest,
                "--count", str(count), "--frames", "21", "--seed", str(seed)],
               OUTPUT / "logs/duals.log", os.environ.copy())
    run_logged([PY, "-u", WORK / "src/liverefiner/build_v4_pairs.py",
                "--layout", "thuman", "--pair-manifest", dual_manifest,
                "--output-root", PAIRS, "--manifest", PAIR_MANIFESTS / "thuman_dual.jsonl",
                "--dataset", "THuman2.1", "--width", "1024", "--height", "576",
                "--margin", "0.12"],
               OUTPUT / "logs/duals.convert.log", os.environ.copy())


def run_job(job, gpu):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["CUDA_HOME"] = "/usr/local/cuda-12.4"
    env["PATH"] = "/usr/local/cuda-12.4/bin:" + env.get("PATH", "")
    env["TORCH_CUDA_ARCH_LIST"] = "8.9"
    env["OPENBLAS_CORETYPE"] = "Haswell"
    manifest = PAIR_MANIFESTS / f"{job['id']}.jsonl"
    started = time.time()
    with LOCK:
        STATE["jobs"][job["id"]] = {"status": "running", "gpu": gpu,
                                    "started": time.strftime("%H:%M:%S")}
    write_status()
    if manifest.exists():
        with LOCK:
            STATE["jobs"][job["id"]].update({"status": "completed", "note": "existing manifest"})
        write_status()
        return
    if job["kind"] == "dynamic":
        clip = Path(job["output"])
        if (clip / "scene_manifest.json").exists() is False:
            shutil.rmtree(clip, ignore_errors=True)
    if job.get("wait_for"):
        deadline = time.time() + 3600
        while not (Path(job["wait_for"]) / "gt/cameras.json").exists():
            if time.time() > deadline:
                with LOCK:
                    STATE["jobs"][job["id"]].update(
                        {"status": "failed", "error": "timeout waiting for previous window"})
                write_status()
                return
            time.sleep(20)
        job["cameras"] = job.get("cameras") or rotated_cameras(
            job["wait_for"], job["source"], job["start"]) or None
    try:
        if job["kind"] == "dynamic":
            cameras = job.get("cameras")
            command = [PY, "-u", WORK / "src/liverefiner/run_dynamic_clip.py",
                       "--source", job["source"], "--output", job["output"],
                       "--pair-root", job["pair_root"], "--dataset", job["dataset"],
                       "--sequence", job["sequence"], "--start", str(job["start"]),
                       "--frames", "21", "--stride", "1", "--gpu", str(gpu), "--resume"]
            if cameras:
                command.extend(["--cameras", cameras])
            run_logged(command, Path(job["log"]), env)
        elif job["kind"] == "thuman":
            run_logged([PY, "-u", WORK / "src/liverefiner/build_thuman_orbits.py",
                        "--output-root", job["output"], "--subjects",
                        ",".join(job["subjects"]), "--device", "cuda"],
                       Path(job["log"]), env)
        convert(job, manifest)
        with LOCK:
            STATE["jobs"][job["id"]].update(
                {"status": "completed", "elapsed_sec": time.time() - started})
    except subprocess.CalledProcessError as error:
        with LOCK:
            STATE["jobs"][job["id"]].update(
                {"status": "failed", "error": str(error),
                 "elapsed_sec": time.time() - started})
    write_status()


def build_plan(args):
    jobs = []
    if not args.skip_dynamic:
        harmony = select_harmony(args.harmony_limit)
        ego = select_ego()
        for sequence, start in harmony:
            relative = sequence.relative_to(HARMONY)
            sequence_id = f"{relative.parent.name}_{relative.name}"
            tag = f"harmony4d_{relative.parent.name.split('_', 1)[-1]}_{relative.name.split('_')[0]}_{start:03d}"
            jobs.append({
                "kind": "dynamic", "dataset": "harmony4d", "sequence": sequence_id,
                "source": str(sequence), "start": start,
                "output": str(DYNAMIC / tag), "pair_root": str(OUTPUT / "raw_pairs"),
                "log": str(OUTPUT / "logs" / f"{tag}.log"),
                "width": args.width, "height": args.height, "id": f"dyn_{tag}"})
        for sequence, start in ego:
            scene = sequence.parts[-2]
            sequence_id = f"{scene}_{start:03d}"
            tag = f"egohumans_{scene}_{start:03d}"
            entry = {
                "kind": "dynamic", "dataset": "egohumans", "sequence": sequence_id,
                "source": str(sequence), "start": start,
                "output": str(DYNAMIC / tag), "pair_root": str(OUTPUT / "raw_pairs"),
                "log": str(OUTPUT / "logs" / f"{tag}.log"),
                "width": args.width, "height": args.height, "id": f"dyn_{tag}"}
            if start != 1:
                entry["wait_for"] = str(DYNAMIC / tag.replace("_041", "_001"))
            jobs.append(entry)
    if not args.skip_thuman:
        subjects = thuman_subjects(args.thuman_count, args.seed)
        batch = max(1, args.thuman_batch)
        for index in range(0, len(subjects), batch):
            chunk = subjects[index:index + batch]
            tag = f"thuman_{index // batch:02d}"
            jobs.append({
                "kind": "thuman", "dataset": "THuman2.1", "sequence": tag,
                "subjects": chunk,
                "output": str(WORK / f"outputs/liverefiner/thuman_orbits_v4/{tag}"),
                "log": str(OUTPUT / "logs" / f"{tag}.log"),
                "width": args.width, "height": args.height, "id": tag})
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", default="0,2,3,6,7")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=576)
    parser.add_argument("--harmony-limit", type=int, default=0,
                        help="cap Harmony4D sequences; 0 uses every eligible sequence")
    parser.add_argument("--thuman-count", type=int, default=200)
    parser.add_argument("--thuman-batch", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--skip-dynamic", action="store_true")
    parser.add_argument("--skip-thuman", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--duals-only", action="store_true")
    parser.add_argument("--duals-count", type=int, default=50)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    PAIR_MANIFESTS.mkdir(parents=True, exist_ok=True)
    if args.duals_only:
        run_duals(args.duals_count, args.seed)
        return
    jobs = build_plan(args)
    CLIP_MANIFEST.write_text(json.dumps(
        [{key: value for key, value in job.items() if key != "subjects"} |
         ({"subjects": job["subjects"]} if "subjects" in job else {})
         for job in jobs], indent=2), encoding="utf-8")
    counts = {kind: sum(job["kind"] == kind for job in jobs) for kind in ("dynamic", "thuman")}
    print(json.dumps({"jobs": counts, "planned_pairs": counts["dynamic"] * 4 +
                      args.thuman_count + (args.thuman_count // 2)}, indent=2))
    if args.plan_only:
        return
    if args.limit:
        jobs = jobs[: args.limit]
    gpus = [item for item in args.gpus.split(",") if item]
    queue = list(jobs)
    queue_lock = threading.Lock()

    def worker(gpu):
        while True:
            with queue_lock:
                if not queue:
                    return
                job = queue.pop(0)
            run_job(job, gpu)

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if not args.skip_thuman and not args.limit and not args.duals_only:
        STATE["duals"] = {"status": "running"}
        write_status()
        try:
            run_duals(args.duals_count, args.seed)
            STATE["duals"] = {"status": "completed"}
        except Exception as error:  # keep single-pair results usable
            STATE["duals"] = {"status": "failed", "error": str(error)}
        write_status()
    STATE["finished"] = time.time()
    write_status()
    print(json.dumps(STATE["jobs"], indent=2))


if __name__ == "__main__":
    main()
