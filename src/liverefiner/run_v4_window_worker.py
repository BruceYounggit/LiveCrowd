#!/usr/bin/env python3
"""Execute one shard of planned v4 Harmony windows end to end.

Per window: dynamic clip reconstruction -> ROI pair conversion -> Wan latent
cache -> contract validation -> QC panel -> streaming cleanup of large temporary
PNGs. Finished windows are skipped on rerun.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/mnt/d/yunfei/LiveCrowd")
PY = "/root/miniconda3/envs/lhmpp/bin/python"
ROOT = WORK / "outputs/liverefiner/v4_dataset_fg_roi"
CACHE = ROOT / "cache_train"
HEAVY_CLIP_DIRS = ("multiview_refiner_inputs", "multiview_refiner_pseudo_gt",
                   "multiview_refiner_pseudo_gt_patched")
KEEP_PAIR_DIRS = ("metadata.json",)


def log(path, message):
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def run(command, env, log_path):
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(map(str, command)) + "\n")
        handle.flush()
        result = subprocess.run([str(part) for part in command], env=env,
                                stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f"exit {result.returncode}: {command[1]} {log_path}")


def pair_id(row, tag):
    return f"v4_{row.get('dataset', 'harmony4d')}_{row['scene']}_{row['sequence']}_cam{tag}_{row['tag']}"


def cache_path(pair, split):
    root = {"train": CACHE, "val": ROOT / "cache_val", "test": ROOT / "cache_test"}[split]
    return root / split / f"{pair}.pt"


def manifest_for(split):
    name = {"train": "manifest_harmony4d.jsonl", "val": "manifest_val.jsonl",
            "test": "manifest_test.jsonl"}[split]
    return ROOT / "manifests" / name


def validate(pairs, split, log_path):
    sys.path.insert(0, str(WORK / "src"))
    import torch
    for pair in pairs:
        payload = torch.load(cache_path(pair, split), map_location="cpu", weights_only=True)
        shapes = {key: tuple(payload[key].shape)
                  for key in ("z_gt", "z_coarse", "y_inpaint", "fg_mask_latent")}
        if shapes["z_gt"][0] != 48 or shapes["y_inpaint"][0] != 100:
            raise AssertionError(f"{pair}: bad channels {shapes}")
        for key in ("z_gt", "z_coarse", "y_inpaint"):
            if not bool(torch.isfinite(payload[key].float()).all()):
                raise AssertionError(f"{pair}: non-finite {key}")
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"validated {pair} {shapes['z_gt']}\n")


def cleanup_clip(clip, pair_ids):
    import shutil
    for name in HEAVY_CLIP_DIRS:
        shutil.rmtree(clip / name, ignore_errors=True)
    for camera_dir in (clip / "gt").glob("cam*"):
        for png in camera_dir.glob("*.png"):
            png.unlink(missing_ok=True)
    for tag_dir in (clip / "liverefiner_conditions").glob("cam*"):
        for name in ("coarse", "depth", "normal", "alpha", "instance"):
            shutil.rmtree(tag_dir / name, ignore_errors=True)
    for masks_dir in clip.glob("masks_sam2_cam*"):
        for png in masks_dir.glob("*.png"):
            png.unlink(missing_ok=True)
        for sub in masks_dir.glob("frames_repaired"):
            for png in sub.glob("*.png"):
                png.unlink(missing_ok=True)
    for pair in pair_ids:
        pair_dir = ROOT / "pairs" / pair
        if not pair_dir.exists():
            continue
        for child in pair_dir.iterdir():
            if child.name in KEEP_PAIR_DIRS:
                continue
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-reconstruct", action="store_true")
    parser.add_argument("--log-name", default="")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.plan.read_text().splitlines() if line.strip()]
    rows = [row for index, row in enumerate(rows) if index % args.workers == args.index]
    if args.limit:
        rows = rows[:args.limit]
    slot = args.log_name or str(args.index)
    log_path = ROOT / "logs" / f"step2_worker{slot}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({"CUDA_HOME": "/usr/local/cuda-12.4",
                "PATH": "/usr/local/cuda-12.4/bin:" + env.get("PATH", ""),
                "TORCH_CUDA_ARCH_LIST": "8.9",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "OPENBLAS_CORETYPE": "Haswell"})
    plan_manifest = ROOT / "manifests" / "manifest_val.jsonl"
    done_path = ROOT / "logs" / f"step2_done_worker{slot}.jsonl"
    for row in rows:
        tag = row["tag"]
        split = row.get("split", "train")
        dataset = row.get("dataset", "harmony4d")
        plan_manifest = manifest_for(split)
        cache_root = {"train": CACHE, "val": ROOT / "cache_val",
                      "test": ROOT / "cache_test"}[split]
        pairs = [pair_id(row, name) for name in ("A", "B", "C", "D")]
        if (ROOT / "qc" / split / f"{tag}.jpg").exists():
            log(log_path, f"skip {tag}")
            continue
        started = time.time()
        clip = ROOT / "dynamic" / tag
        cameras = ",".join(f"{name}={camera}" for name, camera in row["cameras"].items()) \
            if row.get("cameras") else None
        try:
            if not args.skip_reconstruct:
                camera_args = ["--cameras", cameras] if cameras else []
                run([PY, "-u", WORK / "src/liverefiner/run_dynamic_clip.py",
                     "--source", row["source"], "--output", clip,
                     "--pair-root", ROOT / "raw_pairs", "--dataset", dataset,
                     "--sequence", f"{row['scene']}_{row['sequence']}",
                     "--start", row["start"], "--frames", 21, *camera_args,
                     "--gpu", args.gpu, "--anti-bleed-dilate", 9, "--resume"],
                    env, log_path)
            run([PY, str(WORK / "src/liverefiner/v4_build_roi_cache.py"),
                 "--layout", "dynamic", "--clip", clip, "--dataset", dataset,
                 "--sequence", f"{row['scene']}_{row['sequence']}", "--split", split,
                 "--views", "camA,camB,camC,camD", "--window-start", row["start"],
                 "--manifest", plan_manifest], env, log_path)
            temp = ROOT / "logs" / f"pairs_{tag}.jsonl"
            records = [json.loads(line) for line in plan_manifest.read_text().splitlines()
                       if line.strip()]
            records = [record for record in records if record["pair_id"] in pairs]
            if not records:
                raise RuntimeError(f"{tag}: manifest has 0 pairs")
            if pair_id(row, "A") not in {record["pair_id"] for record in records}:
                raise RuntimeError(f"{tag}: camA pair missing (same-view anchor dropped)")
            dropped = [name for name in ("A", "B", "C", "D")
                       if pair_id(row, name) not in {record["pair_id"] for record in records}]
            if dropped:
                log(log_path, f"{tag}: dropped views {dropped}")
            pairs = [record["pair_id"] for record in records]
            temp.write_text("".join(json.dumps(record) + "\n" for record in records))
            run([PY, str(WORK / "src/liverefiner/cache_latents.py"),
                 "--manifest", temp, "--output-root", cache_root], env, log_path)
            validate(pairs, split, log_path)
            run([PY, str(WORK / "src/liverefiner/v4_qc_panel.py"),
                 "--manifest", temp, "--output", ROOT / "qc" / split / f"{tag}.jpg",
                 "--frames", "0,10,20", "--rows", str(len(records))], env, log_path)
            cleanup_clip(clip, pairs)
            with done_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"tag": tag, "pairs": pairs, "dropped_views": dropped,
                                         "elapsed_sec": round(time.time() - started, 1)}) + "\n")
            log(log_path, f"done {tag} {round(time.time() - started)}s")
        except Exception as error:
            log(log_path, f"FAILED {tag} {round(time.time() - started)}s: {error}")
            failure = ROOT / "logs" / "step2_failures.jsonl"
            with failure.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"tag": tag, "error": str(error),
                                         "elapsed_sec": round(time.time() - started, 1)}) + "\n")
    print(f"worker {args.index} finished", flush=True)


if __name__ == "__main__":
    main()
