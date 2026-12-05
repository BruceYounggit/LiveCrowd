#!/usr/bin/env python3
"""Orchestrate v4 THuman2.1 orbit batches: build singles, compose duals, convert, cache."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

WORK = Path("/mnt/d/yunfei/LiveCrowd")
PY = "/root/miniconda3/envs/lhmpp/bin/python"
ROOT = WORK / "outputs/liverefiner/v4_dataset_fg_roi"
ORBITS = ROOT / "thuman/orbits_single"
DUALS = ROOT / "thuman/orbits_dual"
PLANS = ROOT / "plans"
SMOKE = {"0501", "0502"}


def shard(values, count):
    return [values[index::count] for index in range(count)]


def build(args):
    split = json.loads((WORK / "outputs/thuman21_refiner/split_manifest.json").read_text())
    pool = [subject for subject in sorted(split["train"])
            if subject not in set(split["val"]) and subject not in SMOKE]
    if args.count > len(pool):
        raise ValueError("not enough THuman subjects")
    stride = len(pool) / args.count
    chosen = [pool[int(index * stride)] for index in range(args.count)]
    (PLANS / "thuman_singles.json").write_text(json.dumps(chosen))
    gpus = [item for item in args.gpus.split(",") if item]
    procs = []
    for index, group in enumerate(shard(chosen, len(gpus))):
        root = ORBITS / f"shard_{index}"
        root.mkdir(parents=True, exist_ok=True)
        group = [subject for subject in group
                 if not (root / f"thuman21_{subject}_orbit" / "metadata.json").exists()]
        if not group:
            print("skip", index, "complete", flush=True)
            continue
        env = os.environ.copy()
        env.update({"CUDA_VISIBLE_DEVICES": gpus[index],
                    "CUDA_HOME": "/usr/local/cuda-12.4",
                    "PATH": "/usr/local/cuda-12.4/bin:" + env.get("PATH", ""),
                    "TORCH_CUDA_ARCH_LIST": "8.9",
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
        log = (ROOT / "logs" / f"thuman_singles_shard{index}.log").open("a", encoding="utf-8")
        command = [PY, "-u", str(WORK / "src/liverefiner/build_thuman_orbits.py"),
                   "--output-root", str(root), "--subjects", ",".join(group)]
        print("launch", gpus[index], len(group), flush=True)
        procs.append((subprocess.Popen(command, env=env, stdout=log,
                                       stderr=subprocess.STDOUT), log))
    failed = 0
    for proc, log in procs:
        if proc.wait() != 0:
            failed += 1
        log.close()
    print(json.dumps({"subjects": len(chosen), "shards": len(procs), "failed": failed}))


def metadata_manifest():
    rows = []
    for path in sorted(ORBITS.glob("shard_*/*/metadata.json")):
        record = json.loads(path.read_text())
        rows.append({"pair_id": record["pair_id"],
                     "gt_rgb_dir": record["gt_rgb_dir"],
                     "dir": str(path.parent)})
    return rows


def dual(args):
    rows = metadata_manifest()
    if len(rows) < 2:
        raise ValueError("no single orbits found")
    singles = ROOT / "logs/thuman_singles_manifest.jsonl"
    singles.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = ROOT / "logs/thuman_dual_manifest.jsonl"
    out.unlink(missing_ok=True)
    command = [PY, str(WORK / "src/liverefiner/make_dual_thuman_pairs.py"),
               "--pair-root", ORBITS, "--pair-manifest", singles,
               "--output-root", DUALS, "--manifest", out,
               "--count", args.count]
    subprocess.run([str(part) for part in command], check=True)
    print(json.dumps({"singles": len(rows), "duals": args.count}))


def convert(args):
    outcomes = {}
    for layout, manifest in (("singles", ROOT / "logs/thuman_singles_manifest.jsonl"),
                             ("duals", ROOT / "logs/thuman_dual_manifest.jsonl")):
        if not manifest.exists():
            continue
        command = [PY, str(WORK / "src/liverefiner/v4_build_roi_cache.py"),
                   "--layout", "thuman", "--pair-manifest", manifest,
                   "--dataset", "THuman2.1", "--split", "train"]
        subprocess.run([str(part) for part in command], check=True)
        outcomes[layout] = True
    print(json.dumps(outcomes))


def prune(args):
    command = [PY, str(WORK / "src/liverefiner/v4_build_roi_cache.py"),
               "--prune-cached", str(ROOT / "cache_train")]
    subprocess.run([str(part) for part in command], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("build", "dual", "convert", "prune"))
    parser.add_argument("--count", type=int, default=150)
    parser.add_argument("--gpus", default="0,1")
    args = parser.parse_args()
    PLANS.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    {"build": build, "dual": dual, "convert": convert, "prune": prune}[args.mode](args)


if __name__ == "__main__":
    main()
