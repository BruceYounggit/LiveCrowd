#!/usr/bin/env python3
"""Shard a V4 pair manifest and cache latents on several GPUs, then merge."""
import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORK = Path("/mnt/d/yunfei/LiveCrowd")
PY = "/root/miniconda3/envs/lhmpp/bin/python"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--manifest-dir", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--gpus", default="0,2,3,6,7")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    records = []
    if args.manifest:
        records += [json.loads(line) for line in args.manifest.read_text(
            encoding="utf-8").splitlines() if line.strip()]
    if args.manifest_dir:
        for path in sorted(args.manifest_dir.glob("*.jsonl")):
            records += [json.loads(line) for line in path.read_text(
                encoding="utf-8").splitlines() if line.strip()]
    seen, unique = set(), []
    for record in records:
        key = record["pair_id"]
        if key in seen:
            continue
        seen.add(key)
        unique.append(record)
    if not unique:
        raise ValueError("empty manifest")
    gpus = [item for item in args.gpus.split(",") if item]
    workers = args.workers or len(gpus)
    shards = [[] for _ in range(workers)]
    for index, record in enumerate(unique):
        shards[index % workers].append(record)
    args.output_root.mkdir(parents=True, exist_ok=True)
    started = time.time()

    def run(index):
        shard_dir = args.output_root / f"shard_{index}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        manifest = shard_dir / "manifest.jsonl"
        manifest.write_text("".join(json.dumps(record) + "\n" for record in shards[index]),
                            encoding="utf-8")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpus[index % len(gpus)]
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        log = (args.output_root / f"shard_{index}.log").open("a", encoding="utf-8")
        try:
            subprocess.run([PY, "-u", str(WORK / "src/liverefiner/cache_latents.py"),
                            "--manifest", str(manifest),
                            "--output-root", str(shard_dir),
                            "--force"], cwd=WORK, env=env, check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        finally:
            log.close()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, range(workers)))
    merged = []
    for index in range(workers):
        path = args.output_root / f"shard_{index}/cache_manifest.jsonl"
        if path.exists():
            merged += [json.loads(line) for line in path.read_text(
                encoding="utf-8").splitlines() if line.strip()]
    (args.output_root / "cache_manifest.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in merged), encoding="utf-8")
    summary = {"pairs": len(unique), "cached": len(merged), "workers": workers,
               "elapsed_sec": time.time() - started,
               "missing": [record["pair_id"] for record in unique
                           if record["pair_id"] not in {row["pair_id"] for row in merged}]}
    (args.output_root / "cache_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
