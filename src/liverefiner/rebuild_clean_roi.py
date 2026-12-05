#!/usr/bin/env python3
"""Rebuild Harmony4D ROI pairs from cleaned masks into a separate dataset root.

Only the train split is rebuilt; the frozen val/test caches stay untouched so the
retrained model stays comparable with the frozen V4 run.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

WORK = Path("/mnt/d/yunfei/LiveCrowd")
PY = "/root/miniconda3/envs/sam2/bin/python"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--clean-mask-root", type=Path, required=True)
    parser.add_argument("--max-ignore-ratio", type=float, default=0.15)
    parser.add_argument("--splits", default="train")
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args()

    records = json.loads(args.spec.read_text())
    wanted = set(args.splits.split(","))
    manifest = args.manifest or args.output_root / "manifests" / "manifest_harmony4d.jsonl"
    results = []
    for record in records:
        if record["split"] not in wanted:
            continue
        command = [PY, "-u", str(WORK / "src/liverefiner/v4_build_roi_cache.py"),
                   "--layout", "dynamic",
                   "--clip", record["clip"],
                   "--dataset", "harmony4d",
                   "--sequence", record["sequence"],
                   "--split", record["split"],
                   "--views", "camA,camB,camC,camD",
                   "--window-start", str(record["window_start"]),
                   "--output-root", str(args.output_root),
                   "--clean-mask-root", str(args.clean_mask_root),
                   "--max-ignore-ratio", str(args.max_ignore_ratio),
                   "--manifest", str(manifest)]
        done = subprocess.run(command, cwd=WORK, capture_output=True, text=True)
        name = Path(record["clip"]).name
        if done.returncode != 0:
            print(f"FAILED {name}: {done.stderr.strip().splitlines()[-1:]}", flush=True)
            results.append({"clip": name, "status": "error"})
            continue
        tail = [line for line in done.stdout.splitlines() if line.startswith("[")]
        payload = {}
        decoder = json.JSONDecoder()
        for index, char in enumerate(done.stdout):
            if char != "[":
                continue
            try:
                candidate, _ = decoder.raw_decode(done.stdout[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, list) and candidate:
                payload = candidate
        status = payload[0].get("status") if payload else "unknown"
        print(f"{name}: {status}", flush=True)
        results.append({"clip": name, "status": status})
    summary = {"clips": len(results),
               "ok": sum(1 for r in results if r["status"] == "ok"),
               "skipped_ignore_gate": sum(1 for r in results
                                          if r["status"] == "skipped_ignore_gate"),
               "error": sum(1 for r in results if r["status"] == "error")}
    print(json.dumps(summary, indent=2))
    return 0 if summary["error"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
