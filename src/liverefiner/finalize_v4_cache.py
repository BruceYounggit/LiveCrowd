#!/usr/bin/env python3
"""Validate finished v4 caches and emit merged cache manifests plus a summary."""
import argparse
import json
import sys
from pathlib import Path

import torch

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
ROOT = WORK / "outputs/liverefiner/v4_dataset_fg_roi"
CACHES = {"train": ROOT / "cache_train", "val": ROOT / "cache_val",
          "test": ROOT / "cache_test"}


def check(record, cache_path):
    payload = torch.load(cache_path, map_location="cpu", weights_only=True)
    for key, channels in (("z_gt", 48), ("z_coarse", 48), ("y_inpaint", 100)):
        tensor = payload[key]
        if tuple(tensor.shape) != (channels, 6, 30, 52):
            raise AssertionError(f"{record['pair_id']}: {key} shape {tuple(tensor.shape)}")
        if not bool(torch.isfinite(tensor.float()).all()):
            raise AssertionError(f"{record['pair_id']}: {key} non-finite")
    return {"pair_id": record["pair_id"], "split": record["split"],
            "dataset": record.get("dataset"), "view_type": record["view_type"],
            "cache_path": str(cache_path),
            "cache_bytes": cache_path.stat().st_size}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", type=Path, default=ROOT / "manifests")
    args = parser.parse_args()
    summary = {}
    for manifest in sorted(args.manifest_dir.glob("manifest_*.jsonl")):
        if manifest.name == "train_manifest.jsonl":
            continue
        rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
        by_split = {}
        for record in rows:
            split = record["split"]
            root = CACHES[split]
            path = root / split / f"{record['pair_id']}.pt"
            if not path.exists():
                by_split.setdefault("missing", []).append(record["pair_id"])
                continue
            entry = check(record, path)
            by_split.setdefault(split, []).append({**record, **entry, "status": "written"})
        for split, entries in by_split.items():
            if split == "missing":
                continue
            root = CACHES[split]
            merged = root / "cache_manifest.jsonl"
            existing = []
            if merged.exists():
                existing = [json.loads(line) for line in merged.read_text().splitlines()
                            if line.strip()]
            seen = {row["pair_id"] for row in existing}
            existing += [row for row in entries if row["pair_id"] not in seen]
            merged.write_text("".join(json.dumps(row) + "\n" for row in existing))
        summary[manifest.name] = {split: len(items) if isinstance(items, list) else items
                                  for split, items in by_split.items()}
    total = 0
    for split, root in CACHES.items():
        rows = [json.loads(line) for line in (root / "cache_manifest.jsonl").read_text().splitlines()
                if line.strip()] if (root / "cache_manifest.jsonl").exists() else []
        size = sum(row.get("cache_bytes", 0) for row in rows)
        summary[f"cache_{split}"] = {"pairs": len(rows), "bytes": size}
        total += len(rows)
    summary["total_pairs"] = total
    (ROOT / "logs" / "cache_finalize.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
