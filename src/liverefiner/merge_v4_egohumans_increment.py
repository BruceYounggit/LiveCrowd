#!/usr/bin/env python3
"""Audit then merge the EgoHumans v4 increment into cache_train."""
import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import torch

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from liverefiner.contracts import (assert_no_gt_leak, build_y_blocks,
                                   validate_cached_pair)

ROOT = WORK / "outputs/liverefiner/v4_dataset_fg_roi"
LATENTS = ROOT / "latents" / "train"
TARGET = ROOT / "cache_train" / "train"
MANIFESTS = ROOT / "manifests"
DOMAIN = "v4_gray128_roi_832x480"
TENSOR_KEYS = ("z_gt", "z_coarse", "z_depth", "z_normal", "z_inst")


def load_increment():
    rows = {}
    for path in sorted(MANIFESTS.glob("ego_*.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            rows.setdefault(record["pair_id"], record)
    return rows


def contract_audit(record, latent_path):
    payload = torch.load(latent_path, map_location="cpu", weights_only=True)
    for key in TENSOR_KEYS:
        if tuple(payload[key].shape) != (48, 6, 30, 52):
            raise AssertionError(f"{record['pair_id']}: {key} shape {tuple(payload[key].shape)}")
        if not bool(torch.isfinite(payload[key].float()).all()):
            raise AssertionError(f"{record['pair_id']}: {key} non-finite")
    ref = record["ref_file_path"]
    pair = {
        "ref_file_path": ref,
        "start_file_path": ref if record["view_type"] == "same_view" else None,
        "target_gt_path": ref,
        "view_type": record["view_type"],
    }
    batched = {key: payload[key][None].float() for key in
               ("z_gt", "z_coarse", "z_depth", "z_normal", "z_inst", "z_ref_i0",
                "y_inpaint", "fg_mask_latent")}
    batched["prompt_embeds"] = payload["prompt_embeds"][None].float()
    validate_cached_pair(pair, **batched, prompt_lengths=payload.get("prompt_lengths"))
    y = build_y_blocks(record["view_type"], batched["z_coarse"], batched["y_inpaint"])
    assert_no_gt_leak(y, batched["z_gt"])
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    rows = load_increment()
    errors, stats = [], {"pairs": len(rows), "view_types": Counter(),
                         "sequences": Counter(), "crop_linear": []}
    for pair_id, record in sorted(rows.items()):
        if record.get("split") != "train":
            errors.append(f"{pair_id}: split={record.get('split')}")
        if tuple(record.get("resolution") or ()) != (832, 480):
            errors.append(f"{pair_id}: resolution {record.get('resolution')}")
        latent = LATENTS / f"{pair_id}.pt"
        if not latent.exists():
            errors.append(f"{pair_id}: missing latent")
            continue
        try:
            contract_audit(record, latent)
        except Exception as error:  # noqa: BLE001
            errors.append(f"{pair_id}: {error}")
            continue
        stats["view_types"][record["view_type"]] += 1
        stats["sequences"][record["sequence"]] += 1
        scale = record.get("crop_scale")
        if scale:
            stats["crop_linear"].append(float((scale[0] * scale[1]) ** 0.5))

    existing = {path.stem for path in TARGET.glob("*.pt")}
    collisions = sorted(existing & set(rows))
    if collisions:
        errors.append(f"collisions with cache_train: {collisions[:5]}")
    if stats["crop_linear"]:
        ordered = sorted(stats["crop_linear"])
        stats["crop_linear"] = {"count": len(ordered), "mean": sum(ordered) / len(ordered),
                                "min": ordered[0], "median": ordered[len(ordered) // 2],
                                "max": ordered[-1]}
    stats["view_types"] = dict(stats["view_types"])
    stats["sequences"] = dict(sorted(stats["sequences"].items()))
    summary = {"status": "pass" if not errors else "fail", "errors": errors, **stats}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if errors or not args.apply:
        return 0 if not errors else 1

    TARGET.mkdir(parents=True, exist_ok=True)
    merged = []
    for pair_id, record in sorted(rows.items()):
        source = LATENTS / f"{pair_id}.pt"
        destination = TARGET / f"{pair_id}.pt"
        if not destination.exists():
            shutil.copy2(source, destination)
        torch.load(destination, map_location="cpu", weights_only=True)
        row = dict(record)
        row["domain"] = DOMAIN
        row["original_domain"] = record.get("domain")
        row["cache_path"] = str(destination)
        row["cache_bytes"] = destination.stat().st_size
        row["source_latent"] = str(source)
        row["target_gt_path"] = record["ref_file_path"]
        row["start_file_path"] = record["ref_file_path"] if record["view_type"] == "same_view" else None
        merged.append(row)
    (MANIFESTS / "manifest_egohumans.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in merged))

    parts = []
    for name in ("manifest_harmony4d.jsonl", "manifest_thuman21.jsonl",
                 "manifest_egohumans.jsonl"):
        parts += [line for line in (MANIFESTS / name).read_text().splitlines() if line.strip()]
    (MANIFESTS / "train_manifest.jsonl").write_text("".join(line + "\n" for line in parts))
    print(json.dumps({"merged": len(merged), "train_manifest": len(parts),
                      "cache_train_gb": round(
                          sum(p.stat().st_size for p in TARGET.glob("*.pt")) / 1e9, 2)},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
