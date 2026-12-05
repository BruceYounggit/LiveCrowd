#!/usr/bin/env python3
"""Audit the v4 fg+ROI dataset: cache contracts, pair metadata, splits, disk."""
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from liverefiner.contracts import (assert_no_gt_leak, build_y_blocks,
                                   validate_cached_pair)

ROOT = WORK / "outputs/liverefiner/v4_dataset_fg_roi"
CACHES = {"train": ROOT / "cache_train", "val": ROOT / "cache_val",
          "test": ROOT / "cache_test"}
LATENT_SHAPE = (48, 6, 30, 52)
TENSOR_KEYS = ("z_gt", "z_coarse", "z_depth", "z_normal", "z_inst")


def audit_cache_pair(record, path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    for key in TENSOR_KEYS:
        if tuple(payload[key].shape) != LATENT_SHAPE:
            raise AssertionError(f"{record['pair_id']}: {key} shape {tuple(payload[key].shape)}")
        if not bool(torch.isfinite(payload[key].float()).all()):
            raise AssertionError(f"{record['pair_id']}: {key} non-finite")
    batched = {key: payload[key][None].float() for key in
               ("z_gt", "z_coarse", "z_depth", "z_normal", "z_inst", "z_ref_i0",
                "y_inpaint", "fg_mask_latent")}
    batched["prompt_embeds"] = payload["prompt_embeds"][None].float()
    validate_cached_pair(record, **batched,
                         prompt_lengths=payload.get("prompt_lengths"))
    y = build_y_blocks(record["view_type"], batched["z_coarse"], batched["y_inpaint"])
    assert_no_gt_leak(y, batched["z_gt"])
    return payload


def audit_pair_records():
    stats = {"pairs": 0, "frames_ok": 0, "frames_bad": [], "mask_dirs_bad": [],
             "pruned_dirs": 0, "collapsed_views": 0, "inst_separated": 0, "iou": [],
             "uncovered": [], "roi_linear": [], "head_proxy_gain": [], "domains": Counter(),
             "resolutions": Counter()}
    for path in sorted((ROOT / "logs").glob("pairs_*.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            stats["pairs"] += 1
            if record.get("frames") == 21:
                stats["frames_ok"] += 1
            else:
                stats["frames_bad"].append(record["pair_id"])
            for key in ("gt_rgb_dir", "fg_mask_dir", "coarse_rgb_dir"):
                directory = record.get(key)
                if not directory:
                    continue
                if not Path(directory).exists():
                    stats["pruned_dirs"] += 1
                    continue
                count = sum(1 for _ in Path(directory).glob("*.png"))
                if count != 21:
                    stats["mask_dirs_bad"].append(f"{record['pair_id']}:{key}={count}")
            collapse = record.get("sam2_collapse") or {}
            stats["collapsed_views"] += len(collapse.get("collapsed") or [])
            stats["inst_separated"] += int(collapse.get("inst_separated") or 0)
            mask_stats = collapse.get("mask_stats") or {}
            if "mean_iou_vs_alpha" in mask_stats:
                stats["iou"].append(float(mask_stats["mean_iou_vs_alpha"]))
            if "alpha_uncovered_fraction" in mask_stats:
                stats["uncovered"].append(float(mask_stats["alpha_uncovered_fraction"]))
            roi = record.get("roi") or {}
            linear = roi.get("fg_linear_magnification_vs_full")
            if linear:
                stats["roi_linear"].append(float((linear[0] * linear[1]) ** 0.5))
            if roi.get("head_proxy_px_full_mean") and roi.get("head_proxy_px_roi_mean"):
                stats["head_proxy_gain"].append(
                    float(roi["head_proxy_px_roi_mean"]) / float(roi["head_proxy_px_full_mean"]))
            if record.get("domain"):
                stats["domains"][record["domain"]] += 1
            if record.get("resolution"):
                stats["resolutions"][tuple(record["resolution"])] += 1
    return stats


def summarize(values):
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    return {"count": n, "mean": sum(ordered) / n, "min": ordered[0],
            "p10": ordered[max(0, int(0.1 * (n - 1)))],
            "median": ordered[n // 2],
            "p90": ordered[min(n - 1, int(0.9 * (n - 1)))], "max": ordered[-1]}


def cache_section(split):
    manifest = CACHES[split] / "cache_manifest.jsonl"
    if not manifest.exists():
        return {"pairs": 0, "missing": [], "errors": []}
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    views = Counter()
    datasets = Counter()
    missing, errors = [], []
    audited = 0
    for record in rows:
        path = Path(record["cache_path"])
        if not path.exists():
            missing.append(record["pair_id"])
            continue
        try:
            audit_cache_pair(record, path)
        except Exception as error:  # noqa: BLE001 - collect every failing pair
            errors.append({"pair_id": record["pair_id"], "error": str(error)[:300]})
            continue
        audited += 1
        views[(record.get("dataset"), record["view_type"])] += 1
        datasets[record.get("dataset")] += 1
    return {"pairs": len(rows), "audited": audited, "missing": missing,
            "errors": errors, "dataset_counts": dict(datasets),
            "view_type_by_dataset": {f"{k[0]}/{k[1]}": v for k, v in views.items()}}


def dir_bytes(path):
    total = 0
    for base, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(base, name))
            except OSError:
                pass
    return total


def main():
    result = {
        "pair_records": None,
        "caches": {},
        "split_isolation": {},
        "disk": {},
    }
    pairs = audit_pair_records()
    result["pair_records"] = {
        "pairs": pairs["pairs"],
        "frames_21": pairs["frames_ok"],
        "frames_bad": pairs["frames_bad"],
        "mask_dir_issues": pairs["mask_dirs_bad"],
        "pruned_dirs": pairs["pruned_dirs"],
        "collapsed_views": pairs["collapsed_views"],
        "inst_separated": pairs["inst_separated"],
        "iou_vs_alpha": summarize(pairs["iou"]),
        "alpha_uncovered_fraction": summarize(pairs["uncovered"]),
        "roi_linear_magnification": summarize(pairs["roi_linear"]),
        "head_proxy_gain": summarize(pairs["head_proxy_gain"]),
        "domains": dict(pairs["domains"]),
        "resolutions": {str(k): v for k, v in pairs["resolutions"].items()},
    }
    for split in CACHES:
        result["caches"][split] = cache_section(split)

    def ids(split):
        manifest = CACHES[split] / "cache_manifest.jsonl"
        if not manifest.exists():
            return set()
        return {json.loads(line)["pair_id"] for line in manifest.read_text().splitlines()
                if line.strip()}

    train_ids, val_ids, test_ids = ids("train"), ids("val"), ids("test")
    train_datasets = Counter()
    train_ego_sequences = Counter()
    train_manifest = CACHES["train"] / "cache_manifest.jsonl"
    if train_manifest.exists():
        for line in train_manifest.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                train_datasets[record.get("dataset")] += 1
                if record.get("dataset") == "egohumans":
                    train_ego_sequences[record.get("sequence")] += 1
    forbidden_ego = sorted(name for name in train_ego_sequences
                           if str(name).startswith("02_legoassemble"))
    result["split_isolation"] = {
        "train_val_overlap": sorted(train_ids & val_ids)[:20],
        "train_test_overlap": sorted(train_ids & test_ids)[:20],
        "val_test_overlap": sorted(val_ids & test_ids)[:20],
        "train_datasets": dict(train_datasets),
        "train_egohumans_sequences": dict(sorted(train_ego_sequences.items())),
        "train_egohumans_test_sequence_leak": forbidden_ego,
    }

    usage = shutil.disk_usage("/mnt/d")
    result["disk"] = {
        "free_gb": round(usage.free / 1e9, 1),
        "total_gb": round(usage.total / 1e9, 1),
        "dataset_dir_gb": {name: round(dir_bytes(ROOT / name) / 1e9, 2)
                           for name in ("cache_train", "cache_val", "cache_test", "pairs",
                                        "dynamic", "thuman", "qc") if (ROOT / name).exists()},
    }

    failures = (
        len(result["pair_records"]["frames_bad"])
        + len(result["pair_records"]["mask_dir_issues"])
        + sum(len(result["caches"][s]["errors"]) + len(result["caches"][s]["missing"])
              for s in result["caches"])
        + len(result["split_isolation"]["train_val_overlap"])
        + len(result["split_isolation"]["train_test_overlap"])
        + len(result["split_isolation"]["val_test_overlap"])
        + len(result["split_isolation"]["train_egohumans_test_sequence_leak"])
    )
    result["status"] = "pass" if failures == 0 else "fail"
    result["failures"] = failures
    (ROOT / "v4_dataset_audit.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
