#!/usr/bin/env python3
"""Build V4 FG-ROI pairs: pure-128 gray foreground + 832x480 crowd ROI crop.

Source layouts:
* dynamic: a reconstructed 21-frame clip with gt/{cam},
  liverefiner_conditions/{cam}/{coarse,instance,instance_id,depth,normal} and
  masks_sam2_{cam}/frames. Person masks come from SAM2 unions; frames flagged
  as collapsed are repaired with SMPL-X exclusive prompts or the view is dropped.
* thuman: single-subject orbit pairs or two-subject occlusion composites with
  gt_rgb/coarse_rgb/depth/normal/instance/fg_mask/source_rgb.png.

Every pair is resized to the same 832x480 domain (10% ROI margin, 16:9 pad) and
records the foreground/face-proxy pixel magnification against the full frame in
both image and Wan VAE latent space (16x spatial). Manifests stay modular:
manifest_harmony4d.jsonl, manifest_thuman21.jsonl, merged train_manifest.jsonl.

--prune-cached validates finished .pt caches and removes the large temporary
PNG pair frames of train windows after the cache is verified.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
OUTPUT = WORK / "outputs/liverefiner/v4_dataset_fg_roi"
PAIRS = OUTPUT / "pairs"
MANIFESTS = OUTPUT / "manifests"
SHARED = OUTPUT / "_shared"
GRAY = 128.0
TARGET_W, TARGET_H = 832, 480
LATENT_STRIDE = 16
DISK_FLOOR_GB = 150
SAM2_PY = "/root/miniconda3/envs/sam2/bin/python"


def configure_output(root):
    global OUTPUT, PAIRS, MANIFESTS, SHARED
    OUTPUT = Path(root)
    PAIRS = OUTPUT / "pairs"
    MANIFESTS = OUTPUT / "manifests"
    SHARED = OUTPUT / "_shared"


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def write_rgb(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))


def read_mask(path, close=True):
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    mask = (mask > 127).astype(np.uint8)
    if close:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return mask


def numbered(directory):
    paths = sorted(Path(directory).glob("*.png"))
    return [path for path in paths if path.stem.isdigit()]


def free_gb():
    return shutil.disk_usage("/mnt/d").free / 1e9


def disk_guard(where):
    available = free_gb()
    if available < DISK_FLOOR_GB:
        status = {"paused": True, "free_gb": round(available, 1), "at": where,
                  "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        (OUTPUT / "PAUSED_DISK.json").write_text(json.dumps(status, indent=2))
        raise SystemExit(f"free disk {available:.1f} GB < {DISK_FLOOR_GB} GB at {where}")


def expand_to_aspect(x0, y0, x1, y1, width, height, margin, aspect=16 / 9):
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    w, h = (x1 - x0) * (1 + 2 * margin), (y1 - y0) * (1 + 2 * margin)
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    w, h = min(w, width), min(h, height)
    if w / h > aspect:
        w = h * aspect
    else:
        h = w / aspect
    w, h = int(round(w)), int(round(h))
    w -= w % 2
    h -= h % 2
    x0 = int(round(cx - w / 2))
    y0 = int(round(cy - h / 2))
    x0 = max(0, min(width - w, x0))
    y0 = max(0, min(height - h, y0))
    return x0, y0, x0 + w, y0 + h


def crop_box(masks, margin):
    union = np.zeros_like(masks[0], bool)
    for mask in masks:
        union |= mask > 0
    ys, xs = np.where(union)
    if len(xs) == 0:
        raise ValueError("empty crowd mask")
    return expand_to_aspect(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1,
                            masks[0].shape[1], masks[0].shape[0], margin)


def resize_rgb(image, width, height):
    if image.shape[:2] == (height, width):
        return image
    interp = cv2.INTER_CUBIC if image.shape[1] < width else cv2.INTER_AREA
    return cv2.resize(image, (width, height), interpolation=interp)


def resize_gray(image, width, height):
    if image.shape[:2] == (height, width):
        return image
    interp = cv2.INTER_LINEAR if image.shape[1] < width else cv2.INTER_AREA
    return cv2.resize(image, (width, height), interpolation=interp)


def resize_mask(mask, width, height):
    if mask.dtype == bool:
        mask = mask.astype(np.uint8)
    if mask.shape[:2] == (height, width):
        return mask
    return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)


def roi_stats(full_mask, box, full_wh, out_wh):
    x0, y0, x1, y1 = box
    width, height = full_wh
    out_w, out_h = out_wh
    scale_x = out_w / (x1 - x0)
    scale_y = out_h / (y1 - y0)
    full_scale_x = out_w / width
    full_scale_y = out_h / height
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        full_mask.astype(np.uint8), 8)
    heads_full, heads_roi = [], []
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] < 200:
            continue
        heads_full.append(0.18 * stats[index, cv2.CC_STAT_HEIGHT])
        heads_roi.append(0.18 * stats[index, cv2.CC_STAT_HEIGHT] * scale_y)
    return {
        "crop_box_xyxy": [int(x0), int(y0), int(x1), int(y1)],
        "crop_scale_xy": [float(scale_x), float(scale_y)],
        "full_frame_scale_xy": [float(full_scale_x), float(full_scale_y)],
        "fg_linear_magnification_vs_full": [float(scale_x / full_scale_x),
                                            float(scale_y / full_scale_y)],
        "latent_wh": [out_w // LATENT_STRIDE, out_h // LATENT_STRIDE],
        "latent_linear_magnification_vs_full": [float(scale_x / full_scale_x),
                                                float(scale_y / full_scale_y)],
        "fg_pixels_full": int(full_mask.sum()),
        "fg_area_fraction_full": float(full_mask.sum() / (width * height)),
        "head_proxy_px_full_mean": float(np.mean(heads_full)) if heads_full else 0.0,
        "head_proxy_px_roi_mean": float(np.mean(heads_roi)) if heads_roi else 0.0,
        "note": "head proxy = top 18% of each component bbox; uniform scale",
    }


def two_person_overlap(mask_a, mask_b):
    union = int((mask_a | mask_b).sum())
    return float((mask_a & mask_b).sum() / max(union, 1))


def collapse_audit(clip, cam, persons, frames):
    sam_dir = clip / f"masks_sam2_{cam}/frames"
    inst_dir = clip / f"liverefiner_conditions/{cam}/instance_id"
    result = {"checked": 0, "collapsed": [], "inst_separated": 0}
    if len(persons) < 2:
        return result
    for frame in range(frames):
        masks = []
        for index, _ in enumerate(persons):
            image = cv2.imread(str(sam_dir / f"{frame:05d}_person_{index}.png"),
                               cv2.IMREAD_GRAYSCALE)
            masks.append(None if image is None else image > 127)
        instance = cv2.imread(str(inst_dir / f"{frame:05d}.png"), cv2.IMREAD_GRAYSCALE)
        if any(mask is None for mask in masks) or instance is None:
            continue
        sam_iou = two_person_overlap(masks[0], masks[1])
        own_a, own_b = instance == 1, instance == 2
        union = int((own_a | own_b).sum())
        inst_iou = float((own_a & own_b).sum() / max(union, 1))
        result["checked"] += 1
        if sam_iou > 0.85 and inst_iou < 0.35:
            result["collapsed"].append(frame)
            result["inst_separated"] += 1
    return result


def run_repair(clip, cam, persons, frames, log):
    tasks = OUTPUT / "logs" / f"repair_{clip.name}_{cam}.json"
    tasks.parent.mkdir(parents=True, exist_ok=True)
    tasks.write_text(json.dumps([{"clip": str(clip), "cam": cam,
                                  "persons": persons, "frames": frames}]))
    subprocess.run([SAM2_PY, "-u", str(WORK / "src/liverefiner/repair_sam2_collapse.py"),
                    "--tasks", str(tasks)], cwd=WORK, stdout=log,
                   stderr=subprocess.STDOUT, check=True)
    repaired, failed = [], []
    for frame in frames:
        path = clip / f"masks_sam2_{cam}/frames_repaired/{frame:05d}_union.png"
        (repaired if path.exists() else failed).append(frame)
    return repaired, failed


def load_sam2_frame(clip, cam, frame, repaired_set):
    path = clip / f"masks_sam2_{cam}/frames_repaired/{frame:05d}_union.png"
    if frame in repaired_set and path.exists():
        return read_mask(path)
    path = clip / f"masks_sam2_{cam}/frames/{frame:05d}_union.png"
    return read_mask(path) if path.exists() else None


def load_alpha_frame(clip, cam, frame):
    path = clip / f"liverefiner_conditions/{cam}/coarse/alpha_{frame:05d}.png"
    alpha = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if alpha is None:
        raise FileNotFoundError(path)
    return cv2.morphologyEx((alpha > 127).astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((3, 3), np.uint8)) > 0


def repaired_still_collapsed(clip, cam, frames, persons):
    if len(persons) < 2:
        return []
    remaining = []
    for frame in frames:
        masks = []
        for index, _ in enumerate(persons):
            image = cv2.imread(str(clip / f"masks_sam2_{cam}/frames_repaired/"
                                         f"{frame:05d}_person_{index}.png"),
                               cv2.IMREAD_GRAYSCALE)
            if image is None:
                masks = None
                break
            masks.append(image > 127)
        if masks and two_person_overlap(masks[0], masks[1]) > 0.85:
            remaining.append(frame)
    return remaining


def clean_ignore_gate(clean_mask_root, clip, cam, frames, threshold, alpha_dir=None):
    if clean_mask_root is None:
        return None
    ignore_dir = clean_mask_root / clip.name / cam / "m_ignore"
    if alpha_dir is None:
        alpha_dir = clip / "liverefiner_conditions" / cam / "coarse"
    ignore_area, alpha_area, per_frame = 0, 0, []
    for frame in frames:
        ignore_path = ignore_dir / f"{frame:05d}.png"
        alpha_path = alpha_dir / f"alpha_{frame:05d}.png"
        if not ignore_path.exists():
            raise FileNotFoundError(ignore_path)
        ignore = read_mask(ignore_path, close=False) > 0
        alpha = read_mask(alpha_path, close=False) > 0
        frame_ignore, frame_alpha = int(ignore.sum()), int(alpha.sum())
        ignore_area += frame_ignore
        alpha_area += frame_alpha
        per_frame.append(round(frame_ignore / max(frame_alpha, 1), 6))
    ratio = ignore_area / max(alpha_area, 1)
    return {"ignore_ratio": round(ratio, 6),
            "max_frame_ignore_ratio": max(per_frame) if per_frame else 0.0,
            "per_frame_ignore_ratio": per_frame,
            "threshold": threshold, "skip": ratio > threshold}


def load_clean_masks(clean_mask_root, clip, cam, frames):
    vis_dir = clean_mask_root / clip.name / cam / "m_vis"
    masks = []
    for frame in range(frames):
        path = vis_dir / f"{frame:05d}.png"
        if not path.exists():
            raise FileNotFoundError(path)
        masks.append(read_mask(path, close=False))
    return masks


def choose_masks(clip, cam, frames, repaired):
    sam2 = [load_sam2_frame(clip, cam, frame, repaired) for frame in range(frames)]
    alpha = [load_alpha_frame(clip, cam, frame) for frame in range(frames)]
    has_sam2 = all(mask is not None for mask in sam2)
    if has_sam2:
        ious = [float((a & b).sum() / max((a | b).sum(), 1))
                for a, b in zip(sam2, alpha)]
        uncovered = [float((b & ~a).sum() / max(b.sum(), 1))
                     for a, b in zip(sam2, alpha)]
        mean_iou, mean_uncovered = float(np.mean(ious)), float(np.mean(uncovered))
        if mean_iou >= 0.5 and mean_uncovered <= 0.15:
            return sam2, "sam2_repaired" if repaired else "sam2", {
                "mean_iou_vs_alpha": mean_iou, "alpha_uncovered_fraction": mean_uncovered}
        return alpha, "alpha_sam2_low_overlap", {
            "mean_iou_vs_alpha": mean_iou, "alpha_uncovered_fraction": mean_uncovered}
    return alpha, "alpha", {"mean_iou_vs_alpha": None, "alpha_uncovered_fraction": None}


def write_manifest(path, records):
    existing = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing.add(json.loads(line)["pair_id"])
    fresh = [record for record in records if record["pair_id"] not in existing]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for record in fresh:
            handle.write(json.dumps(record) + "\n")
    return len(fresh)


def convert_dynamic(clip, views, manifest, dataset, sequence, split, width, height,
                    margin, sam2_log, window_start=None, allow_drop=True,
                    clean_mask_root=None, max_ignore_ratio=0.15):
    cams = json.loads((clip / "gt/cameras.json").read_text())["cams"]
    view_tags = [tag for tag in views if tag in cams]
    if not view_tags:
        raise ValueError(f"{clip} has no requested views")
    frames = len(numbered(clip / "gt" / view_tags[0]))
    if frames != 21:
        raise ValueError(f"{clip} has {frames} frames, expected 21")
    persons = [item["id"] for item in
               json.loads((clip / "persons.json").read_text())["persons"]]
    bg_path = clip / "runs/run_bg_strict/camA_i0_inpaint.png"
    if not bg_path.exists():
        bg_path = clip / "assets_3dgs/bg_camA.png"
    bg = read_rgb(bg_path).astype(np.float32) if bg_path.exists() else None
    audits, frame_masks, sources, mask_stats = {}, {}, {}, {}
    repaired_by_tag = {}
    for tag in view_tags:
        audit = collapse_audit(clip, tag, persons, frames)
        repaired = set()
        if audit["collapsed"] and clean_mask_root is None:
            repaired, failed = run_repair(clip, tag, persons, audit["collapsed"], sam2_log)
            stuck = repaired_still_collapsed(clip, tag, repaired, persons)
            audit.update(repair_frames=len(repaired), repair_failed=len(failed),
                         repair_still_collapsed=stuck,
                         repaired_frames=sorted(repaired))
            if stuck or failed:
                audit["dropped_view"] = True
                if tag == view_tags[0] and not allow_drop:
                    raise RuntimeError(f"{clip} camA SAM2 collapse unrepaired")
        repaired_by_tag[tag] = repaired
        audits[tag] = audit
        if audit.get("dropped_view"):
            continue
        audits[tag]["ignore_gate"] = clean_ignore_gate(
            clean_mask_root, clip, tag, range(frames), max_ignore_ratio)
    heavy_ignore = [tag for tag in view_tags
                    if audits[tag].get("ignore_gate", {}).get("skip")]
    if view_tags[0] in heavy_ignore:
        return {"status": "skipped_ignore_gate", "clip": clip.name, "pairs": 0,
                "dropped_views": heavy_ignore, "sam2_audits": audits}
    for tag in heavy_ignore:
        audits[tag]["dropped_view"] = True
        audits[tag]["drop_reason"] = "ignore_gate"
    for tag in view_tags:
        if audits[tag].get("dropped_view"):
            continue
        if clean_mask_root is not None:
            masks = load_clean_masks(clean_mask_root, clip, tag, frames)
            source = "clean_m_vis"
            stats = {"mean_iou_vs_alpha": None, "alpha_uncovered_fraction": None}
        else:
            masks, source, stats = choose_masks(
                clip, tag, frames, repaired_by_tag[tag])
        frame_masks[tag] = masks
        sources[tag] = source
        audits[tag]["mask_stats"] = stats
    usable = [tag for tag in view_tags if tag in frame_masks]
    if not usable:
        raise RuntimeError(f"{clip} has no usable view after SAM2 collapse audit")
    if usable[0] != view_tags[0]:
        raise RuntimeError(f"{clip} camA dropped; refusing to build without same-view anchor")

    pair_records = []
    shared_ref = SHARED / f"{dataset}_{sequence}_{clip.name}_ref_i0_fg.png"
    for index, tag in enumerate(usable):
        disk_guard(f"{clip.name}/{tag}")
        x0, y0, x1, y1 = crop_box(frame_masks[tag], margin)
        crop = (slice(y0, y1), slice(x0, x1))
        pair_id = f"v4_{dataset}_{sequence}_{tag}_{clip.name}"
        pair_dir = PAIRS / pair_id
        view_type = "same_view" if index == 0 else "cross_view"
        dirs = {name: pair_dir / name for name in
                ("gt_rgb", "coarse_rgb", "depth", "normal", "instance", "masks")}
        meta_path = pair_dir / "metadata.json"
        if meta_path.exists() and len(list(dirs["masks"].glob("*_union.png"))) == frames:
            record = json.loads(meta_path.read_text())
            record["ignore_gate"] = audits[tag].get("ignore_gate")
            pair_records.append(record)
            print("exists", pair_id, flush=True)
            continue
        for directory in dirs.values():
            directory.mkdir(parents=True, exist_ok=True)
        gt_cond = clip / "gt" / tag
        cond = clip / "liverefiner_conditions" / tag
        for frame in range(frames):
            mask = frame_masks[tag][frame]
            gt = read_rgb(gt_cond / f"{frame:05d}.png")
            coarse = read_rgb(cond / "coarse" / f"{frame:05d}.png")
            if tag == "camA":
                if bg is None:
                    raise FileNotFoundError(bg_path)
                alpha = cv2.imread(str(cond / "coarse" / f"alpha_{frame:05d}.png"),
                                   cv2.IMREAD_GRAYSCALE)
                a = alpha.astype(np.float32) / 255.0
                plate = bg if bg.shape[:2] == coarse.shape[:2] else cv2.resize(
                    bg, (coarse.shape[1], coarse.shape[0]), interpolation=cv2.INTER_AREA)
                coarse_fg = coarse.astype(np.float32) + (1.0 - a)[..., None] * (GRAY - plate)
                coarse_fg = np.clip(np.round(coarse_fg), 0, 255).astype(np.uint8)
            else:
                coarse_fg = coarse
            gt_fg = np.where(mask[..., None] > 0, gt, np.uint8(GRAY)).astype(np.uint8)
            mask_crop = resize_mask(mask[crop], width, height)
            gt_out = resize_rgb(gt_fg[crop], width, height)
            coarse_out = resize_rgb(coarse_fg[crop], width, height)
            gt_out[mask_crop == 0] = GRAY
            coarse_out[mask_crop == 0] = GRAY
            write_rgb(dirs["gt_rgb"] / f"{frame:05d}.png", gt_out)
            write_rgb(dirs["coarse_rgb"] / f"{frame:05d}.png", coarse_out)
            depth = cv2.imread(str(cond / "depth" / f"{frame:05d}.png"),
                               cv2.IMREAD_GRAYSCALE)
            normal = read_rgb(cond / "normal" / f"{frame:05d}.png")
            instance = read_rgb(cond / "instance" / f"{frame:05d}.png")
            if depth is None:
                raise FileNotFoundError(cond / "depth" / f"{frame:05d}.png")
            depth_out = resize_gray(depth[crop], width, height)
            normal_out = resize_gray(normal[crop], width, height)
            depth_out[mask_crop == 0] = 0
            normal_out[mask_crop == 0] = 0
            cv2.imwrite(str(dirs["depth"] / f"{frame:05d}.png"), depth_out)
            write_rgb(dirs["normal"] / f"{frame:05d}.png", normal_out)
            write_rgb(dirs["instance"] / f"{frame:05d}.png",
                      resize_mask(instance[crop], width, height))
            cv2.imwrite(str(dirs["masks"] / f"{frame:05d}_union.png"), mask_crop * 255)
        union_full = np.zeros_like(frame_masks[tag][0], bool)
        for mask in frame_masks[tag]:
            union_full |= mask > 0
        stats = roi_stats(union_full, (x0, y0, x1, y1),
                          (frame_masks[tag][0].shape[1], frame_masks[tag][0].shape[0]),
                          (width, height))
        if index == 0:
            write_rgb(shared_ref, read_rgb(dirs["gt_rgb"] / "00000.png"))
        ref_file = shared_ref
        start_file = shared_ref if view_type == "same_view" else None
        record = {
            "pair_id": pair_id, "split": split, "dataset": dataset,
            "sequence": sequence, "view": tag, "view_type": view_type,
            "ref_file_path": str(ref_file),
            "start_file_path": str(start_file) if start_file else None,
            "target_gt_path": str(dirs["gt_rgb"]),
            "gt_rgb_dir": str(dirs["gt_rgb"]),
            "coarse_rgb_dir": str(dirs["coarse_rgb"]),
            "depth_dir": str(dirs["depth"]), "normal_dir": str(dirs["normal"]),
            "instance_dir": str(dirs["instance"]), "fg_mask_dir": str(dirs["masks"]),
            "resolution": [width, height], "domain": "v4_gray128_roi_832x480",
            "roi_margin": margin, "fg_mask_source": sources[tag],
            "sam2_collapse": audits[tag],
            "ignore_gate": audits[tag].get("ignore_gate"),
            "roi": stats, "source_clip": str(clip),
            "window_start": window_start, "frames": frames,
        }
        (pair_dir / "metadata.json").write_text(json.dumps(record, indent=2),
                                                encoding="utf-8")
        pair_records.append(record)
    write_manifest(manifest, pair_records)
    return {"status": "ok", "clip": clip.name, "pairs": len(pair_records),
            "dropped_views": [tag for tag in view_tags
                              if audits[tag].get("dropped_view")],
            "sam2_audits": audits}


def convert_thuman_pair(pair_dir, manifest, dataset, split, width, height, margin):
    mask_paths = sorted((pair_dir / "fg_mask").glob("*_union.png"))
    frames = len(mask_paths)
    if frames != 21:
        raise ValueError(f"{pair_dir} has {frames} masks, expected 21")
    masks = [read_mask(pair_dir / "fg_mask" / f"{i:05d}_union.png", close=False)
             for i in range(frames)]
    x0, y0, x1, y1 = crop_box(masks, margin)
    pair_id = f"v4roi_{pair_dir.name}"
    out = PAIRS / pair_id
    dirs = {name: out / name for name in
            ("gt_rgb", "coarse_rgb", "depth", "normal", "instance", "masks")}
    meta_path = out / "metadata.json"
    if meta_path.exists() and len(list(dirs["masks"].glob("*_union.png"))) == frames:
        record = json.loads(meta_path.read_text())
        write_manifest(manifest, [record])
        print("exists", pair_id, flush=True)
        return record
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    crop = (slice(y0, y1), slice(x0, x1))
    for index in range(frames):
        disk_guard(pair_id)
        gt = read_rgb(pair_dir / "gt_rgb" / f"{index:05d}.png")
        coarse = read_rgb(pair_dir / "coarse_rgb" / f"{index:05d}.png")
        depth = cv2.imread(str(pair_dir / "depth" / f"{index:05d}.png"),
                           cv2.IMREAD_GRAYSCALE)
        normal = read_rgb(pair_dir / "normal" / f"{index:05d}.png")
        instance = read_rgb(pair_dir / "instance" / f"{index:05d}.png")
        mask = masks[index]
        gt_fg = np.where(mask[..., None] > 0, gt, np.uint8(GRAY)).astype(np.uint8)
        coarse_fg = np.where(mask[..., None] > 0, coarse, np.uint8(GRAY)).astype(np.uint8)
        mask_crop = resize_mask(mask[crop], width, height)
        gt_out = resize_rgb(gt_fg[crop], width, height)
        coarse_out = resize_rgb(coarse_fg[crop], width, height)
        gt_out[mask_crop == 0] = GRAY
        coarse_out[mask_crop == 0] = GRAY
        write_rgb(dirs["gt_rgb"] / f"{index:05d}.png", gt_out)
        write_rgb(dirs["coarse_rgb"] / f"{index:05d}.png", coarse_out)
        depth_out = resize_gray(depth[crop], width, height)
        normal_out = resize_gray(normal[crop], width, height)
        depth_out[mask_crop == 0] = 0
        normal_out[mask_crop == 0] = 0
        cv2.imwrite(str(dirs["depth"] / f"{index:05d}.png"), depth_out)
        write_rgb(dirs["normal"] / f"{index:05d}.png", normal_out)
        write_rgb(dirs["instance"] / f"{index:05d}.png",
                  resize_mask(instance[crop], width, height))
        cv2.imwrite(str(dirs["masks"] / f"{index:05d}_union.png"), mask_crop * 255)
    source = read_rgb(pair_dir / "source_rgb.png")
    source_fg = np.where(masks[0][..., None] > 0, source, np.uint8(GRAY)).astype(np.uint8)
    ref_path = out / "ref_i0_fg.png"
    ref_out = resize_rgb(source_fg[crop], width, height)
    ref_out[resize_mask(masks[0][crop], width, height) == 0] = GRAY
    write_rgb(ref_path, ref_out)
    union_full = np.zeros_like(masks[0], bool)
    for mask in masks:
        union_full |= mask > 0
    stats = roi_stats(union_full, (x0, y0, x1, y1),
                      (masks[0].shape[1], masks[0].shape[0]), (width, height))
    record = {
        "pair_id": pair_id, "split": split, "dataset": dataset,
        "sequence": pair_dir.name, "view": "orbit_0_360",
        "view_type": "cross_view", "ref_file_path": str(ref_path),
        "start_file_path": None, "target_gt_path": str(dirs["gt_rgb"]),
        "gt_rgb_dir": str(dirs["gt_rgb"]), "coarse_rgb_dir": str(dirs["coarse_rgb"]),
        "depth_dir": str(dirs["depth"]), "normal_dir": str(dirs["normal"]),
        "instance_dir": str(dirs["instance"]), "fg_mask_dir": str(dirs["masks"]),
        "resolution": [width, height], "domain": "v4_gray128_roi_832x480",
        "roi_margin": margin, "roi": stats, "source_pair": str(pair_dir),
        "frames": frames,
    }
    (out / "metadata.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    write_manifest(manifest, [record])
    return record


def merge_train_manifests():
    merged = []
    for name in ("manifest_harmony4d.jsonl", "manifest_thuman21.jsonl"):
        path = MANIFESTS / name
        if not path.exists():
            continue
        merged += [json.loads(line) for line in
                   path.read_text(encoding="utf-8").splitlines() if line.strip()]
    train = [row for row in merged if row.get("split") == "train"]
    path = MANIFESTS / "train_manifest.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in train), encoding="utf-8")
    return len(train)


def validate_cache(record, cache_path):
    import torch
    from liverefiner.contracts import (assert_no_gt_leak, build_y_blocks,
                                       validate_cached_pair)
    payload = torch.load(cache_path, map_location="cpu", weights_only=True)
    pair = {
        "ref_file_path": record["ref_file_path"],
        "start_file_path": record.get("start_file_path"),
        "target_gt_path": record["target_gt_path"],
        "view_type": record["view_type"],
    }
    prompt_embeds = payload["prompt_embeds"]
    if prompt_embeds.ndim == 2:
        prompt_embeds = prompt_embeds[None]
    validate_cached_pair(
        pair, payload["z_gt"][None], payload["z_coarse"][None],
        payload["z_depth"][None], payload["z_normal"][None],
        payload["z_inst"][None], payload["z_ref_i0"][None],
        payload["y_inpaint"][None], payload["fg_mask_latent"][None], prompt_embeds,
        prompt_lengths=payload.get("prompt_lengths"))
    y = build_y_blocks(pair["view_type"], payload["z_coarse"][None],
                       payload["y_inpaint"][None])
    assert_no_gt_leak(y, payload["z_gt"][None])
    return payload


def prune_cached(cache_root, keep_splits=("val", "test")):
    cache_manifest = Path(cache_root) / "cache_manifest.jsonl"
    records = [json.loads(line) for line in cache_manifest.read_text(
        encoding="utf-8").splitlines() if line.strip()]
    validated, pruned, skipped = 0, 0, []
    for record in records:
        split = record.get("split", "train")
        if split in keep_splits:
            continue
        cache_path = Path(record["cache_path"])
        if not cache_path.exists():
            skipped.append({"pair_id": record["pair_id"], "reason": "missing cache"})
            continue
        validate_cache(record, cache_path)
        validated += 1
        pair_dir = PAIRS / record["pair_id"]
        if pair_dir.exists():
            for name in ("gt_rgb", "coarse_rgb", "depth", "normal", "instance", "masks"):
                shutil.rmtree(pair_dir / name, ignore_errors=True)
            pruned += 1
        clip = Path(record.get("source_clip", ""))
        if record.get("source_clip") and clip.exists() and (clip / "gt").exists():
            for pattern in ("multiview_refiner_pseudo_gt",
                            "multiview_refiner_pseudo_gt_patched"):
                shutil.rmtree(clip / pattern, ignore_errors=True)
    summary = {"records": len(records), "validated": validated, "pruned_pairs": pruned,
               "skipped": skipped, "free_gb": round(free_gb(), 1)}
    (Path(cache_root) / "prune_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", choices=("dynamic", "thuman"), default=None)
    parser.add_argument("--clip", type=Path, default=None)
    parser.add_argument("--clip-manifest", type=Path, default=None)
    parser.add_argument("--pair-dir", type=Path, default=None)
    parser.add_argument("--pair-manifest", type=Path, default=None)
    parser.add_argument("--views", default="camA,camB,camC,camD")
    parser.add_argument("--dataset", default="")
    parser.add_argument("--sequence", default="")
    parser.add_argument("--split", default="train")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--width", type=int, default=TARGET_W)
    parser.add_argument("--height", type=int, default=TARGET_H)
    parser.add_argument("--margin", type=float, default=0.10)
    parser.add_argument("--window-start", type=int, default=None)
    parser.add_argument("--clean-mask-root", type=Path, default=None,
                        help="clean_human_mask.py output root containing <clip>/<cam>/m_ignore")
    parser.add_argument("--max-ignore-ratio", type=float, default=0.15)
    parser.add_argument("--output-root", type=Path, default=None,
                        help="dataset root for pairs/manifests/_shared; defaults to the "
                             "frozen v4_dataset_fg_roi tree")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--prune-cached", type=Path, default=None,
                        help="latent cache root with cache_manifest.jsonl")
    args = parser.parse_args()
    if args.output_root is not None:
        configure_output(args.output_root.resolve())
    if args.merge:
        print(json.dumps({"train_manifest": merge_train_manifests()}))
        return
    if args.prune_cached:
        prune_cached(args.prune_cached)
        return
    if args.layout is None:
        raise ValueError("--layout is required unless --merge/--prune-cached")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    SHARED.mkdir(parents=True, exist_ok=True)
    log_dir = OUTPUT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    if args.layout == "dynamic":
        clips = []
        if args.clip:
            clips = [args.clip.resolve()]
        elif args.clip_manifest:
            rows = [json.loads(line) for line in args.clip_manifest.read_text(
                encoding="utf-8").splitlines() if line.strip()]
            clips = [Path(row["clip"]).resolve() for row in rows]
        if not clips:
            raise ValueError("dynamic layout needs --clip or --clip-manifest")
        manifest = args.manifest or MANIFESTS / "manifest_harmony4d.jsonl"
        views = [item.strip() for item in args.views.split(",") if item.strip()]
        results = []
        for clip in clips:
            meta_path = clip / "scene_manifest.json"
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
            dataset = args.dataset or meta.get("dataset") or "harmony4d"
            sequence = args.sequence or meta.get("sequence") or clip.name
            log = (log_dir / f"repair_{clip.name}.log").open("a", encoding="utf-8")
            try:
                results.append(convert_dynamic(
                    clip, views, manifest, dataset, sequence, args.split,
                    args.width, args.height, args.margin, log,
                    window_start=args.window_start,
                    clean_mask_root=args.clean_mask_root,
                    max_ignore_ratio=args.max_ignore_ratio))
            finally:
                log.close()
        print(json.dumps(results, indent=2))
        print(json.dumps({"train_manifest": merge_train_manifests()}))
        return
    records = []
    if args.pair_dir:
        records = [args.pair_dir.resolve()]
    elif args.pair_manifest:
        rows = [json.loads(line) for line in args.pair_manifest.read_text(
            encoding="utf-8").splitlines() if line.strip()]
        for row in rows:
            if row.get("source_pair"):
                records.append(Path(row["source_pair"]).resolve())
            elif row.get("gt_rgb_dir"):
                records.append(Path(row["gt_rgb_dir"]).resolve().parent)
    if not records:
        raise ValueError("thuman layout needs --pair-dir or --pair-manifest")
    manifest = args.manifest or MANIFESTS / "manifest_thuman21.jsonl"
    written = []
    for pair_dir in records:
        if pair_dir.name.endswith(".png"):
            pair_dir = pair_dir.parent
        written.append(convert_thuman_pair(
            pair_dir, manifest, args.dataset or "THuman2.1", args.split,
            args.width, args.height, args.margin))
    print(json.dumps({"pairs": len(written), "manifest": str(manifest)}, indent=2))
    print(json.dumps({"train_manifest": merge_train_manifests()}))


if __name__ == "__main__":
    main()
