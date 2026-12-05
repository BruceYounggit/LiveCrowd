#!/usr/bin/env python3
"""Generate RGB SAM2 masks without naked-body silhouette gating."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "third_party/sam2"))
from sam2.build_sam import build_sam2, build_sam2_video_predictor
from sam2.sam2_image_predictor import SAM2ImagePredictor
from pipeline_utils import discover_persons, get_out_root, palette_bgr

CKPT = WORK / "third_party/sam2/sam2.1_hiera_large.pt"
CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"


def clean_mask(mask):
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE,
                            np.ones((5, 5), np.uint8), iterations=2)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        mask = (labels == (1 + int(np.argmax(areas)))).astype(np.uint8)
    flood = mask.copy()
    cv2.floodFill(flood, np.zeros((flood.shape[0] + 2, flood.shape[1] + 2), np.uint8),
                  (0, 0), 1)
    return ((mask | (1 - flood)) > 0).astype(np.uint8)


def prompts_for_person(image, person, boxes, cam, count, joints=None):
    h, w = image.shape[:2]
    box = np.asarray(boxes[person][cam], np.float32)
    points = [box[:2] + (box[2:] - box[:2]) * 0.5]
    labels = [1]
    if joints is not None:
        own = np.asarray(joints.get(person, []), np.float32).reshape(-1, 3)
        for u, v, _ in own:
            if 0 <= int(round(u)) < w and 0 <= int(round(v)) < h:
                points.append([u, v])
                labels.append(1)
    for other in boxes:
        if other == person:
            continue
        other_box = np.asarray(boxes[other][cam], np.float32)
        points.extend([other_box[:2], other_box[2:]])
        labels.extend([0, 0])
        if joints is not None:
            negative = np.asarray(joints.get(other, []), np.float32).reshape(-1, 3)
            for u, v, _ in negative[::max(1, len(negative) // 16)]:
                if 0 <= int(round(u)) < w and 0 <= int(round(v)) < h:
                    points.append([u, v])
                    labels.append(0)
    return np.asarray(points, np.float32), np.asarray(labels, np.int32)


def predict_rgb_mask(predictor, image, person, boxes, cam, geom_mask=None, joints=None):
    if cam == "camA":
        pts, labels = None, None
    else:
        pts, labels = prompts_for_person(image, person, boxes, cam, len(boxes), joints)
    box = np.asarray(boxes[person][cam], np.float32)
    candidates, scores, _ = predictor.predict(
        point_coords=pts, point_labels=labels, box=box[None], multimask_output=True)
    candidates = [cv2.resize((candidate > 0.5).astype(np.uint8),
                             (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
                  for candidate in candidates]
    if cam == "camA":
        best = int(np.argmax(scores))
        return clean_mask(candidates[best]), float(scores[best]), np.ones(image.shape[:2], np.uint8)
    allowed = np.zeros(image.shape[:2], np.uint8)
    pad = 16
    bx0, by0 = np.maximum(np.floor(box[:2]).astype(int) - pad, 0)
    bx1, by1 = np.minimum(np.ceil(box[2:]).astype(int) + pad + 1, image.shape[1::-1])
    allowed[by0:by1, bx0:bx1] = 1
    fill_ratios = np.asarray([(candidate & allowed).sum() / max(int(allowed.sum()), 1)
                              for candidate in candidates])
    eligible = np.where(fill_ratios < 0.97)[0]
    if len(eligible) == 0:
        eligible = np.arange(len(candidates))
    if geom_mask is not None and geom_mask.any():
        ious = np.asarray([((candidate > 0) & geom_mask).sum() /
                           max(((candidate > 0) | geom_mask).sum(), 1)
                           for candidate in candidates])
        ranking = ious - 2.0 * (fill_ratios > 0.97)
        best = int(eligible[np.argmax(ranking[eligible])])
    else:
        ranking = np.asarray(scores) - 2.0 * (fill_ratios > 0.97)
        best = int(eligible[np.argmax(ranking[eligible])])
    mask = clean_mask(candidates[best] & allowed) & allowed
    return mask, float(scores[best]), allowed


def generate_image_masks(out_root, cam, persons, force):
    image = cv2.imread(str(out_root / f"gt/{cam}/00000.png"))
    if image is None:
        raise FileNotFoundError(out_root / f"gt/{cam}/00000.png")
    h, w = image.shape[:2]
    dst = out_root / f"masks_sam2_{cam}"
    if (dst / "masks.json").exists() and not force:
        print("exists", dst / "masks.json")
        return
    boxes = json.loads((out_root / "masks/sam_boxes.json").read_text())
    geom = np.load(out_root / "masks/geom.npz")["inst"]
    joints = json.loads((out_root / "masks/geom.json").read_text())
    joints = {person: item["joints"] for person, item in joints.items()}
    model = build_sam2(CFG, str(CKPT), device="cuda")
    predictor = SAM2ImagePredictor(model)
    predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    masks, info = {}, {}
    for index, person in enumerate(persons):
        cached = out_root / "qc/camA_p1_sam_masks/00000.png"
        if cam == "camA" and person == "person_1" and cached.exists():
            mask = cv2.imread(str(cached), cv2.IMREAD_GRAYSCALE) > 0
            score = None
            allowed = np.ones_like(mask, np.uint8)
        else:
            mask, score, allowed = predict_rgb_mask(predictor, image, person, boxes, cam, geom == index, joints)
        masks[person] = mask
        info[person] = dict(area=int(mask.sum()), sam_score=score,
                            source="validated_rgb_diagnostic_cache" if score is None else "sam2_rgb_bbox",
                            box=np.asarray(boxes[person][cam]).tolist(),
                            shape=list(mask.shape), allowed_area=int(allowed.sum()))
        print(cam, person, info[person], flush=True)
    save_masks(dst, image, {person: {0: mask} for person, mask in masks.items()},
               info, persons, cam, frames=[0])


def save_masks(dst, image, masks, info, persons, cam, frames):
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "frames").mkdir(exist_ok=True)
    for frame in frames:
        inst = np.full(image.shape[:2], 255, np.uint8)
        for index, person in enumerate(persons):
            mask = masks[person][frame]
            inst[mask > 0] = index
            cv2.imwrite(str(dst / "frames" / f"{frame:05d}_{person}.png"),
                        (mask * 255).astype(np.uint8))
        union = inst < 255
        cv2.imwrite(str(dst / "frames" / f"{frame:05d}_union.png"),
                    (union * 255).astype(np.uint8))
        cv2.imwrite(str(dst / "frames" / f"{frame:05d}_instance.png"), inst)
    if 0 in frames:
        overlay = image.copy()
        for person, color in zip(persons, palette_bgr(len(persons))):
            mask = masks[person][0] > 0
            overlay[mask] = (0.45 * overlay[mask] + 0.55 * np.asarray(color)).astype(np.uint8)
        cv2.imwrite(str(dst / "f000_overlay.jpg"), overlay)
    info.update(dict(camera=cam, persons=persons, frames=len(frames),
                     source="SAM2.1 RGB first-frame bbox/points; no SMPL-X silhouette gate",
                     overlap_policy="independent masks; consumers exclude other-person foreground"))
    (dst / "masks.json").write_text(json.dumps(info, indent=1))


def generate_video_masks(out_root, cam, persons, force):
    frame_dir = out_root / f"gt/{cam}"
    frames = sorted(frame_dir.glob("*.png"))
    if not frames:
        raise FileNotFoundError(frame_dir)
    dst = out_root / f"masks_sam2_{cam}"
    dst.mkdir(parents=True, exist_ok=True)
    if (dst / "masks.json").exists() and not force:
        print("exists", dst / "masks.json")
        return
    image = cv2.imread(str(frames[0]))
    h, w = image.shape[:2]
    boxes = json.loads((out_root / "masks/sam_boxes.json").read_text())
    image_model = build_sam2(CFG, str(CKPT), device="cuda")
    image_predictor = SAM2ImagePredictor(image_model)
    image_predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    first_masks = {}
    for person in persons:
        mask, score, _ = predict_rgb_mask(image_predictor, image, person, boxes, cam)
        first_masks[person] = mask.astype(bool)
        print(cam, "f000", person, "area", int(first_masks[person].sum()),
              "score", score, flush=True)
    del image_model, image_predictor
    import torch
    torch.cuda.empty_cache()

    jpg_dir = out_root / f".sam2_{cam}_jpeg"
    jpg_dir.mkdir(exist_ok=True)
    for frame in frames:
        cv2.imwrite(str(jpg_dir / (frame.stem + ".jpg")), cv2.imread(str(frame)))
    predictor = build_sam2_video_predictor(CFG, str(CKPT), device="cuda")
    with torch.inference_mode():
        state = predictor.init_state(video_path=str(jpg_dir))
        for obj_id, person in enumerate(persons, 1):
            predictor.add_new_mask(state, frame_idx=0, obj_id=obj_id,
                                   mask=first_masks[person])
        masks = {person: {} for person in persons}
        for frame_idx, obj_ids, logits in predictor.propagate_in_video(state):
            for obj_id, logit in zip(obj_ids, logits):
                person = persons[obj_id - 1]
                masks[person][frame_idx] = clean_mask((logit[0].cpu().numpy() > 0))
            if frame_idx % 10 == 0 or frame_idx == len(frames) - 1:
                print(cam, "propagated", frame_idx + 1, "/", len(frames), flush=True)
    for index in (0, 40, 80):
        if index >= len(frames):
            continue
        overlay = cv2.imread(str(frames[index]))
        for person, color in zip(persons, palette_bgr(len(persons))):
            mask = masks[person][index] > 0
            overlay[mask] = (0.45 * overlay[mask] + 0.55 * np.asarray(color)).astype(np.uint8)
        cv2.imwrite(str(dst / f"f{index:03d}_overlay.jpg"), overlay)
    info = {person: dict(f000_area=int(masks[person][0].sum()),
                         mean_area=float(np.mean([m.sum() for m in masks[person].values()])),
                         f040_area=int(masks[person][40].sum()) if 40 in masks[person] else None,
                         f080_area=int(masks[person][80].sum()) if 80 in masks[person] else None)
            for person in persons}
    save_masks(dst, image, masks, info, persons, cam, list(range(len(frames))))
    shutil.rmtree(jpg_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam", default="camB")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out_root = get_out_root()
    persons = discover_persons(out_root)
    if args.cam == "camA" and not args.video:
        generate_image_masks(out_root, args.cam, persons, args.force)
    else:
        generate_video_masks(out_root, args.cam, persons, args.force)


if __name__ == "__main__":
    main()
