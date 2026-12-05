#!/usr/bin/env python3
"""Build semantic human masks and object-occlusion ignore masks.

The semantic parser is evaluated on one portrait crop per SMPL-X instance and
aggregated into a frame-level human probability. Direct filtering is the default
visible-human mask; optional SAM2 feedback uses semantic non-human pixels as
negative prompts for comparison.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

WORK = Path("/mnt/d/yunfei/LiveCrowd")
SAM2_ROOT = WORK / "third_party/sam2"
DEFAULT_SEGFORMER = Path(
    "/mnt/d/cache/huggingface/hub/models--mattmdjaga--segformer_b2_clothes/"
    "snapshots/584abc1e1d260e23c0fc627c5217a09b2b461046"
)
DEFAULT_SAPIENS = Path(
    "/mnt/d/yunfei/LHM/pretrained_models/sapiens/seg/sapiens_0.3b/"
    "sapiens_0.3b_goliath_best_goliath_mIoU_7673_epoch_194_torchscript.pt2"
)
DEFAULT_SAM2 = SAM2_ROOT / "sam2.1_hiera_large.pt"
DEFAULT_SAM2_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
GRAY = 128
TILE = (416, 240)
STRIP = 28


def read_image(path, flags=cv2.IMREAD_COLOR):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(path)
    return image


def read_mask(path):
    return read_image(path, cv2.IMREAD_GRAYSCALE) > 127


def write_mask(path, mask):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), mask.astype(np.uint8) * 255)


def write_probability(path, probability):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.round(np.clip(probability, 0, 1) * 65535).astype(np.uint16))


def instance_ids(image):
    values, counts = np.unique(image, return_counts=True)
    background = int(values[int(np.argmax(counts))])
    ids = [int(value) for value in values if value != background]
    return ids, background


def ellipse(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * size + 1, 2 * size + 1))


def instance_guard(instance, radius):
    return cv2.dilate((instance > 0).astype(np.uint8), ellipse(radius)) > 0


def portrait_crop(mask, margin):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise ValueError("empty instance")
    height, width = mask.shape
    center_x = (xs.min() + xs.max() + 1) / 2
    center_y = (ys.min() + ys.max() + 1) / 2
    crop_w = (xs.max() - xs.min() + 1) * (1 + 2 * margin)
    crop_h = (ys.max() - ys.min() + 1) * (1 + 2 * margin)
    aspect = 3 / 4
    if crop_w / crop_h < aspect:
        crop_w = crop_h * aspect
    else:
        crop_h = crop_w / aspect
    crop_w, crop_h = min(crop_w, width), min(crop_h, height)
    if crop_w / crop_h > aspect:
        crop_w = crop_h * aspect
    else:
        crop_h = crop_w / aspect
    crop_w, crop_h = int(round(crop_w)), int(round(crop_h))
    x0 = max(0, min(width - crop_w, int(round(center_x - crop_w / 2))))
    y0 = max(0, min(height - crop_h, int(round(center_y - crop_h / 2))))
    return x0, y0, x0 + crop_w, y0 + crop_h


def sample_points(mask, count):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.zeros((0, 2), np.float32)
    indices = np.linspace(0, len(xs) - 1, min(count, len(xs))).astype(int)
    return np.stack([xs[indices], ys[indices]], axis=1).astype(np.float32)


class SegformerParser:
    def __init__(self, model_path, device):
        import torch
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

        self.torch = torch
        self.processor = AutoImageProcessor.from_pretrained(
            str(model_path), local_files_only=True)
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            str(model_path), local_files_only=True).eval().to(device)
        self.device = device
        excluded = {"background", "bag", "sunglasses"}
        self.human_ids = sorted(
            int(index) for index, label in self.model.config.id2label.items()
            if label.lower() not in excluded)

    def crop_probability(self, rgb):
        import torch.nn.functional as functional

        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            logits = self.model(**inputs).logits
            probability = logits.softmax(1)[:, self.human_ids].sum(1, keepdim=True)
            probability = functional.interpolate(
                probability, size=rgb.shape[:2], mode="bilinear", align_corners=False)
        return probability[0, 0].float().cpu().numpy()


class SapiensParser:
    mean = (123.5, 116.5, 103.5)
    std = (58.5, 57.0, 57.5)

    def __init__(self, model_path, device):
        import torch

        self.torch = torch
        self.model = torch.jit.load(str(model_path), map_location=device).eval().to(device)
        self.device = device
        self.mean = torch.tensor(self.mean, device=device).view(3, 1, 1)
        self.std = torch.tensor(self.std, device=device).view(3, 1, 1)

    def crop_probability(self, rgb):
        import torch.nn.functional as functional

        resized = cv2.resize(rgb, (768, 1024), interpolation=cv2.INTER_LINEAR)
        tensor = self.torch.from_numpy(resized).permute(2, 0, 1).float().to(self.device)
        tensor = (tensor - self.mean) / self.std
        with self.torch.inference_mode():
            probability = 1 - self.model(tensor.unsqueeze(0)).softmax(1)[:, :1]
            probability = functional.interpolate(
                probability, size=rgb.shape[:2], mode="bilinear", align_corners=False)
        return probability[0, 0].float().cpu().numpy()


def semantic_probability(parser, rgb, instance, ids, crop_margin):
    probability = np.zeros(rgb.shape[:2], np.float32)
    regions = [instance == person_id for person_id in ids]
    if not regions:
        regions = [np.ones(rgb.shape[:2], bool)]
    for region in regions:
        x0, y0, x1, y1 = portrait_crop(region, crop_margin)
        crop = parser.crop_probability(rgb[y0:y1, x0:x1])
        probability[y0:y1, x0:x1] = np.maximum(probability[y0:y1, x0:x1], crop)
    return probability


class Sam2Feedback:
    def __init__(self, checkpoint, config, device):
        sys.path.insert(0, str(SAM2_ROOT))
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.predictor = SAM2ImagePredictor(
            build_sam2(config, str(checkpoint), device=device))

    def predict(self, rgb, instance, ids, old_mask, semantic_nonhuman, guard):
        self.predictor.set_image(rgb)
        result = np.zeros(old_mask.shape, bool)
        details = {}
        for person_id in ids:
            own = instance == person_id
            ys, xs = np.where(own)
            if len(xs) == 0:
                continue
            pad = int(0.10 * max(xs.max() - xs.min(), ys.max() - ys.min()) + 4)
            box = np.array([
                max(0, xs.min() - pad), max(0, ys.min() - pad),
                min(old_mask.shape[1] - 1, xs.max() + pad),
                min(old_mask.shape[0] - 1, ys.max() + pad)], np.float32)
            points = [sample_points(own, 32)]
            labels = [np.ones(len(points[0]), np.int32)]
            for other_id in ids:
                if other_id == person_id:
                    continue
                negatives = sample_points(instance == other_id, 12)
                if len(negatives):
                    points.append(negatives)
                    labels.append(np.zeros(len(negatives), np.int32))
            negatives = sample_points(old_mask & semantic_nonhuman, 24)
            if len(negatives):
                points.append(negatives)
                labels.append(np.zeros(len(negatives), np.int32))
            masks, _, _ = self.predictor.predict(
                point_coords=np.concatenate(points),
                point_labels=np.concatenate(labels),
                box=box[None], multimask_output=True)
            masks = [mask > 0 for mask in masks]
            ious = [float((mask & own).sum() / max((mask | own).sum(), 1))
                    for mask in masks]
            best = int(np.argmax(ious))
            source = "sam2"
            selected = masks[best]
            if ious[best] < 0.35:
                selected, source = own, "instance_fallback"
            result |= selected
            details[str(person_id)] = {"iou": round(ious[best], 4), "source": source}
        return result & guard, details


def build_zones(alpha, visible):
    ignore = alpha & ~visible
    background = ~(visible | ignore)
    return ignore, background


def overlay(image, mask, color):
    output = image.copy()
    output[~mask] = (output[~mask] * 0.35).astype(np.uint8)
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(output, contours, -1, color, 2)
    return output


def highlight(image, mask):
    output = (image * 0.5).astype(np.uint8)
    output[mask] = (0.35 * output[mask] + 0.65 * np.array([255, 0, 255])).astype(np.uint8)
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(output, contours, -1, (0, 255, 255), 2)
    return output


def cleaned_foreground(image, visible):
    return np.where(visible[..., None], image, np.uint8(GRAY))


def tile(image, text):
    image = cv2.resize(image, TILE, interpolation=cv2.INTER_AREA)
    strip = np.zeros((STRIP, TILE[0], 3), np.uint8)
    cv2.putText(strip, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([strip, image])


def probability_visual(probability):
    return cv2.applyColorMap(np.round(probability * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)


def render_panel(path, cells):
    cell_h, cell_w = TILE[1] + STRIP, TILE[0]
    canvas = np.zeros((cell_h * len(cells), cell_w * len(cells[0]), 3), np.uint8)
    for row_index, row in enumerate(cells):
        for column, cell in enumerate(row):
            canvas[row_index * cell_h:(row_index + 1) * cell_h,
                   column * cell_w:(column + 1) * cell_w] = cell
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 94])


def resolve(template, clip, cam, frame):
    return clip / template.format(cam=cam, frame=frame)


def frame_numbers(clip, cam, gt_template, requested):
    if requested != "all":
        return [int(value) for value in requested.split(",")]
    directory = (clip / gt_template.format(cam=cam, frame=0)).parent
    return sorted(int(path.stem) for path in directory.glob("*.png") if path.stem.isdigit())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cams", nargs="+", default=["camA", "camB"])
    parser.add_argument("--frames", default="all")
    parser.add_argument("--gt-template", default="gt/{cam}/{frame:05d}.png")
    parser.add_argument("--sam2-template",
                        default="masks_sam2_{cam}/frames/{frame:05d}_union.png")
    parser.add_argument("--alpha-template",
                        default="coarse_renders_backdistilled_v2_patched/{cam}/coarse/"
                                "alpha_{frame:05d}.png")
    parser.add_argument("--instance-template",
                        default="coarse_renders_backdistilled_v2_patched/{cam}/instance_id/"
                                "{frame:05d}.png")
    parser.add_argument("--semantic-backend", choices=("segformer", "sapiens"),
                        default="segformer")
    parser.add_argument("--semantic-model", type=Path, default=None)
    parser.add_argument("--semantic-threshold", type=float, default=0.5)
    parser.add_argument("--guard-radius", type=int, default=30)
    parser.add_argument("--crop-margin", type=float, default=0.05)
    parser.add_argument("--sam2-feedback", action="store_true")
    parser.add_argument("--geometry-authoritative", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="count instance-geometry pixels supported by alpha as visible "
                             "human, so M_ignore only holds conflicts outside human geometry")
    parser.add_argument("--sam2-checkpoint", type=Path, default=DEFAULT_SAM2)
    parser.add_argument("--sam2-config", default=DEFAULT_SAM2_CFG)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--panel-frames", default="0,20,40,60,80")
    parser.add_argument("--panel-name", default="panel_lego_mask_clean.jpg")
    args = parser.parse_args()

    model_path = args.semantic_model
    if model_path is None:
        model_path = DEFAULT_SEGFORMER if args.semantic_backend == "segformer" else DEFAULT_SAPIENS
    semantic = (SegformerParser(model_path, args.device) if args.semantic_backend == "segformer"
                else SapiensParser(model_path, args.device))
    feedback = (Sam2Feedback(args.sam2_checkpoint, args.sam2_config, args.device)
                if args.sam2_feedback else None)
    panel_frames = {int(value) for value in args.panel_frames.split(",")}
    summary = {"config": {key: str(value) if isinstance(value, Path) else value
                          for key, value in vars(args).items()}, "frames": {}}
    panel_rows, method_rows = [], []
    for cam in args.cams:
        records = []
        cam_out = args.out_dir / args.clip.name / cam
        frames = frame_numbers(args.clip, cam, args.gt_template, args.frames)
        if not frames:
            raise FileNotFoundError(
                f"no GT frames for {cam} under {args.clip / args.gt_template.format(cam=cam, frame=0)}")
        for frame in frames:
            image = read_image(resolve(args.gt_template, args.clip, cam, frame))
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            old = read_mask(resolve(args.sam2_template, args.clip, cam, frame))
            alpha = read_mask(resolve(args.alpha_template, args.clip, cam, frame))
            instance_image = read_image(
                resolve(args.instance_template, args.clip, cam, frame), cv2.IMREAD_GRAYSCALE)
            ids, background_id = instance_ids(instance_image)
            instance = instance_image != background_id
            guard = instance_guard(instance, args.guard_radius)
            probability = semantic_probability(
                semantic, rgb, instance_image, ids, args.crop_margin)
            semantic_human = probability >= args.semantic_threshold
            filtered = old & semantic_human & guard
            geometry_support = instance & alpha
            visible = filtered | geometry_support if args.geometry_authoritative else filtered
            ignore, background = build_zones(alpha, visible)
            write_probability(cam_out / "human_prob" / f"{frame:05d}.png", probability)
            write_mask(cam_out / "m_vis" / f"{frame:05d}.png", visible)
            write_mask(cam_out / "m_ignore" / f"{frame:05d}.png", ignore)
            write_mask(cam_out / "m_bg" / f"{frame:05d}.png", background)
            record = {
                "frame": frame,
                "instance_background_id": background_id,
                "instance_ids": ids,
                "old_area": int(old.sum()),
                "alpha_area": int(alpha.sum()),
                "semantic_human_area": int(semantic_human.sum()),
                "visible_area": int(visible.sum()),
                "ignore_area": int(ignore.sum()),
                "background_area": int(background.sum()),
                "ignore_ratio": float(ignore.sum() / max(alpha.sum(), 1)),
                "old_semantic_nonhuman_area": int((old & ~semantic_human).sum()),
                "visible_semantic_nonhuman_area": int((visible & ~semantic_human).sum()),
                "geometry_support_area": int(geometry_support.sum()),
                "geometry_added_area": int((visible & ~filtered).sum()),
                "ignore_inside_geometry_area": int((ignore & instance).sum()),
                "old_outside_alpha_area": int((old & ~alpha).sum()),
                "visible_outside_alpha_area": int((visible & ~alpha).sum()),
                "visible_outside_guard_area": int((visible & ~guard).sum()),
            }
            feedback_visible = None
            if feedback is not None:
                feedback_visible, details = feedback.predict(
                    rgb, instance_image, ids, old, ~semantic_human, guard)
                if args.geometry_authoritative:
                    feedback_visible = feedback_visible | geometry_support
                write_mask(cam_out / "m_vis_feedback" / f"{frame:05d}.png", feedback_visible)
                record["feedback"] = {
                    "visible_area": int(feedback_visible.sum()),
                    "semantic_nonhuman_area": int((feedback_visible & ~semantic_human).sum()),
                    "outside_alpha_area": int((feedback_visible & ~alpha).sum()),
                    "ignore_ratio": float((alpha & ~feedback_visible).sum() /
                                          max(alpha.sum(), 1)),
                    "persons": details,
                }
            records.append(record)
            if frame in panel_frames:
                label = f"{cam} f{frame:03d}"
                panel_rows.append([
                    tile(overlay(image, old, (0, 0, 255)), f"{label} | Old SAM2"),
                    tile(overlay(image, visible, (0, 255, 0)), f"{label} | Cleaned M_vis"),
                    tile(highlight(image, ignore),
                         f"{label} | M_ignore {record['ignore_ratio'] * 100:.1f}%"),
                    tile(cleaned_foreground(image, visible), f"{label} | Cleaned GT_fg"),
                ])
                if feedback_visible is not None:
                    method_rows.append([
                        tile(overlay(image, old, (0, 0, 255)), f"{label} | Old SAM2"),
                        tile(overlay(image, visible, (0, 255, 0)), f"{label} | Direct filter"),
                        tile(overlay(image, feedback_visible, (255, 255, 0)),
                             f"{label} | SAM2 feedback"),
                        tile(probability_visual(probability), f"{label} | M_human probability"),
                    ])
        summary["frames"][cam] = records
        print(f"{cam}: {len(records)} frames", flush=True)
    summary["aggregate"] = {}
    for cam, records in summary["frames"].items():
        alpha_area = sum(row["alpha_area"] for row in records)
        summary["aggregate"][cam] = {
            "frames": len(records),
            "ignore_ratio": sum(row["ignore_area"] for row in records) / max(alpha_area, 1),
            "mean_frame_ignore_ratio": float(np.mean([row["ignore_ratio"] for row in records])),
            "max_frame_ignore_ratio": float(np.max([row["ignore_ratio"] for row in records])),
            "old_semantic_nonhuman_area": sum(
                row["old_semantic_nonhuman_area"] for row in records),
            "visible_semantic_nonhuman_area": sum(
                row["visible_semantic_nonhuman_area"] for row in records),
            "old_outside_alpha_area": sum(row["old_outside_alpha_area"] for row in records),
            "visible_outside_alpha_area": sum(
                row["visible_outside_alpha_area"] for row in records),
            "geometry_added_area": sum(row["geometry_added_area"] for row in records),
            "ignore_inside_geometry_area": sum(
                row["ignore_inside_geometry_area"] for row in records),
        }
        if records and "feedback" in records[0]:
            summary["aggregate"][cam]["feedback_semantic_nonhuman_area"] = sum(
                row["feedback"]["semantic_nonhuman_area"] for row in records)
            summary["aggregate"][cam]["feedback_outside_alpha_area"] = sum(
                row["feedback"]["outside_alpha_area"] for row in records)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    clip_out = args.out_dir / args.clip.name
    clip_out.mkdir(parents=True, exist_ok=True)
    (clip_out / "summary.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    render_panel(clip_out / args.panel_name, panel_rows)
    if method_rows:
        render_panel(clip_out / "panel_lego_method_compare.jpg", method_rows)
    print(json.dumps(summary["aggregate"], indent=1), flush=True)


if __name__ == "__main__":
    main()
