#!/usr/bin/env python3
"""LoRA inference and matched neural Base/LORM evaluation for Harmony4D 01_hugging."""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

WORK = Path("/mnt/d/yunfei/LiveCrowd")
from pipeline_utils import discover_persons, get_out_root
OUT = get_out_root()
PERSONS = discover_persons(OUT)
sys.path.insert(0, str(WORK / "src"))
import train_lorm_student_lhmpp as lorm


def load_student(checkpoint, device, train_points=None):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    metadata = payload.get("metadata", {})
    points = int(train_points or metadata.get("inference_points", metadata.get("train_points", 40000)))
    model = lorm.build_lhmpp_model(device, train_points=points)
    injected = lorm.inject_lhmpp_lora(
        model, rank=int(metadata.get("rank", 32)),
        neural_rank=int(metadata.get("neural_rank", 32)),
        appearance_only=bool(metadata.get("appearance_only", False)),
        conv_rank=int(metadata.get("conv_rank", 8)),
    )
    model._livecrowd_injected = injected
    lorm.load_lora(checkpoint, injected)
    visible_rank = int(metadata.get("visible_rank", 8))
    model.visible_color_lora = lorm.GaussianColorLoRA(visible_rank).to(device)
    model.visible_fusion_lora = lorm.VisibleRenderFusionLoRA(visible_rank).to(device)
    if metadata.get("use_visible_projection"):
        model.visible_color_lora.load_state_dict(payload["visible_color_lora"])
        model.visible_fusion_lora.load_state_dict(payload["visible_fusion_lora"])
    model.eval()
    model.use_pred_shape_for_render = False
    return model, payload


def crop_pad(array, mask, fill):
    ys, xs = np.where(mask > 0)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    cropped = array[y0:y1, x0:x1]
    h, w = cropped.shape[:2]
    if h / w < 5.0 / 3:
        canvas_h, canvas_w = max(h, int(round(w * 5.0 / 3))), w
        top, left = (canvas_h - h) // 2, 0
    else:
        canvas_w, canvas_h = max(w, int(round(h * 3.0 / 5))), h
        top, left = 0, (canvas_w - w) // 2
    padded = np.pad(
        cropped,
        ((top, canvas_h - h - top), (left, canvas_w - w - left))
        + ((0, 0),) * (cropped.ndim - 2),
        constant_values=fill,
    )
    meta = {"x0": int(x0), "y0": int(y0), "canvas_w": canvas_w, "canvas_h": canvas_h,
            "pad_left": left, "pad_top": top}
    return padded, meta


def pose_tensors(raw, device):
    result = {}
    for key in ("root_pose", "body_pose", "jaw_pose", "leye_pose", "reye_pose",
                "lhand_pose", "rhand_pose", "expr", "trans"):
        value = torch.as_tensor(raw[key], dtype=torch.float32, device=device)
        if key == "expr" and value.numel() == 0:
            value = torch.zeros(100, device=device)
        result[key] = value.reshape(1, 1, *value.shape)
    result["betas"] = torch.as_tensor(raw["betas"], dtype=torch.float32, device=device).reshape(1, -1)
    return result


def harmony_batch(person, source_size, device, prepared_variant="baseline"):
    from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle
    import smplx
    from raster_utils import trace

    prepared = OUT / "occlusion_ab/prepared" / prepared_variant / person
    raw = json.loads((prepared / "pose.json").read_text())
    crop_meta = json.loads((prepared / "meta.json").read_text())["crop"]
    ref_bgr = cv2.imread(str(prepared / "ref.png"))
    ref_rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)
    if prepared_variant == "baseline":
        source_bgr = cv2.imread(str(OUT / "gt/camA/00000.png"))
        source_rgb = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2RGB)
        visible = cv2.imread(str(OUT / f"masks/{person}.png"), cv2.IMREAD_GRAYSCALE) > 0
        occluded_full = np.full_like(source_rgb, 255)
        occluded_full[visible] = source_rgb[visible]
        x0, y0 = crop_meta["x0"], crop_meta["y0"]
        side = crop_meta["side"]
        crop_rgb = np.full((side, side, 3), 255, np.uint8)
        sx0, sy0 = max(x0, 0), max(y0, 0)
        sx1, sy1 = min(x0 + side, source_rgb.shape[1]), min(y0 + side, source_rgb.shape[0])
        crop_rgb[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = occluded_full[sy0:sy1, sx0:sx1]
        ref_rgb = cv2.resize(crop_rgb, (ref_rgb.shape[1], ref_rgb.shape[0]), interpolation=cv2.INTER_AREA)
    geom = np.load(OUT / "masks/geom.npz")
    full_mask = np.isfinite(geom[f"z_{person}"]).astype(np.uint8) * 255
    smplx_faces = smplx.create(str(WORK / "data/body_models"), model_type="smplx", gender="neutral",
                               use_pca=False, flat_hand_mean=True, batch_size=1).faces.astype(np.int64)
    x0, y0 = crop_meta["x0"], crop_meta["y0"]
    cw = crop_meta.get("width", crop_meta.get("side"))
    ch = crop_meta.get("height", crop_meta.get("side"))
    crop_mask = np.zeros((ch, cw), np.uint8)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + cw, full_mask.shape[1]), min(y0 + ch, full_mask.shape[0])
    crop_mask[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = full_mask[sy0:sy1, sx0:sx1]
    prepared_mask = cv2.resize(crop_mask, (ref_rgb.shape[1], ref_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    rgb_crop, second = crop_pad(ref_rgb, prepared_mask, 255)
    mask_crop, _ = crop_pad(prepared_mask, prepared_mask, 0)
    input_w = max(14, int(round(source_size / 14)) * 14)
    input_h = max(14, int(round(source_size * 5.0 / 3 / 14)) * 14)
    rgb = cv2.resize(rgb_crop, (input_w, input_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    mask = cv2.resize(mask_crop, (input_w, input_h), interpolation=cv2.INTER_NEAREST) > 0
    visible = (rgb.min(2) < 0.98) & mask
    occlusion = mask & ~visible
    appearance = np.concatenate([rgb * visible[..., None], visible[..., None].astype(np.float32)], axis=2)

    cameras = json.loads((OUT / "gt/cameras.json").read_text())["cams"]
    cam_a, cam_b = cameras["camA"], cameras["camB"]
    k_a = np.asarray(cam_a["K_out"], dtype=np.float64)
    scale_x, scale_y = ref_rgb.shape[1] / cw, ref_rgb.shape[0] / ch
    k_crop = k_a.copy()
    k_crop[0, 0] *= scale_x
    k_crop[1, 1] *= scale_y
    k_crop[0, 2] = (k_crop[0, 2] - x0) * scale_x
    k_crop[1, 2] = (k_crop[1, 2] - y0) * scale_y
    final_x, final_y = input_w / second["canvas_w"], input_h / second["canvas_h"]
    source_intr = np.eye(4, dtype=np.float64)
    source_intr[0, 0] = k_crop[0, 0] * final_x
    source_intr[1, 1] = k_crop[1, 1] * final_y
    source_intr[0, 2] = (k_crop[0, 2] - second["x0"] + second["pad_left"]) * final_x
    source_intr[1, 2] = (k_crop[1, 2] - second["y0"] + second["pad_top"]) * final_y

    pose_a = pose_tensors(raw, device)
    w2c_a = torch.as_tensor(cam_a["w2c"], dtype=torch.float32, device=device)
    w2c_b = torch.as_tensor(cam_b["w2c"], dtype=torch.float32, device=device)
    c2w_a = torch.eye(4, device=device)
    c2w_b = torch.eye(4, device=device)
    relative = w2c_b[:3, :3] @ w2c_a[:3, :3].T
    root_b = relative @ axis_angle_to_matrix(pose_a["root_pose"][:, 0])
    pose_b = {key: value.clone() for key, value in pose_a.items()}
    pose_b["root_pose"] = matrix_to_axis_angle(root_b)[:, None]
    pose_b["trans"] = (relative @ (pose_a["trans"][:, 0] - w2c_a[:3, 3]).unsqueeze(-1)).squeeze(-1)
    pose_b["trans"] = (pose_b["trans"] + w2c_b[:3, 3])[:, None]
    decoded = {}
    for key, value in pose_a.items():
        decoded[key] = value if key == "betas" else torch.cat([value, pose_b[key]], dim=1)

    render_w, render_h, scale = 308, 182, 0.25
    canvas_w, canvas_h = render_w * 4, render_h * 4
    target_intr = torch.eye(4, dtype=torch.float32, device=device)[None, None].repeat(1, 2, 1, 1)
    offsets = []
    for view, cam in enumerate((cam_a, cam_b)):
        k = np.asarray(cam["K_out"], dtype=np.float64)
        offset_x = canvas_w / 2 - k[0, 2]
        offset_y = canvas_h / 2 - k[1, 2]
        offsets.append((offset_x, offset_y))
        target_intr[0, view, 0, 0] = k[0, 0] * scale
        target_intr[0, view, 1, 1] = k[1, 1] * scale
        target_intr[0, view, 0, 2] = canvas_w * scale / 2
        target_intr[0, view, 1, 2] = canvas_h * scale / 2
    gt_views, gt_masks = [], []
    for cam, (offset_x, offset_y) in zip((cam_a, cam_b), offsets):
        bgr = cv2.imread(str(OUT / f"gt/{'camA' if cam is cam_a else 'camB'}/00000.png"))
        rgb_gt = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt_views.append(cv2.resize(rgb_gt, (208, 120), interpolation=cv2.INTER_AREA))
        if cam is cam_a:
            mask_gt = full_mask
        else:
            _, depth_gt, _ = trace([geom[f"verts_{person}"]], smplx_faces,
                                   np.asarray(cam["w2c"], dtype=np.float64),
                                   np.asarray(cam["K_out"], dtype=np.float64),
                                   int(cam["out_size"][1]), int(cam["out_size"][0]))
            mask_gt = np.isfinite(depth_gt).astype(np.uint8) * 255
        gt_masks.append(cv2.resize(mask_gt, (208, 120), interpolation=cv2.INTER_NEAREST))
    gt = torch.from_numpy(np.stack(gt_views).astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
    gt_person_mask = torch.from_numpy(np.stack(gt_masks).astype(np.float32) / 255.0)[:, None].to(device)
    zero = lambda *shape: torch.zeros(1, 1, *shape, device=device)
    recon = {"betas": pose_a["betas"], "root_pose": zero(3), "body_pose": zero(21, 3),
             "jaw_pose": zero(3), "leye_pose": zero(3), "reye_pose": zero(3),
             "lhand_pose": zero(15, 3), "rhand_pose": zero(15, 3), "expr": zero(100), "trans": zero(3)}
    return {
        "clean_image": torch.from_numpy(rgb).float().permute(2, 0, 1)[None, None].to(device),
        "occluded_image": torch.from_numpy(rgb).float().permute(2, 0, 1)[None, None].to(device),
        "occlusion_mask": torch.from_numpy(occlusion.astype(np.float32))[None, None, None].to(device),
        "appearance_map": torch.from_numpy(appearance).float().permute(2, 0, 1)[None, None].to(device),
        "person_mask": torch.from_numpy(mask.astype(np.float32))[None, None].to(device),
        "source_c2ws": c2w_a[None, None],
        "source_intrs": torch.from_numpy(source_intr).float()[None, None].to(device),
        "recon": recon, "decoded_1v": decoded,
        "c2ws": torch.stack([c2w_a, c2w_b])[None],
        "intrs": target_intr, "bg": torch.ones(1, 2, 3, device=device),
        "gt": gt, "gt_person_mask": gt_person_mask, "render_h": render_h, "render_w": render_w,
        "view_indices": ["camA", "camB"], "target_offsets": offsets,
        "effective_occlusion_ratio": float(occlusion.sum() / max(mask.sum(), 1)),
    }


def crop_render(rendered, batch):
    outputs = []
    for view, (offset_x, offset_y) in enumerate(batch["target_offsets"]):
        x, y = round(offset_x * 0.25), round(offset_y * 0.25)
        outputs.append(rendered[view, :, y:y + 120, x:x + 208])
    return torch.stack(outputs)


def make_panel(path, source, base, student, gt, metrics):
    tile_w, tile_h, label_h, pad = 208, 120, 24, 3
    canvas = np.full((2 * (tile_h + label_h + pad) + pad, 4 * (tile_w + pad) + pad, 3), 24, np.uint8)
    columns = ("Input I_occ", "Base neural", "LORM neural", "GT")
    for row, view in enumerate(("camA", "camB")):
        tensors = (source, base[view], student[view], gt[view])
        for col, (label, tensor) in enumerate(zip(columns, tensors)):
            image = (tensor.permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)[:, :, ::-1]
            scale = min(tile_w / image.shape[1], tile_h / image.shape[0])
            resized = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)),
                                 interpolation=cv2.INTER_AREA)
            fitted = np.full((tile_h, tile_w, 3), 255, np.uint8)
            top, left = (tile_h - resized.shape[0]) // 2, (tile_w - resized.shape[1]) // 2
            fitted[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
            image = fitted
            x, y = pad + col * (tile_w + pad), pad + row * (tile_h + label_h + pad)
            cv2.rectangle(canvas, (x, y), (x + tile_w, y + label_h), (42, 42, 42), -1)
            cv2.putText(canvas, f"{view} | {label}", (x + 4, y + 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (255, 255, 255), 1, cv2.LINE_AA)
            canvas[y + label_h:y + label_h + tile_h, x:x + tile_w] = image
            if col in (1, 2):
                name = "base" if col == 1 else "student"
                cv2.putText(canvas, f"PSNR {metrics[view][name]['foreground_psnr_db']:.2f} "
                                    f"SSIM {metrics[view][name]['foreground_ssim']:.3f} "
                                    f"LPIPS {metrics[view][name]['lpips']:.3f}",
                            (x + 4, y + label_h + tile_h - 6), cv2.FONT_HERSHEY_SIMPLEX,
                            0.32, (80, 255, 160), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--person", default="all")
    parser.add_argument("--source-size", type=int, default=384)
    parser.add_argument("--prepared-variant", choices=("baseline", "visible_dcr"), default="baseline")
    parser.add_argument("--train-points", type=int, default=None)
    parser.add_argument("--device", default="0")
    parser.add_argument("--run-name", default="run_lorm_harmony_neural")
    parser.add_argument("--export-lora", help="Export a lightweight LoRA-only checkpoint without optimizer state")
    args = parser.parse_args()
    if args.export_lora:
        import hashlib
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        exported = {"step": payload["step"], "lora": payload["lora"], "metadata": payload["metadata"],
                    "visible_color_lora": payload["visible_color_lora"],
                    "visible_fusion_lora": payload["visible_fusion_lora"]}
        output = Path(args.export_lora)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(exported, str(output) + ".tmp")
        os.replace(str(output) + ".tmp", output)
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        json.dump({"status": "completed", "checkpoint": str(output), "sha256": digest,
                   "step": payload["step"], "metadata": payload["metadata"]},
                  open(str(output) + ".json", "w"), indent=1)
        print("exported", output, digest, flush=True)
        return
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    model, payload = load_student(args.checkpoint, device, args.train_points)
    metadata = payload.get("metadata", {})
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    root = OUT / "runs" / f"{args.run_name}_{stamp}"
    root.mkdir(parents=True, exist_ok=True)
    import lpips
    perceptual = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    summary = {"checkpoint": args.checkpoint, "metadata": metadata,
               "render_mode": "raw_neural_no_alpha_composite", "persons": {}}
    for person in PERSONS if args.person == "all" else (args.person,):
        batch = harmony_batch(person, args.source_size, device, args.prepared_variant)
        base = lorm.forward_render(model, batch, occluded=True, adapters=False,
                                   use_neural_mask=False)
        student = lorm.forward_render(
            model, batch, occluded=True, adapters=True,
            use_neural_mask=False,
            mask_encoder_features=bool(metadata.get("mask_encoder_features", False)),
            use_appearance_adapter=bool(metadata.get("use_appearance_adapter", False)),
            use_visible_projection=bool(metadata.get("use_visible_projection", False)),
            visible_color_lora=model.visible_color_lora,
            visible_fusion_lora=model.visible_fusion_lora,
        )
        base, student = crop_render(base, batch), crop_render(student, batch)
        source = batch["occluded_image"][0, 0]
        metrics = {}
        with torch.no_grad():
            for view, name in enumerate(("camA", "camB")):
                metrics[name] = {}
                person_mask = batch["gt_person_mask"][view, 0]
                ys, xs = torch.where(person_mask > 0.5)
                y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
                for method, render in (("base", base[view]), ("student", student[view])):
                    values = lorm.render_metrics(render, batch["gt"][view], person_mask)
                    render_crop = F.interpolate(render[None, :, y0:y1, x0:x1], size=(192, 256),
                                                mode="bilinear", align_corners=False)
                    gt_crop = F.interpolate(batch["gt"][view:view + 1, :, y0:y1, x0:x1], size=(192, 256),
                                            mode="bilinear", align_corners=False)
                    lp = perceptual(render_crop * 2 - 1, gt_crop * 2 - 1).item()
                    values["lpips"] = float(lp)
                    metrics[name][method] = values
                    cv2.imwrite(str(root / f"{person}_{name}_{method}.png"),
                                (render.permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)[:, :, ::-1])
        make_panel(root / f"panel_{person}.jpg", source, {"camA": base[0], "camB": base[1]},
                   {"camA": student[0], "camB": student[1]},
                   {"camA": batch["gt"][0], "camB": batch["gt"][1]}, metrics)
        summary["persons"][person] = {"effective_occlusion_ratio": batch["effective_occlusion_ratio"],
                                      "metrics": metrics, "panel": str(root / f"panel_{person}.jpg")}
        print(person, json.dumps(metrics), flush=True)
    json.dump(summary, open(root / "metrics.json", "w"), indent=1)
    json.dump({"status": "completed", "exit_code": 0, "checkpoint": args.checkpoint,
               "base_model": "LHMPP-700M-PixelShuffle", "purpose": "Harmony4D matched neural LoRA inference",
               "run_root": str(root), "persons": list(summary["persons"])},
              open(root / "status.json", "w"), indent=1)
    print("saved", root, flush=True)


if __name__ == "__main__":
    main()
