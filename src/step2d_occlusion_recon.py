#!/usr/bin/env python3
"""Prepare occlusion-aware LHM++ inputs and run isolated reconstruction ablations."""
import argparse
import importlib.util
import json
import os
from pathlib import Path

import cv2
import numpy as np

WORK = Path("/mnt/d/yunfei/LiveCrowd")
from pipeline_utils import discover_persons, get_out_root
OUT = get_out_root()
AB = OUT / "occlusion_ab"
LHM = Path("/mnt/d/yunfei/dygsa/LHM-plusplus")
CKPT = LHM / "pretrained_models/models/Damo_XR_Lab--LHMPP-700M-PixelShuffle/snapshots/master"
PERSONS = tuple(discover_persons(OUT))
VARIANTS = ("baseline", "visible_dcr", "visible_square")


def crop_visible(img, mask, mode, ref_crop=None):
    if mode in ("visible_dcr", "dcr"):
        ys, xs = np.where(mask)
        if len(xs) < 50:
            raise ValueError("visible mask has too few pixels")
        x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        bw, bh = x2 - x1, y2 - y1
        bw2, bh2 = bw * 1.2, bh * 1.2
        if bh2 / bw2 < 5 / 3:
            bh2 = bw2 * 5 / 3
        else:
            bw2 = bh2 * 3 / 5
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        x0, y0 = int(round(cx - bw2 / 2)), int(round(cy - bh2 / 2))
        cw, ch = int(round(bw2)), int(round(bh2))
        out_w, out_h = 840, 504
    else:
        x0, y0, cw = int(ref_crop["x0"]), int(ref_crop["y0"]), int(ref_crop["side"])
        ch = cw
        out_w = out_h = 1024

    canvas = np.full((ch, cw, 3), 255, np.uint8)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + cw, img.shape[1]), min(y0 + ch, img.shape[0])
    if sx1 > sx0 and sy1 > sy0:
        patch = img[sy0:sy1, sx0:sx1]
        pmask = mask[sy0:sy1, sx0:sx1]
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0][pmask] = patch[pmask]
    scale = out_w / cw
    canvas = cv2.resize(canvas, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    K = np.array([[scale, 0, -x0 * scale], [0, scale, -y0 * scale], [0, 0, 1]], np.float64)
    return canvas, K, dict(x0=x0, y0=y0, width=cw, height=ch, scale=scale)


def prepare():
    img = cv2.imread(str(OUT / "gt/camA/00000.png"))
    geom = np.load(OUT / "masks/geom.npz")
    masks_meta = json.load(open(OUT / "masks/masks.json"))
    summary = {}
    for variant in VARIANTS:
        for person in PERSONS:
            dst = AB / "prepared" / variant / person
            dst.mkdir(parents=True, exist_ok=True)
            pose = json.load(open(OUT / f"pose_json/{person}/smplx_params/00000.json"))
            if variant == "baseline":
                ref = cv2.imread(str(OUT / f"assets_3dgs/{person}_ref.png"))
                visible = cv2.imread(str(OUT / f"masks/{person}.png"), cv2.IMREAD_GRAYSCALE) > 0
                crop = masks_meta[person]["ref_crop"]
                pose["focal"] = masks_meta[person]["focal"]
                pose["princpt"] = masks_meta[person]["princpt"]
                pose["img_size_wh"] = masks_meta[person]["img_size_wh"]
            else:
                visible = cv2.imread(str(OUT / f"masks/{person}.png"), cv2.IMREAD_GRAYSCALE) > 0
                mode = "dcr" if variant == "visible_dcr" else "square"
                ref, K_crop, crop = crop_visible(img, visible, mode, masks_meta[person]["ref_crop"])
                pose["focal"] = [float(K_crop[0, 0]), float(K_crop[1, 1])]
                pose["princpt"] = [float(K_crop[0, 2]), float(K_crop[1, 2])]
                pose["img_size_wh"] = [int(ref.shape[1]), int(ref.shape[0])]
            solo = np.isfinite(geom[f"z_{person}"])
            visible_body = visible & solo
            meta = dict(
                variant=variant,
                person=person,
                visible_pixels=int(visible.sum()),
                visible_body_pixels=int(visible_body.sum()),
                solo_body_pixels=int(solo.sum()),
                visible_body_fraction=float(visible_body.sum() / max(solo.sum(), 1)),
                crop=crop,
                focal=pose["focal"],
                princpt=pose["princpt"],
                img_size_wh=pose["img_size_wh"],
            )
            cv2.imwrite(str(dst / "ref.png"), ref)
            json.dump(pose, open(dst / "pose.json", "w"), indent=1)
            json.dump(meta, open(dst / "meta.json", "w"), indent=1)
            overlay = img.copy()
            overlay[visible] = (0.45 * overlay[visible] + 0.55 * np.array([0, 200, 255])).astype(np.uint8)
            cv2.imwrite(str(dst / "visible_overlay.png"), overlay)
            summary[f"{variant}/{person}"] = meta
            print(variant, person, "visible_fraction", round(meta["visible_body_fraction"], 4), "size", pose["img_size_wh"])
    json.dump(summary, open(AB / "prepared/summary.json", "w"), indent=1)


def load_exporter():
    os.chdir(LHM)
    path = LHM / "scripts/inference/to_gs_ply.py"
    spec = importlib.util.spec_from_file_location("_livecrowd_lhmpp_export", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def infer(variant, person, shape):
    if variant not in VARIANTS or shape not in ("pred", "given"):
        raise ValueError("invalid variant or shape mode")
    src = AB / "prepared" / variant / person
    dst = AB / "runs" / f"{variant}_{shape}" / person
    dst.mkdir(parents=True, exist_ok=True)
    output = dst / "posed.ply"
    if output.exists() and output.stat().st_size > 1_000_000:
        print("exists", output)
        return

    exporter = load_exporter()
    os.environ.update(APP_ENABLED="1", APP_MODEL_NAME="LHMPP-700M-PixelShuffle",
                      APP_TYPE="infer.human_lrm_a4o", NUMBA_THREADING_LAYER="omp")
    from accelerate import Accelerator
    from PIL import Image
    from core.utils.app_utils import obtain_ref_imgs

    Accelerator()
    cfg, _ = exporter.parse_app_configs({
        "LHMPP-700M-PixelShuffle": {"model_path": str(CKPT), "model_config": exporter.MODEL_CONFIG["LHMPP-700M-PixelShuffle"]}
    })
    cfg.use_smplx_shape_estimator = False
    model = exporter.build_app_model(cfg)
    model.to("cuda")
    model.eval()
    model.use_pred_shape_for_render = shape == "pred"

    image = Image.open(src / "ref.png")
    imgs = obtain_ref_imgs([(np.asarray(image),)], ref_view=8)
    ref_imgs = torch_from_numpy(imgs)
    motion = exporter._build_motion_seq_from_pose_json(str(src / "pose.json"), cfg)
    exporter.run_tpose_export(model, ref_imgs, motion, device="cuda",
                              output_ply=str(output), export_animation_pose=True)
    json.dump(dict(variant=variant, person=person, shape=shape,
                   use_pred_shape_for_render=bool(model.use_pred_shape_for_render),
                   output=str(output)), open(dst / "infer.json", "w"), indent=1)
    print("saved", output)


def torch_from_numpy(imgs):
    import torch
    return torch.from_numpy(np.stack(imgs) / 255.0).permute(0, 3, 1, 2).float().cuda()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "infer"))
    parser.add_argument("--variant", default="visible_dcr", choices=VARIANTS)
    parser.add_argument("--person", default="all", choices=(*PERSONS, "all"))
    parser.add_argument("--shape", default="pred", choices=("pred", "given"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        for person in PERSONS if args.person == "all" else (args.person,):
            infer(args.variant, person, args.shape)


if __name__ == "__main__":
    main()
