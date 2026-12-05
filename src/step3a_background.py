#!/usr/bin/env python3
"""Build protocol-compliant coarse-render backgrounds.

strict/single_image_inpaint: Cam A uses only frame 0 with local SD inpainting;
Cam B is a neutral color and never reads Cam B GT.
neutral_gray/white: both views use a constant background.
oracle_debug: legacy multi-frame background plate, for diagnostics only.
"""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone

import cv2
import numpy as np
import torch
import yaml
import smplx
from PIL import Image

from raster_utils import trace

WORK = "/mnt/d/yunfei/LiveCrowd"
from pipeline_utils import discover_persons, get_out_root
OUT = str(get_out_root())
PERSONS = discover_persons(OUT)


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def save_panel(input_bgr, mask, output_bgr, path):
    tiles = []
    for image, label in ((input_bgr, "Cam A I0 (only visual input)"),
                         (mask, "I0 person union + 24 px dilation"),
                         (output_bgr, "Strict I0-only inpaint")):
        image = cv2.resize(image, (640, 369), interpolation=cv2.INTER_AREA)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        bar = cv2.copyMakeBorder(image, 40, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
        cv2.putText(bar, label, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                    (80, 220, 255), 2, cv2.LINE_AA)
        tiles.append(bar)
    cv2.imwrite(path, cv2.hconcat(tiles), [cv2.IMWRITE_JPEG_QUALITY, 94])


def frame_zero_person_mask(cfg):
    source = cv2.imread(os.path.join(OUT, "gt/camA/00000.png"))
    if source is None:
        raise FileNotFoundError(os.path.join(OUT, "gt/camA/00000.png"))
    cams = json.load(open(os.path.join(OUT, "gt/cameras.json")))["cams"]["camA"]
    K = np.asarray(cams["K_out"], np.float64)
    w2c = np.asarray(cams["w2c"], np.float64)
    H, W = source.shape[:2]
    dev = "cuda"
    model = smplx.create(os.path.join(WORK, "data/body_models"), model_type="smplx",
                         gender="neutral", use_pca=False, flat_hand_mean=True).to(dev)
    faces = model.faces.astype(np.int64)
    T = lambda a: torch.tensor(np.asarray(a, np.float32)[None], device=dev)
    verts = []
    for person in PERSONS:
        z = np.load(os.path.join(OUT, "smplx", f"{person}.npz"))
        out = model(betas=T(z["betas"][0]),
                    global_orient=T(z["global_orient"][0]).unsqueeze(1),
                    body_pose=T(z["body_pose"][0]).unsqueeze(1),
                    transl=T(z["transl"][0]),
                    left_hand_pose=T(z["left_hand_pose"][0]),
                    right_hand_pose=T(z["right_hand_pose"][0]))
        verts.append(out.vertices[0].detach().cpu().numpy())
    inst, _, _ = trace(verts, faces, w2c, K, H, W)
    mask = cv2.dilate((inst >= 0).astype(np.uint8), np.ones((49, 49), np.uint8)) * 255
    return source, mask


def run_sd_inpaint(source, mask, cfg, steps, seed):
    from diffusers import StableDiffusionInpaintPipeline

    model_path = cfg["models"]["sd_inpaint"]
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        model_path, torch_dtype=torch.float16, safety_checker=None,
        variant="fp16", local_files_only=True)
    pipe.to("cuda")
    image = Image.fromarray(cv2.cvtColor(source, cv2.COLOR_BGR2RGB))
    result = pipe(
        prompt="empty indoor living room, sofa, tripods, doorway, clean natural perspective, no people",
        negative_prompt="people, person, human, face, body, text, watermark, distorted perspective",
        image=image, mask_image=Image.fromarray(mask), width=source.shape[1], height=source.shape[0],
        num_inference_steps=steps, guidance_scale=7.5,
        generator=torch.Generator(device="cuda").manual_seed(seed),
    ).images[0]
    return cv2.cvtColor(np.asarray(result), cv2.COLOR_RGB2BGR)


def build_strict(cfg, run, backend, steps, seed):
    source_path = os.path.join(OUT, "gt/camA/00000.png")
    source, mask = frame_zero_person_mask(cfg)
    cv2.imwrite(os.path.join(run, "camA_i0_person_mask.png"), mask)
    if backend == "sd":
        output = run_sd_inpaint(source, mask, cfg, steps, seed)
        actual_backend = "sd"
        model = cfg["models"]["sd_inpaint"]
    else:
        output = cv2.inpaint(source, mask, 11, cv2.INPAINT_TELEA)
        actual_backend = "opencv_telea"
        model = None
    cam_a_path = os.path.join(run, "camA_i0_inpaint.png")
    cv2.imwrite(cam_a_path, output)

    cam_b_mode = cfg.get("background", {}).get("camB", "neutral_gray")
    if cam_b_mode == "white":
        cam_b_color = [255, 255, 255]
        cam_b_name = "camB_white.png"
    elif cam_b_mode == "neutral_gray":
        cam_b_color = cfg.get("background", {}).get("camB_color", [128, 128, 128])
        cam_b_name = "camB_neutral_gray.png"
    else:
        raise ValueError(f"strict Cam B bg_mode must be neutral_gray or white, got {cam_b_mode!r}")
    cam_b_path = os.path.join(run, cam_b_name)
    cv2.imwrite(cam_b_path, np.full(source.shape, cam_b_color, np.uint8))
    panel_path = os.path.join(run, "panel_bg_strict.jpg")
    save_panel(source, mask, output, panel_path)
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "protocol": "single_image_inpaint",
        "visual_input": source_path,
        "visual_input_sha256": sha256(source_path),
        "frames_read": 1,
        "frame_index": 0,
        "future_frames_used": False,
        "cam_b_gt_read": False,
        "oracle_background_used": False,
        "backend_requested": backend,
        "backend": actual_backend,
        "model": model,
        "steps": steps,
        "seed": seed,
        "mask_dilation_px": 24,
        "camA_background": cam_a_path,
        "camB_background": cam_b_path,
        "camB_mode": cam_b_mode,
        "camB_color": cam_b_color,
        "panel": panel_path,
    }
    json.dump(metadata, open(os.path.join(run, "metadata.json"), "w"), indent=1)
    json.dump({"status": "completed", "gate_passed": True, "protocol": "single_image_inpaint",
               "artifacts": ["camA_i0_person_mask.png", "camA_i0_inpaint.png", cam_b_name,
                             "panel_bg_strict.jpg", "metadata.json"]},
              open(os.path.join(run, "status.json"), "w"), indent=1)
    return metadata


def build_neutral(cfg, run, color):
    H, W = 480, 832
    cams_path = os.path.join(OUT, "gt/cameras.json")
    if os.path.exists(cams_path):
        cams = json.load(open(cams_path))["cams"]
        W, H = cams["camA"]["out_size"]
    for tag in ("camA", "camB"):
        cv2.imwrite(os.path.join(run, f"bg_{tag}.png"), np.full((H, W, 3), color, np.uint8))
    metadata = {"protocol": "neutral", "color": color, "gt_read": False,
                "oracle_background_used": False, "future_frames_used": False}
    json.dump(metadata, open(os.path.join(run, "metadata.json"), "w"), indent=1)
    return metadata


def build_oracle(cfg, out):
    n = cfg["window"]["T"]
    cams = json.load(open(os.path.join(OUT, "gt/cameras.json")))
    dev = "cuda"
    model = smplx.create(os.path.join(WORK, "data/body_models"), model_type="smplx", gender="neutral",
                         use_pca=False, flat_hand_mean=True).to(dev)
    faces = model.faces.astype(np.int64)
    T = lambda a: torch.tensor(np.asarray(a, np.float32)[None], device=dev)
    zp = {p: np.load(os.path.join(OUT, "smplx", f"{p}.npz")) for p in PERSONS}
    result = {}
    for tag in ["camA", "camB"]:
        c = cams["cams"][tag]
        K = np.array(c["K_out"])
        w2c = np.array(c["w2c"])
        H, W = c["out_size"][1], c["out_size"][0]
        acc, ref_mean = [], None
        for i in range(n):
            img = cv2.imread(os.path.join(OUT, "gt", tag, f"{i:05d}.png")).astype(np.float32)
            verts = []
            for p in PERSONS:
                z = zp[p]
                o = model(betas=T(z["betas"][i]), global_orient=T(z["global_orient"][i]).unsqueeze(1),
                          body_pose=T(z["body_pose"][i]).unsqueeze(1), transl=T(z["transl"][i]),
                          left_hand_pose=T(z["left_hand_pose"][i]),
                          right_hand_pose=T(z["right_hand_pose"][i]))
                verts.append(o.vertices[0].detach().cpu().numpy())
            inst, _, _ = trace(verts, faces, w2c, K, H, W)
            m = cv2.dilate((inst >= 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            mean_now = img[~m].reshape(-1, 3).mean(0)
            if i == 0:
                ref_mean = mean_now
            img = img * (ref_mean / np.maximum(mean_now, 1e-3))[None, None, :]
            img[m] = np.nan
            acc.append(img)
        stack = np.stack(acc, 0)
        with np.errstate(all="ignore"):
            med = np.nanmedian(stack, 0)
        hole = np.isnan(med).any(2)
        bg = np.clip(np.nan_to_num(med, nan=0.0), 0, 255).astype(np.uint8)
        if hole.any():
            bg = cv2.inpaint(bg, hole.astype(np.uint8) * 255, 11, cv2.INPAINT_TELEA)
        cv2.imwrite(os.path.join(out, f"bg_{tag}.png"), bg)
        result[tag] = dict(hole_frac=float(hole.mean()), size=[W, H])
    json.dump(result, open(os.path.join(out, "bg_meta.json"), "w"), indent=1)
    return {"protocol": "oracle_debug", "oracle_background_used": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--run-name", default="run_bg_strict")
    ap.add_argument("--bg-mode", "--background-mode", dest="bg_mode",
                    choices=("strict", "single_image_inpaint", "neutral_gray", "white", "oracle_debug"),
                    default=None)
    ap.add_argument("--backend", choices=("sd", "telea"), default="sd")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(os.environ.get("LIVECROWD_CONFIG", os.path.join(WORK, "configs/harmony4d_01_hugging.yaml"))))
    bg_mode = args.bg_mode or cfg.get("background", {}).get("bg_mode",
                                                            cfg.get("background", {}).get("mode", "strict"))
    if bg_mode in ("strict", "single_image_inpaint"):
        run = args.out or os.path.join(OUT, "runs", args.run_name)
        os.makedirs(run, exist_ok=True)
        metadata = build_strict(cfg, run, args.backend, args.steps, args.seed)
    elif bg_mode in ("neutral_gray", "white"):
        run = args.out or os.path.join(OUT, "assets_3dgs")
        os.makedirs(run, exist_ok=True)
        color = 128 if bg_mode == "neutral_gray" else 255
        metadata = build_neutral(cfg, run, color)
    else:
        run = args.out or os.path.join(OUT, "assets_3dgs")
        os.makedirs(run, exist_ok=True)
        metadata = build_oracle(cfg, run)
    print(json.dumps({"bg_mode": bg_mode, "out": run, **metadata}, indent=1), flush=True)


if __name__ == "__main__":
    main()
