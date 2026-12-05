#!/usr/bin/env python3
"""Create strict I0-only Cam A background and neutral cross-view background."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

from pipeline_utils import discover_persons, get_out_root

WORK = Path("/mnt/d/yunfei/LiveCrowd")
OUT = get_out_root()
CONFIG = Path(os.environ.get("LIVECROWD_CONFIG", str(WORK / "configs/harmony4d_01_hugging.yaml")))
MODEL = Path(yaml.safe_load(open(CONFIG))["models"]["sd_inpaint"])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def panel(input_bgr, mask, output_bgr, path):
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
    cv2.imwrite(str(path), cv2.hconcat(tiles), [cv2.IMWRITE_JPEG_QUALITY, 94])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="run_bg_strict")
    parser.add_argument("--backend", choices=("sd", "telea"), default="sd")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    run = OUT / "runs" / args.run_name
    run.mkdir(parents=True, exist_ok=True)
    (run / "logs").mkdir(exist_ok=True)
    output_path = run / "camA_i0_inpaint.png"
    status_path = run / "status.json"
    if output_path.exists() and status_path.exists() and not args.force:
        print("already completed", run)
        return

    source = OUT / "gt/camA/00000.png"
    input_bgr = cv2.imread(str(source))
    if input_bgr is None:
        raise FileNotFoundError(source)
    union = np.zeros(input_bgr.shape[:2], np.uint8)
    for person in discover_persons(OUT):
        mask = cv2.imread(str(OUT / f"masks/{person}.png"), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(OUT / f"masks/{person}.png")
        union = np.maximum(union, mask)
    mask = cv2.dilate(union, np.ones((49, 49), np.uint8))
    cv2.imwrite(str(run / "camA_i0_person_mask.png"), mask)

    if args.backend == "sd":
        from diffusers import StableDiffusionInpaintPipeline
        pipe = StableDiffusionInpaintPipeline.from_pretrained(
            str(MODEL), torch_dtype=torch.float16, safety_checker=None,
            variant="fp16", use_safetensors=True, local_files_only=True)
        pipe.to("cuda")
        image = Image.fromarray(cv2.cvtColor(input_bgr, cv2.COLOR_BGR2RGB))
        mask_image = Image.fromarray(mask)
        result = pipe(
            prompt="empty indoor living room, sofa, tripods, doorway, clean natural perspective, no people",
            negative_prompt="people, person, human, face, body, text, watermark, distorted perspective",
            image=image, mask_image=mask_image, width=832, height=480,
            num_inference_steps=args.steps, guidance_scale=7.5,
            generator=torch.Generator(device="cuda").manual_seed(args.seed),
        ).images[0]
        output_bgr = cv2.cvtColor(np.asarray(result), cv2.COLOR_RGB2BGR)
    else:
        output_bgr = cv2.inpaint(input_bgr, mask, 11, cv2.INPAINT_TELEA)

    cv2.imwrite(str(output_path), output_bgr)
    neutral = np.full(input_bgr.shape, 128, np.uint8)
    cv2.imwrite(str(run / "camB_neutral_gray.png"), neutral)
    panel(input_bgr, mask, output_bgr, run / "panel_bg_strict.jpg")
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "visual_input": str(source),
        "visual_input_sha256": sha256(source),
        "backend": args.backend,
        "model": str(MODEL) if args.backend == "sd" else "opencv_telea",
        "steps": args.steps,
        "seed": args.seed,
        "mask_dilation_px": 24,
        "oracle_background_used": False,
        "future_frames_used": False,
        "camA_background": str(output_path),
        "camB_neutral": str(run / "camB_neutral_gray.png"),
        "panel": str(run / "panel_bg_strict.jpg"),
    }
    json.dump(metadata, open(run / "metadata.json", "w"), indent=1)
    json.dump({"step": args.run_name, "status": "completed", "gate_passed": True,
               "completed_at": datetime.now(timezone.utc).isoformat(),
               "protocol": "I0-only Cam A background; neutral Cam B; no oracle plate",
               "artifacts": ["camA_i0_inpaint.png", "camA_i0_person_mask.png",
                             "camB_neutral_gray.png", "panel_bg_strict.jpg", "metadata.json"]},
              open(status_path, "w"), indent=1)
    print("saved", run, flush=True)


if __name__ == "__main__":
    main()
