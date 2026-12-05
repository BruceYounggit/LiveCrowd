#!/usr/bin/env python3
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from diffusers import AutoencoderKL, StableDiffusionImg2ImgPipeline, StableDiffusionXLImg2ImgPipeline

WORK = Path("/mnt/d/yunfei/LiveCrowd")
OUT = WORK / "outputs/01_hugging_clip0"
DEST = WORK / "outputs/thuman21_refiner/probes"
SD_TURBO = Path("/root/.cache/huggingface/hub/models--stabilityai--sd-turbo/snapshots/b261bac6fd2cf515557d5d0707481eafa0485ec2")
SDXL_TURBO = Path("/root/.cache/huggingface/hub/models--stabilityai--sdxl-turbo/snapshots/71153311d3dbb46851df1931d3ca6e939de83304")
PROMPT = "a sharp realistic photo of a person, crisp fabric texture, studio neutral gray background"


def font(size, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf" if bold else "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def load_rgb(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_mask(path):
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 0


def lapvar(image, mask):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F)[mask].var())


def vae_roundtrip(vae, image):
    tensor = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)[None].cuda()
    with torch.no_grad():
        latent = vae.encode(tensor * 2 - 1).latent_dist.mode() * 0.18215
        reconstructed = vae.decode(latent / 0.18215).sample
    array = (reconstructed[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return array


def img2img(pipe, image, seed):
    pil = Image.fromarray(image)
    with torch.inference_mode():
        output = pipe(
            prompt=PROMPT,
            image=pil,
            strength=0.35,
            num_inference_steps=4,
            guidance_scale=0.0 if isinstance(pipe, StableDiffusionXLImg2ImgPipeline) else 1.0,
            generator=torch.Generator(device="cuda").manual_seed(seed),
        ).images[0]
    return np.asarray(output.convert("RGB"))


def make_panel(rows, method_sharpness):
    tile = 256
    label_h = 34
    width = 4 * tile + 20
    height = 50 + len(rows) * (tile + label_h + 8) + 8
    canvas = Image.new("RGB", (width, height), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), "Step 0 | Coarse vs v1 vs original SD-Turbo vs SDXL-Turbo (img2img s=0.35)", font=font(20, bold=True), fill=(255, 255, 255))
    methods = ["Coarse", "Refiner v1", "Original SD-Turbo", "SDXL-Turbo"]
    for col, method in enumerate(methods):
        draw.text((10 + col * tile, 38), method, font=font(15), fill=(255, 255, 255))
    for row, item in enumerate(rows):
        y = 50 + row * (tile + label_h + 8)
        for col, image in enumerate(item["images"]):
            panel = Image.fromarray(image).resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(panel, (10 + col * tile, y))
        values = [method_sharpness[item["person"]][item["view"]][m] for m in ["coarse", "v1", "sd_turbo", "sdxl_turbo"]]
        draw.text((12, y + tile + 4), f"{item['person']} {item['angle']:.1f} deg | " + " / ".join(f"{v:.1f}" for v in values), font=font(14), fill=(255, 255, 255))
    canvas.save(DEST / "panel_step0_turbo_probe.jpg", quality=95)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    vae = AutoencoderKL.from_pretrained(SD_TURBO / "vae", local_files_only=True,
                                        variant="fp16", torch_dtype=torch.float32).cuda().eval()
    vae.requires_grad_(False)
    vae_results = []
    for view in range(16):
        gt = load_rgb(WORK / f"outputs/thuman21_refiner/pilot/val/subject_0000/view_{view:02d}_gt_rgb.jpg")
        mask = load_mask(WORK / f"outputs/thuman21_refiner/pilot/val/subject_0000/view_{view:02d}_mask.png")
        reconstructed = vae_roundtrip(vae, gt)
        before = lapvar(gt, mask)
        after = lapvar(reconstructed, mask)
        vae_results.append({"view": view, "gt": before, "roundtrip": after, "ratio": after / before})
    del vae
    torch.cuda.empty_cache()

    cases = []
    for person in ["person_0", "person_1"]:
        for view in [0, 4, 8, 12]:
            coarse = load_rgb(OUT / f"multiview_refiner_inputs/{person}/view_{view:02d}/coarse_rgb.jpg")
            v1 = load_rgb(OUT / f"multiview_refiner_pseudo_gt/{person}/view_{view:02d}/pseudo_gt_rgb.jpg")
            mask = load_mask(OUT / f"multiview_refiner_inputs/{person}/view_{view:02d}/mask.png")
            cases.append({"person": person, "view": view, "angle": view * 22.5,
                          "coarse": coarse, "v1": v1, "mask": mask})

    sd_pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        SD_TURBO, local_files_only=True, variant="fp16", torch_dtype=torch.float32,
        safety_checker=None).to("cuda")
    for index, case in enumerate(cases):
        case["sd_turbo"] = img2img(sd_pipe, case["coarse"], 20261130 + index)
    del sd_pipe
    torch.cuda.empty_cache()

    sdxl_pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        SDXL_TURBO, local_files_only=True, variant="fp16", torch_dtype=torch.float16).to("cuda")
    for index, case in enumerate(cases):
        case["sdxl_turbo"] = img2img(sdxl_pipe, case["coarse"], 20261130 + index)
    del sdxl_pipe
    torch.cuda.empty_cache()

    method_sharpness = {}
    rows = []
    for case in cases:
        key = case["person"]
        method_sharpness.setdefault(key, {})[case["view"]] = {
            "coarse": lapvar(case["coarse"], case["mask"]),
            "v1": lapvar(case["v1"], case["mask"]),
            "sd_turbo": lapvar(case["sd_turbo"], case["mask"]),
            "sdxl_turbo": lapvar(case["sdxl_turbo"], case["mask"]),
        }
        rows.append({"person": case["person"], "view": case["view"], "angle": case["angle"],
                     "images": [case["coarse"], case["v1"], case["sd_turbo"], case["sdxl_turbo"]]})
    make_panel(rows, method_sharpness)
    result = {
        "vae_roundtrip": {
            "subject": "0000",
            "views": vae_results,
            "mean_ratio": float(np.mean([r["ratio"] for r in vae_results])),
            "decay_rate": float(1 - np.mean([r["ratio"] for r in vae_results])),
        },
        "img2img": {
            "strength": 0.35,
            "steps": 4,
            "prompt": PROMPT,
            "sharpness": method_sharpness,
        },
    }
    (DEST / "step0_sharpness_probe.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
