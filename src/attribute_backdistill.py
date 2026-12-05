#!/usr/bin/env python3
import json
import sys
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
from gsplat import rasterization
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import structural_similarity

WORK = Path("/mnt/d/yunfei/LiveCrowd")
OUT = WORK / "outputs/01_hugging_clip0"
DEST = OUT / "eval/backdistill_attribution"
sys.path.insert(0, str(WORK / "src"))
from step3_lbs import bone_transforms, build_model, deform_relative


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
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    return mask > 0


def to_tensor(image):
    return torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)


def crop_i0(person):
    image = load_rgb(OUT / "gt/camA/00000.png")
    mask = load_mask(OUT / f"masks/{person}.png")
    ys, xs = np.where(mask)
    h, w = mask.shape
    x0, x1 = max(0, int(xs.min()) - 20), min(w, int(xs.max()) + 21)
    y0, y1 = max(0, int(ys.min()) - 20), min(h, int(ys.max()) + 21)
    return image[y0:y1, x0:x1], mask[y0:y1, x0:x1]


def head_torso_crop(image, mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return image
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    w, h = x1 - x0, y1 - y0
    cx = (x0 + x1) // 2
    xa, xb = max(0, cx - int(w * 0.38)), min(image.shape[1], cx + int(w * 0.38))
    ya, yb = y0, min(image.shape[0], y0 + int(h * 0.62))
    return image[ya:yb, xa:xb]


def render_person(person, model):
    metadata = json.loads((OUT / f"multiview_refiner_inputs/{person}/metadata.json").read_text())
    asset = np.load(OUT / f"occlusion_ab/final_multiview/{person}_rel.npz")
    pose = np.load(OUT / f"smplx/{person}.npz")
    transforms = bone_transforms(
        model, pose["betas"][0], pose["global_orient"][0], pose["body_pose"][0],
        pose["left_hand_pose"][0], pose["right_hand_pose"][0])
    xyz, quat = deform_relative(
        asset["p0"], asset["quat0"], transforms, asset["A0"], asset["idx"],
        asset["w"], asset["trans0"], pose["transl"][0])
    tensors = [torch.from_numpy(x.astype(np.float32)).cuda() for x in
               (xyz, quat, asset["scale"], asset["opacity"], asset["color"])]
    rendered_dir = DEST / "rendered" / person
    rendered_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for view in metadata["views"]:
        w2c = torch.from_numpy(np.asarray(view["w2c"], np.float32))[None].cuda()
        K = torch.from_numpy(np.asarray(view["K"], np.float32))[None].cuda()
        with torch.no_grad():
            rgb, alpha, _ = rasterization(
                tensors[0], tensors[1] / tensors[1].norm(dim=1, keepdim=True),
                tensors[2], tensors[3], tensors[4], w2c, K, 512, 512,
                near_plane=0.05, far_plane=30.0, sh_degree=None, render_mode="RGB")
        rgb = rgb[0].clamp(0, 1).cpu().numpy()
        alpha = alpha[0, ..., 0].cpu().numpy()
        composed = np.clip(rgb * alpha[..., None] + 0.5 * (1 - alpha[..., None]), 0, 1)
        image = (composed * 255).astype(np.uint8)
        cv2.imwrite(str(rendered_dir / f"view_{view['view']:02d}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        results.append(image)
    return metadata, results


def sharpness(image, mask):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F)[mask].var())


def color_stats(image, mask):
    rgb = image[mask].mean(axis=0)
    return {"rgb_mean": [float(x) for x in rgb], "brightness": float(rgb.mean())}


def fit_metrics(pseudo, rendered, mask, lpips_model):
    mse = float(np.mean((pseudo[mask].astype(np.float32) - rendered[mask].astype(np.float32)) ** 2))
    psnr = float(10 * np.log10((255.0 ** 2) / max(mse, 1e-12)))
    _, ssim_map = structural_similarity(pseudo, rendered, channel_axis=2, data_range=255, full=True)
    ssim_value = float(ssim_map[mask].mean())
    p = to_tensor(pseudo)[None].cuda()
    r = to_tensor(rendered)[None].cuda()
    m = torch.from_numpy(mask.astype(np.float32))[None, None].cuda()
    p = p * m + 0.5 * (1 - m)
    r = r * m + 0.5 * (1 - m)
    with torch.no_grad():
        lp = float(lpips_model(p * 2 - 1, r * 2 - 1).mean())
    return psnr, ssim_value, lp


def person_panel(person, metadata, coarse, pseudo, rendered, metrics):
    i0, i0_mask = crop_i0(person)
    tile = 320
    label_h = 30
    header_h = 340
    width = 4 * tile + 20
    height = header_h + 4 * (tile + label_h + 8) + 8
    canvas = Image.new("RGB", (width, height), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    title_font = font(24, bold=True)
    label_font = font(17)
    small_font = font(15)
    draw.text((10, 10), f"{person} | Back-Distilled attribution", font=title_font, fill=(255, 255, 255))
    draw.text((10, 48), "Cam A I0 visible crop", font=label_font, fill=(255, 255, 255))
    i0_panel = Image.fromarray(i0).resize((300, 300), Image.Resampling.LANCZOS)
    canvas.paste(i0_panel, (10, 80))
    i0_stats = metrics["color"]["i0_visible"]
    draw.text((330, 90), f"I0 RGB mean: {i0_stats['rgb_mean'][0]:.1f}, {i0_stats['rgb_mean'][1]:.1f}, {i0_stats['rgb_mean'][2]:.1f}", font=label_font, fill=(255, 255, 255))
    draw.text((330, 125), f"I0 brightness: {i0_stats['brightness']:.1f}", font=label_font, fill=(255, 255, 255))
    draw.text((330, 175), "Fit to pseudo GT (16-view mean)", font=label_font, fill=(255, 255, 255))
    draw.text((330, 210), f"PSNR {metrics['fit']['psnr']:.2f} | SSIM {metrics['fit']['ssim']:.4f} | LPIPS {metrics['fit']['lpips']:.4f}", font=label_font, fill=(255, 255, 255))
    draw.text((330, 255), "Sharpness Coarse / Pseudo / 3DGS", font=label_font, fill=(255, 255, 255))
    draw.text((330, 290), f"{metrics['sharpness']['coarse']:.1f} / {metrics['sharpness']['pseudo']:.1f} / {metrics['sharpness']['rendered']:.1f}", font=label_font, fill=(255, 255, 255))
    columns = ["Coarse input", "SD-Turbo pseudo GT", "3DGS re-render", "Head+torso: pseudo | 3DGS"]
    for col, title in enumerate(columns):
        draw.text((10 + col * tile, header_h - 24), title, font=small_font, fill=(255, 255, 255))
    for row, view_index in enumerate([0, 4, 8, 12]):
        y = header_h + row * (tile + label_h + 8)
        mask = load_mask(metadata["views"][view_index]["mask"])
        images = [coarse[view_index], pseudo[view_index], rendered[view_index]]
        for col, image in enumerate(images):
            panel = Image.fromarray(image).resize((tile, tile), Image.Resampling.LANCZOS)
            canvas.paste(panel, (10 + col * tile, y))
        p_crop = head_torso_crop(pseudo[view_index], mask)
        r_crop = head_torso_crop(rendered[view_index], mask)
        p_panel = Image.fromarray(p_crop).resize((tile // 2, tile), Image.Resampling.LANCZOS)
        r_panel = Image.fromarray(r_crop).resize((tile // 2, tile), Image.Resampling.LANCZOS)
        canvas.paste(p_panel, (10 + 3 * tile, y))
        canvas.paste(r_panel, (10 + 3 * tile + tile // 2, y))
        draw.text((12, y + tile + 4), f"{metadata['views'][view_index]['angle_deg']:.1f} deg", font=label_font, fill=(255, 255, 255))
    canvas.save(DEST / f"panel_attr_p{person[-1]}.jpg", quality=95)


def consistency_panel(all_data):
    tile = 320
    label_h = 32
    width = 3 * tile + 20
    height = 4 * (tile + label_h + 8) + 50
    canvas = Image.new("RGB", (width, height), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    title_font = font(22, bold=True)
    draw.text((10, 8), "Adjacent 22.5deg consistency | pseudo GT vs 3DGS", font=title_font, fill=(255, 255, 255))
    row = 0
    for person in ["person_0", "person_1"]:
        metadata, coarse, pseudo, rendered, _ = all_data[person]
        for label, images in [("SD-Turbo pseudo GT", pseudo), ("3DGS re-render", rendered)]:
            y = 45 + row * (tile + label_h + 8)
            for col, view_index in enumerate([3, 4, 5]):
                panel = Image.fromarray(images[view_index]).resize((tile, tile), Image.Resampling.LANCZOS)
                canvas.paste(panel, (10 + col * tile, y))
                draw.text((12 + col * tile, y + tile + 4), f"{person} {label} | {metadata['views'][view_index]['angle_deg']:.1f} deg", font=font(14), fill=(255, 255, 255))
            row += 1
    canvas.save(DEST / "panel_attr_mv_consistency.jpg", quality=95)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    model = build_model("cuda")
    lpips_model = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
    lpips_model.requires_grad_(False)
    all_data = {}
    summary = {}
    for person in ["person_0", "person_1"]:
        metadata, rendered = render_person(person, model)
        coarse = [load_rgb(v["coarse_rgb"]) for v in metadata["views"]]
        pseudo = [load_rgb(OUT / f"multiview_refiner_pseudo_gt/{person}/view_{i:02d}/pseudo_gt_rgb.jpg") for i in range(16)]
        masks = [load_mask(v["mask"]) for v in metadata["views"]]
        fits = []
        sharpness_values = {"coarse": [], "pseudo": [], "rendered": []}
        color_values = {"coarse": [], "pseudo": [], "rendered": []}
        for i in range(16):
            fits.append(fit_metrics(pseudo[i], rendered[i], masks[i], lpips_model))
            sharpness_values["coarse"].append(sharpness(coarse[i], masks[i]))
            sharpness_values["pseudo"].append(sharpness(pseudo[i], masks[i]))
            sharpness_values["rendered"].append(sharpness(rendered[i], masks[i]))
            color_values["coarse"].append(color_stats(coarse[i], masks[i]))
            color_values["pseudo"].append(color_stats(pseudo[i], masks[i]))
            color_values["rendered"].append(color_stats(rendered[i], masks[i]))
        i0, i0_mask = crop_i0(person)
        metrics = {
            "fit": {
                "psnr": float(np.mean([x[0] for x in fits])),
                "ssim": float(np.mean([x[1] for x in fits])),
                "lpips": float(np.mean([x[2] for x in fits])),
            },
            "sharpness": {key: float(np.mean(values)) for key, values in sharpness_values.items()},
            "color": {
                "i0_visible": color_stats(i0, i0_mask),
                "coarse": {key: float(np.mean([v[key] for v in color_values["coarse"]])) for key in ["brightness"]},
                "pseudo": {key: float(np.mean([v[key] for v in color_values["pseudo"]])) for key in ["brightness"]},
                "rendered": {key: float(np.mean([v[key] for v in color_values["rendered"]])) for key in ["brightness"]},
            },
        }
        for key in ["coarse", "pseudo", "rendered"]:
            metrics["color"][key]["rgb_mean"] = [float(np.mean([v["rgb_mean"][c] for v in color_values[key]])) for c in range(3)]
        metrics["sharpness"]["pseudo_over_coarse"] = metrics["sharpness"]["pseudo"] / metrics["sharpness"]["coarse"]
        metrics["sharpness"]["rendered_over_pseudo"] = metrics["sharpness"]["rendered"] / metrics["sharpness"]["pseudo"]
        summary[person] = metrics
        all_data[person] = (metadata, coarse, pseudo, rendered, metrics)
        person_panel(person, metadata, coarse, pseudo, rendered, metrics)
        print(person, json.dumps(metrics), flush=True)
    consistency_panel(all_data)
    (DEST / "attribution_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
