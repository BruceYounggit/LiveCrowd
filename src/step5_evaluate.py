#!/usr/bin/env python3
"""Step5: 双视角定量评测（coarse 3DGS vs Wan 精修，各自对 Harmony4D GT）。

指标（逐帧算再平均）：
  全图 : PSNR / SSIM / LPIPS(alex)
  前景 : 用 instance_mask 并集（膨胀 5px）裁剪后的 FG-PSNR / FG-SSIM / FG-LPIPS
  身份 : 每人按 instance mask 裁 bbox，与其**本视角第 0 帧 GT** 的 CLIP-I 余弦相似度
  时序 : 相邻帧 L1 差 与 相邻帧 CLIP 余弦（越大越不连贯）

  python src/step5_evaluate.py --cam camA --pred coarse
  python src/step5_evaluate.py --cam camA --pred refined_wan22/camA_s45_n21
输出: eval/metrics.json + eval/report.md
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import lpips
from skimage.metrics import structural_similarity as ssim_fn
from transformers import CLIPModel, CLIPImageProcessor

WORK = "/mnt/d/yunfei/LiveCrowd"
from pipeline_utils import discover_persons, get_out_root, load_instance_masks, load_sam2_rgb_masks, palette_bgr, union_mask
OUT = str(get_out_root())
CLIP_DIR = glob.glob("/root/.cache/huggingface/hub/models--openai--clip-vit-large-patch14/snapshots/*")[0]
PERSONS = discover_persons(OUT)


class CLIP:
    def __init__(self, dev):
        self.m = CLIPModel.from_pretrained(CLIP_DIR).to(dev).eval()
        self.proc = CLIPImageProcessor.from_pretrained(CLIP_DIR)
        self.dev = dev

    @torch.no_grad()
    def embed(self, imgs_rgb):
        x = self.proc(images=imgs_rgb, return_tensors="pt")["pixel_values"].to(self.dev)
        f = self.m.get_image_features(pixel_values=x)
        return f / f.norm(dim=-1, keepdim=True)


def load_rgb(p):
    im = cv2.imread(p)
    if im is None:
        return None
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def crop_bbox(img, mask, pad=0.15):
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return None
    h, w = img.shape[:2]
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    ph, pw = int((y1 - y0) * pad), int((x1 - x0) * pad)
    y0, y1 = max(0, y0 - ph), min(h, y1 + ph)
    x0, x1 = max(0, x0 - pw), min(w, x1 + pw)
    return img[y0:y1, x0:x1]


def masks_from_bgr(inst_bgr, persons):
    return {person: np.all(inst_bgr == np.asarray(color, np.uint8), axis=2)
            for person, color in zip(persons, palette_bgr(len(persons)))}


def person_masks(inst_bgr):
    masks = masks_from_bgr(inst_bgr, ["person_0", "person_1"])
    return masks["person_0"], masks["person_1"]


def neutral_gt(gt, masks, color=128):
    foreground = union_mask(masks.values()).astype(np.float32)
    alpha = cv2.GaussianBlur(foreground, (0, 0), 1.2)[..., None]
    return np.clip(gt.astype(np.float32) * alpha + color * (1 - alpha), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="camA")
    ap.add_argument("--pred", default="coarse", help="coarse | refined_wan22/<tag>")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--prefix", default="", help="只评该前缀的帧（refined 目录里混了多档强度）")
    ap.add_argument("--render-root", default=os.path.join(OUT, "coarse_renders"))
    ap.add_argument("--strict-background", action="store_true", help="Cam B uses neutral GT and FG-only metrics")
    ap.add_argument("--neutral-color", type=int, default=128, help="Cam B neutral background value (128=gray, 255=white)")
    ap.add_argument("--mask-source", choices=("auto", "sam2", "smplx"), default="auto")
    ap.add_argument("--output-dir", default=os.path.join(OUT, "eval"))
    ap.add_argument("--label", default=None, help="override method label in metrics and filenames")
    args = ap.parse_args()
    pred_label = args.label or args.pred

    def masks_for_frame(frame, fallback_path):
        if args.mask_source == "sam2" or (args.mask_source == "auto" and args.cam == "camB"):
            cached = load_sam2_rgb_masks(OUT, args.cam, frame, PERSONS,
                                         required=args.mask_source == "sam2")
            if cached is not None:
                return cached, "sam2_rgb"
        return load_instance_masks(fallback_path, PERSONS), "smplx_projection"

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pred_dir = os.path.join(args.render_root, args.cam, "coarse") if args.pred == "coarse" \
        else os.path.join(OUT, args.pred)
    preds = sorted(f for f in os.listdir(pred_dir)
                   if f.endswith(".png") and not f.startswith("alpha")
                   and (not args.prefix or f.startswith(args.prefix)))
    if args.frames:
        preds = preds[: args.frames]
    n = len(preds)
    print(f"{args.cam}: {n} frames from {pred_dir}")

    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    cm = CLIP(dev)

    psnrs, ssims, lpipss = [], [], []
    fg_psnrs, fg_ssims, fg_lpipss = [], [], []
    pred_brightness, gt_brightness = [], []
    seq_pred, seq_gt = [], []
    clip_pred = {person: [] for person in PERSONS}
    tem_l1, tem_clip = [], []

    gt0 = load_rgb(os.path.join(OUT, "gt", args.cam, "00000.png"))
    inst0_path = os.path.join(args.render_root, args.cam, "instance", "00000.png")
    inst0 = cv2.imread(inst0_path)
    masks0, mask_source = masks_for_frame(0, inst0_path)
    if args.strict_background and args.cam == "camB":
        gt0 = neutral_gt(gt0, masks0, args.neutral_color)
    ref0 = {person: crop_bbox(gt0, masks0[person]) for person in PERSONS}
    ref_emb = {person: cm.embed([crop])[0] for person, crop in ref0.items() if crop is not None}

    prev = None
    prev_fg = None
    for i, fn in enumerate(preds):
        gt = load_rgb(os.path.join(OUT, "gt", args.cam, f"{i:05d}.png"))
        pr = load_rgb(os.path.join(pred_dir, fn))
        inst_path = os.path.join(args.render_root, args.cam, "instance", f"{i:05d}.png")
        inst = cv2.imread(inst_path)
        if inst is None:
            continue
        masks, frame_mask_source = masks_for_frame(i, inst_path)
        if frame_mask_source != mask_source:
            raise ValueError(f"mask source changed at frame {i}: {mask_source} -> {frame_mask_source}")
        if args.strict_background and args.cam == "camB":
            gt = neutral_gt(gt, masks, args.neutral_color)
            pr = neutral_gt(pr, masks, args.neutral_color)
        fg = cv2.dilate(union_mask(masks.values()).astype(np.uint8) * 255,
                        np.ones((5, 5), np.uint8)) > 0

        if args.strict_background and args.cam == "camB":
            psnrs.append(float(cv2.PSNR(gt[fg], pr[fg])))
            _, smap = ssim_fn(gt, pr, channel_axis=2, data_range=255, full=True)
            ssims.append(float(smap[fg].mean()))
        else:
            psnrs.append(float(cv2.PSNR(gt, pr)))
            ssims.append(float(ssim_fn(gt, pr, channel_axis=2, data_range=255)))
        t_gt = torch.from_numpy(gt).permute(2, 0, 1)[None].float() / 127.5 - 1
        t_pr = torch.from_numpy(pr).permute(2, 0, 1)[None].float() / 127.5 - 1
        if args.strict_background and args.cam == "camB":
            m = torch.from_numpy(fg).to(dev)
            lpipss.append(float(lp(t_gt.to(dev) * m, t_pr.to(dev) * m).item()))
        else:
            lpipss.append(float(lp(t_gt.to(dev), t_pr.to(dev)).item()))

        if fg.sum() > 100:
            pred_brightness.append(float(pr[fg].mean()))
            gt_brightness.append(float(gt[fg].mean()))
            fg_psnrs.append(float(cv2.PSNR(gt[fg], pr[fg])))
            _, smap = ssim_fn(gt, pr, channel_axis=2, data_range=255, full=True)
            fg_ssims.append(float(smap[fg].mean()))
            m = torch.from_numpy(fg).to(dev)
            lpipss_fg = lp(t_gt.to(dev) * m, t_pr.to(dev) * m).item()
            fg_lpipss.append(float(lpipss_fg))

        seq_gt.append(gt); seq_pred.append(pr)
        valid_people = [person for person in PERSONS
                        if person in ref_emb and masks[person].any()]
        crops = [crop_bbox(pr, masks[person]) for person in valid_people]
        valid_pairs = [(person, crop) for person, crop in zip(valid_people, crops) if crop is not None]
        if valid_pairs:
            embeddings = cm.embed([crop for _, crop in valid_pairs])
            for (person, _), embedding in zip(valid_pairs, embeddings):
                clip_pred[person].append(float((embedding @ ref_emb[person]).item()))
        if prev is not None:
            if args.strict_background and args.cam == "camB":
                temporal_mask = fg | prev_fg
                tem_l1.append(float(np.abs(pr.astype(np.float32) - prev.astype(np.float32))[temporal_mask].mean()))
            else:
                tem_l1.append(float(np.abs(pr.astype(np.float32) - prev.astype(np.float32)).mean()))
            ea, eb = cm.embed([prev]), cm.embed([pr])
            tem_clip.append(float((ea[0] @ eb[0]).item()))
        prev = pr
        prev_fg = fg
        if i % 20 == 0:
            print(f"  frame {i}")

    res = dict(
        view=args.cam, pred=pred_label, n_frames=len(psnrs),
        render_root=args.render_root, strict_background=bool(args.strict_background),
        neutral_color=args.neutral_color if args.strict_background and args.cam == "camB" else None,
        mask_source=mask_source,
        full_metrics_scope="full_image" if not (args.strict_background and args.cam == "camB") else "foreground_only",
        psnr=float(np.mean(psnrs)), ssim=float(np.mean(ssims)), lpips=float(np.mean(lpipss)),
        fg_psnr=float(np.mean(fg_psnrs) if fg_psnrs else float("nan")),
        fg_ssim=float(np.mean(fg_ssims) if fg_ssims else float("nan")),
        fg_lpips=float(np.mean(fg_lpipss) if fg_lpipss else float("nan")),
        fg_brightness_pred=float(np.mean(pred_brightness) if pred_brightness else float("nan")),
        fg_brightness_gt=float(np.mean(gt_brightness) if gt_brightness else float("nan")),
        fg_brightness_delta=float(np.mean(np.asarray(pred_brightness) - np.asarray(gt_brightness)) if pred_brightness else float("nan")),
        clip_i={person: float(np.mean(values)) if values else float("nan")
                for person, values in clip_pred.items()},
        clip_i_last10={person: float(np.mean(values[-10:])) if values else float("nan")
                       for person, values in clip_pred.items()},
        clip_i_macro=float(np.mean([np.mean(values) for values in clip_pred.values() if values]))
        if any(clip_pred.values()) else float("nan"),
        clip_i_p0=float(np.mean(clip_pred.get("person_0", []))) if clip_pred.get("person_0") else float("nan"),
        clip_i_p1=float(np.mean(clip_pred.get("person_1", []))) if clip_pred.get("person_1") else float("nan"),
        clip_i_last10_p0=float(np.mean(clip_pred.get("person_0", [])[-10:])) if clip_pred.get("person_0") else float("nan"),
        clip_i_last10_p1=float(np.mean(clip_pred.get("person_1", [])[-10:])) if clip_pred.get("person_1") else float("nan"),
        fg_psnr_last10=float(np.mean(fg_psnrs[-10:]) if fg_psnrs else float("nan")),
        end_frame_psnr=float(psnrs[-1] if psnrs else float("nan")),
        temporal_l1=float(np.mean(tem_l1) if tem_l1 else float("nan")),
        temporal_clip=float(np.mean(tem_clip) if tem_clip else float("nan")),
    )
    print(json.dumps(res, indent=1))

    os.makedirs(args.output_dir, exist_ok=True)
    tag = f"{args.cam}_{pred_label.replace('/', '_')}_{os.path.basename(args.render_root)}"
    json.dump(res, open(os.path.join(args.output_dir, f"metrics_{tag}.json"), "w"), indent=1)

    # 汇总表（追加）
    rep = os.path.join(args.output_dir, "report.md")
    hdr = "| view | pred | n | PSNR | SSIM | LPIPS | FG-PSNR | FG-SSIM | FG-LPIPS | CLIP-I macro | tem-L1 | tem-CLIP |\n"
    hdr += "|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    row = (f"| {res['view']} | {res['pred']} | {res['n_frames']} | {res['psnr']:.2f} | {res['ssim']:.3f} | "
           f"{res['lpips']:.3f} | {res['fg_psnr']:.2f} | {res['fg_ssim']:.3f} | {res['fg_lpips']:.3f} | "
           f"{res['clip_i_macro']:.3f} | {res['temporal_l1']:.2f} | {res['temporal_clip']:.4f} |\n")
    if not os.path.exists(rep):
        open(rep, "w").write("# Step5 评测汇总\n\n" + hdr + row)
    else:
        open(rep, "a").write(row)
    print("wrote", rep)


if __name__ == "__main__":
    main()
