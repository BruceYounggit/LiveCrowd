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
OUT = os.path.join(WORK, "outputs/01_hugging_clip0")
CLIP_DIR = glob.glob("/root/.cache/huggingface/hub/models--openai--clip-vit-large-patch14/snapshots/*")[0]
PERSONS = ["person_0", "person_1"]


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


def person_masks(inst_bgr):
    """instance 图: (0,0,255)=person_0 红, (0,255,0)=person_1 绿（BGR）"""
    b, g, r = inst_bgr[..., 0].astype(int), inst_bgr[..., 1].astype(int), inst_bgr[..., 2].astype(int)
    m0 = (r > 128) & (g < 128)
    m1 = (g > 128) & (r < 128)
    return m0, m1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="camA")
    ap.add_argument("--pred", default="coarse", help="coarse | refined_wan22/<tag>")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--prefix", default="", help="只评该前缀的帧（refined 目录里混了多档强度）")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pred_dir = os.path.join(OUT, "coarse_renders", args.cam, "coarse") if args.pred == "coarse" \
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
    seq_pred, seq_gt = [], []
    clip_pred, clip_gt = [], []
    tem_l1, tem_clip = [], []

    gt0 = load_rgb(os.path.join(OUT, "gt", args.cam, "00000.png"))
    inst0 = cv2.imread(os.path.join(OUT, "coarse_renders", args.cam, "instance", "00000.png"))
    m0_ref, m1_ref = person_masks(inst0)
    ref0 = {PERSONS[0]: crop_bbox(gt0, m0_ref), PERSONS[1]: crop_bbox(gt0, m1_ref)}
    ref_emb = {k: cm.embed([v])[0] for k, v in ref0.items() if v is not None}

    prev = None
    for i, fn in enumerate(preds):
        gt = load_rgb(os.path.join(OUT, "gt", args.cam, f"{i:05d}.png"))
        pr = load_rgb(os.path.join(pred_dir, fn))
        inst = cv2.imread(os.path.join(OUT, "coarse_renders", args.cam, "instance", f"{i:05d}.png"))
        if inst is None:
            continue
        fg = ((inst.sum(2) > 0).astype(np.uint8)) * 255
        fg = cv2.dilate(fg, np.ones((5, 5), np.uint8)) > 0

        psnrs.append(float(cv2.PSNR(gt, pr)))
        ssims.append(float(ssim_fn(gt, pr, channel_axis=2, data_range=255)))
        t_gt = torch.from_numpy(gt).permute(2, 0, 1)[None].float() / 127.5 - 1
        t_pr = torch.from_numpy(pr).permute(2, 0, 1)[None].float() / 127.5 - 1
        lpipss.append(float(lp(t_gt.to(dev), t_pr.to(dev)).item()))

        if fg.sum() > 100:
            fg_psnrs.append(float(cv2.PSNR(gt[fg], pr[fg])))
            _, smap = ssim_fn(gt, pr, channel_axis=2, data_range=255, full=True)
            fg_ssims.append(float(smap[fg].mean()))
            m = torch.from_numpy(fg).to(dev)
            lpipss_fg = lp(t_gt.to(dev) * m, t_pr.to(dev) * m).item()
            fg_lpipss.append(float(lpipss_fg))

        seq_gt.append(gt); seq_pred.append(pr)
        mm0, mm1 = person_masks(inst)
        c0, c1 = crop_bbox(pr, mm0), crop_bbox(pr, mm1)
        if c0 is not None and c1 is not None and PERSONS[0] in ref_emb and PERSONS[1] in ref_emb:
            e0, e1 = cm.embed([c0]), cm.embed([c1])
            clip_pred.append([float((e0[0] @ ref_emb[PERSONS[0]]).item()),
                              float((e1[0] @ ref_emb[PERSONS[1]]).item())])
        if prev is not None:
            tem_l1.append(float(np.abs(pr.astype(np.float32) - prev.astype(np.float32)).mean()))
            ea, eb = cm.embed([prev]), cm.embed([pr])
            tem_clip.append(float((ea[0] @ eb[0]).item()))
        prev = pr
        if i % 20 == 0:
            print(f"  frame {i}")

    res = dict(
        view=args.cam, pred=args.pred, n_frames=len(psnrs),
        psnr=float(np.mean(psnrs)), ssim=float(np.mean(ssims)), lpips=float(np.mean(lpipss)),
        fg_psnr=float(np.mean(fg_psnrs) if fg_psnrs else float("nan")),
        fg_ssim=float(np.mean(fg_ssims) if fg_ssims else float("nan")),
        fg_lpips=float(np.mean(fg_lpipss) if fg_lpipss else float("nan")),
        clip_i_p0=float(np.mean([c[0] for c in clip_pred]) if clip_pred else float("nan")),
        clip_i_p1=float(np.mean([c[1] for c in clip_pred]) if clip_pred else float("nan")),
        temporal_l1=float(np.mean(tem_l1) if tem_l1 else float("nan")),
        temporal_clip=float(np.mean(tem_clip) if tem_clip else float("nan")),
    )
    print(json.dumps(res, indent=1))

    os.makedirs(os.path.join(OUT, "eval"), exist_ok=True)
    tag = f"{args.cam}_{args.pred.replace('/', '_')}"
    json.dump(res, open(os.path.join(OUT, "eval", f"metrics_{tag}.json"), "w"), indent=1)

    # 汇总表（追加）
    rep = os.path.join(OUT, "eval/report.md")
    hdr = "| view | pred | n | PSNR | SSIM | LPIPS | FG-PSNR | FG-SSIM | FG-LPIPS | CLIP-I p0 | CLIP-I p1 | tem-L1 | tem-CLIP |\n"
    hdr += "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    row = (f"| {res['view']} | {res['pred']} | {res['n_frames']} | {res['psnr']:.2f} | {res['ssim']:.3f} | "
           f"{res['lpips']:.3f} | {res['fg_psnr']:.2f} | {res['fg_ssim']:.3f} | {res['fg_lpips']:.3f} | "
           f"{res['clip_i_p0']:.3f} | {res['clip_i_p1']:.3f} | {res['temporal_l1']:.2f} | {res['temporal_clip']:.4f} |\n")
    if not os.path.exists(rep):
        open(rep, "w").write("# Step5 评测汇总\n\n" + hdr + row)
    else:
        open(rep, "a").write(row)
    print("wrote", rep)


if __name__ == "__main__":
    main()
