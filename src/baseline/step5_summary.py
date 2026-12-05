#!/usr/bin/env python3
"""Step5 交付物：4 联画 QC 视频（Gate3）+ 2×3 汇总视频（手册 Step5 要求）。

  qc_step3_grid_cam{A,B}.mp4 : [GT | Coarse 3DGS | SMPL normal | instance mask] × 81 帧
  demo_summary_cam{A,B}.mp4  : 2×3
      row1 = GT | Coarse 3DGS | SMPL normal
      row2 = Wan ROI s=0.30 | s=0.45 | s=0.60（缺的档留灰底）

  python src/step5_summary.py
"""
import os
import subprocess

import cv2
import numpy as np

WORK = "/mnt/d/yunfei/LiveCrowd"
OUT = os.path.join(WORK, "outputs/01_hugging_clip0")
FFMPEG = "/root/miniconda3/envs/lhmpp/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
R = "refined_wan22"


def lab(img, text, h=26):
    bar = np.zeros((h, img.shape[1], 3), np.uint8)
    cv2.putText(bar, text, (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def grid(rows, pad=4, bg=(25, 25, 25)):
    """rows: list of list of tiles（每个内层 list 是一行）。"""
    widths = [sum(t.shape[1] for t in r) + pad * (len(r) + 1) for r in rows]
    heights = [max(t.shape[0] for t in r) + pad * 2 for r in rows]
    W, H = max(widths), sum(heights)
    canvas = np.full((H, W, 3), bg, np.uint8)
    y = 0
    for r, rh in zip(rows, heights):
        x = pad
        for t in r:
            canvas[y + pad:y + pad + t.shape[0], x:x + t.shape[1]] = t
            x += t.shape[1] + pad
        y += rh
    return canvas


def read(p):
    im = cv2.imread(p)
    return im


def build_frames(cam, frames):
    import tempfile
    tmp = tempfile.mkdtemp(prefix=f"sum_{cam}_")
    made_grid, made_sum = 0, 0
    for i in frames:
        gt = read(os.path.join(OUT, "gt", cam, f"{i:05d}.png"))
        co = read(os.path.join(OUT, "coarse_renders", cam, "coarse", f"{i:05d}.png"))
        nm = read(os.path.join(OUT, "coarse_renders", cam, "normal", f"{i:05d}.png"))
        ins = read(os.path.join(OUT, "coarse_renders", cam, "instance", f"{i:05d}.png"))
        g = grid([[lab(gt, f"{cam} GT"), lab(co, "coarse 3DGS"),
                   lab(nm, "SMPL normal"), lab(ins, "instance mask")]])
        cv2.imwrite(os.path.join(tmp, f"grid_{i:05d}.png"), g)
        made_grid += 1

        wan = {}
        for s in (30, 45, 60):
            p = os.path.join(OUT, R, f"{cam}_roi_s{s}_sn_n21_{i:05d}.png")
            wan[s] = read(p) if os.path.exists(p) else None
        row1 = [lab(gt, "GT"), lab(co, "coarse 3DGS"), lab(nm, "SMPL normal")]
        row2 = []
        for s in (30, 45, 60):
            if wan[s] is not None:
                row2.append(lab(wan[s], f"Wan ROI s={s/100:.2f} + share-noise"))
            else:
                row2.append(lab(np.full((480, 832, 3), 50, np.uint8), f"Wan ROI s={s/100:.2f} (n/a)"))
        cv2.imwrite(os.path.join(tmp, f"sum_{i:05d}.png"), grid([row1, row2]))
        made_sum += 1
    return tmp, made_grid, made_sum


def encode(prefix, n, out_mp4):
    if os.path.exists(out_mp4):
        os.remove(out_mp4)
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", "16", "-i",
                    os.path.join(prefix, "%05d.png"), "-c:v", "libx264", "-crf", "18",
                    "-pix_fmt", "yuv420p", out_mp4], check=False)
    print("wrote", out_mp4, os.path.getsize(out_mp4) // 1024, "KB")


def main():
    for cam in ["camA", "camB"]:
        n = 81 if cam == "camA" else 21
        tmp, _, _ = build_frames(cam, list(range(n)))
        # 4 联画（Gate3）：把 grid_*.png 改名成连续序列再编码
        d1 = os.path.join(tmp, "g")
        os.makedirs(d1, exist_ok=True)
        for i in range(n):
            os.rename(os.path.join(tmp, f"grid_{i:05d}.png"), os.path.join(d1, f"{i:05d}.png"))
        encode(d1, n, os.path.join(OUT, "qc", f"qc_step3_grid_{cam}.mp4"))
        d2 = os.path.join(tmp, "s")
        os.makedirs(d2, exist_ok=True)
        for i in range(n):
            os.rename(os.path.join(tmp, f"sum_{i:05d}.png"), os.path.join(d2, f"{i:05d}.png"))
        encode(d2, n, os.path.join(OUT, "eval", f"demo_summary_{cam}.mp4"))


if __name__ == "__main__":
    main()
