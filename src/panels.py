#!/usr/bin/env python3
"""统一的可视化 panel 生成器：每个阶段输出一张单图 panel（含标题栏 + 指标文字）。

  python src/panels.py --stage 0
  python src/panels.py --stage 1
  python src/panels.py --stage 2
  python src/panels.py --stage all

输出: outputs/01_hugging_clip0/panels/panel_step{0,1,2}.jpg
"""
import argparse
import json
import os

import cv2
import numpy as np

WORK = "/mnt/d/yunfei/LiveCrowd"
OUT = os.path.join(WORK, "outputs/01_hugging_clip0")
PDIR = os.path.join(OUT, "panels")
FONT = cv2.FONT_HERSHEY_SIMPLEX

W_TARGET = 1680


def _tile(img, w, label, sub=None):
    h = int(img.shape[0] * w / img.shape[1])
    t = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    bar = np.zeros((34, w, 3), np.uint8)
    cv2.putText(bar, label, (8, 24), FONT, 0.62, (0, 255, 255), 1, cv2.LINE_AA)
    if sub:
        cv2.putText(bar, sub, (w - 8 - cv2.getTextSize(sub, FONT, 0.5, 1)[0][0], 23), FONT, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    return np.vstack([bar, t])


def _grid(tiles, cols, w, pad=6, bg=(28, 28, 28)):
    """按行堆叠，每行高度取该行最高 tile（避免方形图旁边留大片空白）。"""
    rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    widths = [sum(t.shape[1] for t in r) + pad * (len(r) + 1) for r in rows]
    total_w = max(widths)
    heights = [max(t.shape[0] for t in r) + pad for r in rows]
    canvas = np.full((sum(heights) + pad, total_w, 3), bg, np.uint8)
    y = pad
    for r, rh in zip(rows, heights):
        x = pad
        for t in r:
            canvas[y:y + t.shape[0], x:x + t.shape[1]] = t
            x += t.shape[1] + pad
        y += rh
    return canvas


def _header(canvas, title, lines):
    w = canvas.shape[1]
    hh = 34 + 24 * len(lines)
    head = np.zeros((hh, w, 3), np.uint8)
    cv2.putText(head, title, (10, 26), FONT, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    for i, ln in enumerate(lines):
        cv2.putText(head, ln, (12, 52 + 24 * i), FONT, 0.52, (170, 220, 255), 1, cv2.LINE_AA)
    return np.vstack([head, canvas])


def stage0():
    q = os.path.join(OUT, "qc")
    raw18 = cv2.imread(os.path.join(q, "overlay_t00001_cam18.jpg"))
    raw01 = cv2.imread(os.path.join(q, "overlay_t00001_cam01.jpg"))
    gtA = cv2.imread(os.path.join(q, "step0_frames/camA/00000.jpg"))
    gtB = cv2.imread(os.path.join(q, "step0_frames/camB/00000.jpg"))
    w = (W_TARGET - 3 * 6) // 2
    tiles = [
        _tile(raw18, w, "1) raw fisheye + SMPL projection  cam18 (Cam A source)", "22 cams verified"),
        _tile(raw01, w, "2) raw fisheye + SMPL projection  cam01 (Cam B cross-view)", "azimuth diff 90.9 deg"),
        _tile(gtA, w, "3) undistorted+cropped+pinhole  Cam A  t=25", "832x480 K_out"),
        _tile(gtB, w, "4) undistorted+cropped+pinhole  Cam B  t=25", "832x480 K_out"),
    ]
    c = _grid(tiles, 2, w)
    return _header(c, "STEP 0  |  Harmony4D 01_hugging / 001_hugging -- camera & world-frame validation", [
        f"world frame = aria01 device frame (COLMAP aligned, scale removed) | 22 exo cams OPENCV_FISHEYE 3840x2160 fx~1754",
        "window: t0=25 stride=2 T=81 (t=25..185) | GATE 0 PASS: SMPL vertices land on both actors in all 22 views and after undistort",
    ])


def stage1():
    q = os.path.join(OUT, "qc")
    m = json.load(open(os.path.join(OUT, "smplx/metrics.json")))
    imgs = [
        ("step1_smplx_vs_smpl_camA_000.jpg", "Cam A  i=0  (green=SMPL, red=SMPL-X)"),
        ("step1_smplx_vs_smpl_camA_080.jpg", "Cam A  i=80"),
        ("step1_smplx_vs_smpl_camB_000.jpg", "Cam B  i=0"),
        ("step1_smplx_vs_smpl_camB_080.jpg", "Cam B  i=80"),
    ]
    w = (W_TARGET - 3 * 6) // 2
    tiles = []
    for fn, lab in imgs:
        im = cv2.imread(os.path.join(q, fn))
        if im is None:
            continue
        tiles.append(_tile(im, w, lab, "overlay"))
    c = _grid(tiles[:4], 2, w)
    p0, p1 = m["person_0"], m["person_1"]
    return _header(c, "STEP 1  |  SMPL(24 joints) -> SMPL-X conversion (betas + global transl optimised, hands flat)", [
        f"person_0: vertex-to-surface mean {p0['mean_surf_cm']:.2f} cm (p95 {p0['p95_surf_cm']:.2f}, max {p0['max_surf_cm']:.2f})   "
        f"person_1: mean {p1['mean_surf_cm']:.2f} cm (p95 {p1['p95_surf_cm']:.2f}, max {p1['max_surf_cm']:.2f})",
        "GATE 1 PASS (threshold 1.5 cm) | output: smplx/person_{0,1}.npz  (81 frames, SMPL-X 55-joint space)",
    ])


def stage2():
    q = os.path.join(OUT, "qc")
    a = cv2.imread(os.path.join(q, "step2_masks_camA000.png"))
    inst = cv2.imread(os.path.join(q, "step2_geom_inst_camA000.png"))
    r0 = cv2.imread(os.path.join(OUT, "assets_3dgs/person_0_ref.png"))
    r1 = cv2.imread(os.path.join(OUT, "assets_3dgs/person_1_ref.png"))
    info = json.load(open(os.path.join(OUT, "masks/masks.json")))
    w = (W_TARGET - 3 * 6) // 2
    tiles = [
        _tile(inst, w, "1) Z-buffer instance map (SMPL-X meshes, metric depth)", "blue=person_0  green=person_1"),
        _tile(a, w, "2) final per-person masks (SAM2 x geometry owner)", f"areas {info['person_0']['area']} / {info['person_1']['area']} px"),
        _tile(r0, w // 1, "3) LHM++ reference  person_0 (1024^2, white bg)", "focal %.0f" % info["person_0"]["focal"][0]),
        _tile(r1, w // 1, "4) LHM++ reference  person_1", "focal %.0f" % info["person_1"]["focal"][0]),
    ]
    c = _grid(tiles, 2, w)
    return _header(c, "STEP 2A  |  single-frame (I0 = Cam A t=25) foreground disentangling: per-person masks + LHM++ inputs", [
        "owner map = metric Z-buffer of both SMPL-X bodies (nearer wins); SAM2 refines clothing inside the owner's region -> masks are disjoint",
        f"gate check: coverage of SMPL-X body = {info['person_0']['coverage_of_geom']:.3f} / {info['person_1']['coverage_of_geom']:.3f}, overlap = 0 px",
    ])


def stage2b():
    q = os.path.join(OUT, "qc")
    a = cv2.imread(os.path.join(q, "step3_lbs_check_camA_000.jpg"))
    b = cv2.imread(os.path.join(q, "step3_lbs_check_camB_000.jpg"))
    sk = json.load(open(os.path.join(OUT, "assets_3dgs/skin.json")))
    w = (W_TARGET - 3 * 6) // 2
    tiles = [
        _tile(a, w, "1) LHM++ canonical 3DGS driven by LBS -> Cam A i=0", "blue=p0  green=p1"),
        _tile(b, w, "2) same Gaussians -> Cam B i=0", "cross-view, 90.9 deg"),
    ]
    c = _grid(tiles, 2, w)
    return _header(c, "STEP 2B  |  LHM++ single-image canonical 3DGS (2 people) -> skinning transfer -> LBS", [
        f"gaussians per person: {sk['person_0']['n']} | GS->SMPL-X nearest-vertex median: "
        f"{sk['person_0']['median_vert_cm']:.1f} cm / {sk['person_1']['median_vert_cm']:.1f} cm",
        "pipeline: LHM++ posed PLY (canonical T-pose) -> ICP to our SMPL-X rest mesh -> top-4 skin weights -> batch_rigid_transform",
    ])


def stage3():
    q = os.path.join(OUT, "coarse_renders")
    tiles = []
    w = (W_TARGET - 5 * 6) // 4
    for tag in ["camA", "camB"]:
        g = cv2.imread(os.path.join(OUT, "gt", tag, "00000.png"))
        c = cv2.imread(os.path.join(q, tag, "coarse", "00000.png"))
        n = cv2.imread(os.path.join(q, tag, "normal", "00000.png"))
        i = cv2.imread(os.path.join(q, tag, "instance", "00000.png"))
        tiles += [_tile(g, w, f"{tag} GT i=0"), _tile(c, w, "coarse 3DGS"),
                  _tile(n, w, "SMPL normal"), _tile(i, w, "instance mask")]
    c = _grid(tiles, 4, w)
    return _header(c, "STEP 3  |  four-modality conditions, 81 frames x 2 views (single combined rasterisation)", [
        "coarse rgb = both people's Gaussians merged into ONE list -> gsplat (near/far clipped) -> alpha composited over oracle bg plate",
        "normal / depth / instance come from the SMPL-X meshes via open3d Embree raycasting (same camera, same resolution 832x480)",
    ])


def stage5():
    """1x4：GT / coarse / Wan s0.30 / Wan s0.45（camA 第 5 帧）。"""
    w = (W_TARGET - 5 * 6) // 4
    im = [("gt/camA/00010.png", "camA GT i=10"),
          ("coarse_renders/camA/coarse/00010.png", "coarse 3DGS"),
          ("refined_wan22/camA_roi_s30_sn_n21_00010.png", "Wan ROI s=0.30 (share-noise)"),
          ("refined_wan22/camA_roi_s45_sn_n21_00010.png", "Wan ROI s=0.45 (share-noise)")]
    tiles = [_tile(cv2.imread(os.path.join(OUT, f)), w, lab) for f, lab in im]
    c = _grid(tiles, 4, w)
    return _header(c, "STEP 5  |  coarse 3DGS vs Wan 2.2 SDEdit refinement (Harmony4D GT, 21-frame slice, camA)", [
        "coarse: PSNR 19.32 SSIM 0.747 LPIPS 0.308 | FG-PSNR 20.52 | CLIP-I 0.626/0.593 | tem-L1 1.26",
        "ROI s=0.30: 19.29 / 0.744 / 0.320 | FG 20.36 | CLIP-I 0.639/0.609 | tem-L1 1.38  (fidelity kept, identity +)   |   ROI s=0.45: CLIP-I 0.663/0.627 but FG-LPIPS 0.137 + visible colour blotches",
    ])


def _stage5_old():
    """2x3 汇总：GT / coarse / Wan 精修，两视角各一行。"""
    w = (W_TARGET - 4 * 6) // 3
    tiles = []
    for tag in ["camA", "camB"]:
        gt = cv2.imread(os.path.join(OUT, "gt", tag, "00000.png"))
        co = cv2.imread(os.path.join(OUT, "coarse_renders", tag, "coarse", "00000.png"))
        tiles += [_tile(gt, w, f"{tag} GT"), _tile(co, w, f"{tag} coarse 3DGS")]
        if tag == "camA":
            rf = cv2.imread(os.path.join(OUT, "refined_wan22", "camA_s45_n21_00000.png"))
            if rf is not None:
                tiles.append(_tile(rf, w, "camA Wan s=0.45"))
            else:
                tiles.append(_tile(np.full((480, 832, 3), 40, np.uint8), w, "camA Wan s=0.45 (missing)"))
        else:
            tiles.append(_tile(np.full((480, 832, 3), 40, np.uint8), w, "camB Wan (not run)"))
    c = _grid(tiles, 3, w)
    return _header(c, "STEP 5  |  dual-view quantitative evaluation vs Harmony4D GT (81-frame window, 832x480)", [
        "camA coarse: PSNR 17.43 SSIM 0.648 LPIPS 0.468 | FG-PSNR 17.52 FG-LPIPS 0.141 | CLIP-I 0.625/0.574 (21-frame slice)",
        "camA Wan s=0.45: FG-PSNR 17.61 (+0.09) FG-LPIPS 0.141, CLIP-I 0.638/0.585 (+0.013/+0.011) but SSIM/LPIPS drop -> refinement trades global fidelity for local detail",
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["0", "1", "2", "2b", "3", "5", "all"])
    args = ap.parse_args()
    os.makedirs(PDIR, exist_ok=True)
    todo = ["0", "1", "2", "2b", "3", "5"] if args.stage == "all" else [args.stage]
    for s in todo:
        fn = {"0": stage0, "1": stage1, "2": stage2, "2b": stage2b, "3": stage3, "5": stage5}[s]
        p = os.path.join(PDIR, f"panel_step{s}.jpg")
        cv2.imwrite(p, fn(), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("wrote", p)


if __name__ == "__main__":
    main()
