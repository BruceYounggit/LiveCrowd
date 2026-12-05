#!/usr/bin/env python3
"""Standard 3x9 Multi-Modal Diagnostic Panel Generator (AGENTS.md Section 1.4).

Generates three diagnostic panels per scene/experiment at:
  - Initial frame: panel_t000_init.jpg  (t = 0)
  - Middle frame:  panel_t040_mid.jpg   (t = T // 2)
  - End frame:     panel_t080_end.jpg   (t = T - 1)

Fixed grid layout per panel (3 Rows x 9 Columns):
  Rows:
    1. Same-View (Cam A)
    2. Eval Cross-View (Cam B or specified target view)
    3. Free-View / Orbit (Cam C / virtual 360 orbit)
  Columns:
    1. Input I0       (Cam A frame 0 reference + view angle badge)
    2. Coarse RGB     (4DGS coarse RGB render)
    3. FG Mask        (foreground mask / alpha)
    4. Instance Map   (per-person colorized instance ID map)
    5. Depth          (metric/normalized depth colormap on foreground)
    6. Normal         (surface normal RGB map)
    7. Refined RGB    (diffusion-refined RGB, or N/A if coarse-only)
    8. GT RGB         (target ground truth RGB; No GT on Free-View)
    9. Error / Diff   (|Pred - GT| heatmap + FG-PSNR on Rows 1-2;
                       |Refined - Coarse| residual heatmap on Row 3)
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

WORK = Path("/mnt/d/yunfei/LiveCrowd")
if str(WORK / "src") not in sys.path:
    sys.path.insert(0, str(WORK / "src"))
from pipeline_utils import palette_bgr

TILE_W = 320
TILE_H = 184
LABEL_W = 190
HEADER_H = 44
TITLE_H = 46

COLUMN_HEADERS = [
    "1. Input I0",
    "2. Coarse RGB",
    "3. FG Mask",
    "4. Instance Map",
    "5. Depth",
    "6. Normal",
    "7. Refined RGB",
    "8. GT RGB",
    "9. Error / Diff",
]


def _blank_tile(label: str, sublabel: str = "", bg_bgr: Tuple[int, int, int] = (28, 30, 36)) -> np.ndarray:
    tile = np.full((TILE_H, TILE_W, 3), bg_bgr, dtype=np.uint8)
    cv2.rectangle(tile, (0, 0), (TILE_W - 1, TILE_H - 1), (58, 62, 72), 1)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 1)
    x = max((TILE_W - tw) // 2, 8)
    y = TILE_H // 2 - (8 if sublabel else 0)
    cv2.putText(tile, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (185, 190, 205), 1, cv2.LINE_AA)
    if sublabel:
        (sw, _), _ = cv2.getTextSize(sublabel, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        sx = max((TILE_W - sw) // 2, 8)
        cv2.putText(tile, sublabel, (sx, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (135, 142, 158), 1, cv2.LINE_AA)
    return tile


def _fit_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.shape[:2] != (TILE_H, TILE_W):
        interp = cv2.INTER_AREA if img.shape[1] >= TILE_W else cv2.INTER_LINEAR
        img = cv2.resize(img, (TILE_W, TILE_H), interpolation=interp)
    out = img.copy()
    cv2.rectangle(out, (0, 0), (TILE_W - 1, TILE_H - 1), (52, 56, 66), 1)
    return out


def _stamp_badge(tile: np.ndarray, text: str, color: Tuple[int, int, int] = (255, 255, 255), pos: str = "top") -> np.ndarray:
    out = tile.copy()
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
    y0 = 4 if pos == "top" else TILE_H - th - 12
    cv2.rectangle(out, (4, y0), (min(tw + 14, TILE_W - 4), y0 + th + 8), (16, 18, 24), -1)
    cv2.putText(out, text, (9, y0 + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1, cv2.LINE_AA)
    return out


def _find_frame(directory: Optional[Path], frame_idx: int, prefixes: Tuple[str, ...] = ("",)) -> Optional[Path]:
    if directory is None or not Path(directory).exists():
        return None
    directory = Path(directory)
    for prefix in prefixes:
        for ext in (".png", ".jpg", ".jpeg"):
            cand = directory / f"{prefix}{frame_idx:05d}{ext}"
            if cand.exists():
                return cand
            cand4 = directory / f"{prefix}{frame_idx:04d}{ext}"
            if cand4.exists():
                return cand4
    return None


def _read_bgr(path: Optional[Path]) -> Optional[np.ndarray]:
    if path is None or not path.exists():
        return None
    return cv2.imread(str(path), cv2.IMREAD_COLOR)


def _read_gray(path: Optional[Path]) -> Optional[np.ndarray]:
    if path is None or not path.exists():
        return None
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def _render_mask_tile(mask_gray: Optional[np.ndarray]) -> np.ndarray:
    if mask_gray is None:
        return _blank_tile("N/A", "No FG Mask")
    fg_ratio = 100.0 * float((mask_gray > 127).mean())
    vis = cv2.cvtColor(mask_gray, cv2.COLOR_GRAY2BGR)
    return _stamp_badge(_fit_bgr(vis), f"FG: {fg_ratio:.1f}%", (140, 255, 160))


def _render_instance_tile(inst_path: Optional[Path], id_path: Optional[Path], num_persons: int = 4) -> np.ndarray:
    if id_path is not None and id_path.exists():
        ids = cv2.imread(str(id_path), cv2.IMREAD_UNCHANGED)
        if ids is not None and ids.ndim == 2:
            valid_ids = [int(v) for v in np.unique(ids) if int(v) < 250]
            n_col = max(num_persons, (max(valid_ids) + 1) if valid_ids else 1)
            cols = palette_bgr(n_col)
            canvas = np.full((*ids.shape, 3), 18, dtype=np.uint8)
            for idx in valid_ids:
                canvas[ids == idx] = cols[idx % len(cols)]
            return _stamp_badge(_fit_bgr(canvas), f"IDs: {len(valid_ids)} visible", (180, 225, 255))
    bgr = _read_bgr(inst_path)
    if bgr is None:
        return _blank_tile("N/A", "No Instance Map")
    return _fit_bgr(bgr)


def _render_depth_tile(depth_gray: Optional[np.ndarray], fg_mask: Optional[np.ndarray]) -> np.ndarray:
    if depth_gray is None:
        return _blank_tile("N/A", "No Depth")
    valid_depth = (depth_gray > 0) & (depth_gray < 255)
    fg = valid_depth & (fg_mask > 16) if fg_mask is not None else valid_depth
    if not np.any(fg):
        fg = valid_depth if np.any(valid_depth) else (depth_gray > 0)
    vals = depth_gray.astype(np.float32)
    if np.any(fg):
        lo, hi = np.percentile(vals[fg], [2, 98])
        if hi - lo < 1e-3:
            lo, hi = float(vals[fg].min()), float(vals[fg].max()) + 1.0
        norm = np.clip((vals - lo) / max(hi - lo, 1.0), 0.0, 1.0)
        colored = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        bg = np.full_like(colored, (20, 22, 28))
        vis = np.where(fg[..., None], colored, bg)
    else:
        vis = cv2.applyColorMap(depth_gray, cv2.COLORMAP_TURBO)
    return _stamp_badge(_fit_bgr(vis), "Depth (Turbo)", (255, 230, 140))


def _masked_psnr(pred_bgr: np.ndarray, gt_bgr: np.ndarray, mask: Optional[np.ndarray]) -> Optional[float]:
    if pred_bgr.shape != gt_bgr.shape:
        pred_bgr = cv2.resize(pred_bgr, (gt_bgr.shape[1], gt_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    diff2 = (pred_bgr.astype(np.float32) - gt_bgr.astype(np.float32)) ** 2
    if mask is not None:
        if mask.shape != gt_bgr.shape[:2]:
            mask = cv2.resize(mask, (gt_bgr.shape[1], gt_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        sel = mask > 127
        if not np.any(sel):
            return None
        mse = float(diff2[sel].mean())
    else:
        mse = float(diff2.mean())
    if mse < 1e-10:
        return 99.0
    return float(10.0 * np.log10(255.0 * 255.0 / mse))


def _render_error_or_diff_tile(
    is_free_view: bool,
    coarse_bgr: Optional[np.ndarray],
    refined_bgr: Optional[np.ndarray],
    gt_bgr: Optional[np.ndarray],
    eval_mask: Optional[np.ndarray],
    fg_mask: Optional[np.ndarray],
) -> np.ndarray:
    if is_free_view:
        if refined_bgr is None or coarse_bgr is None:
            return _blank_tile("N/A", "Coarse-Only Free-View")
        c = coarse_bgr
        if c.shape != refined_bgr.shape:
            c = cv2.resize(c, (refined_bgr.shape[1], refined_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
        diff = np.abs(refined_bgr.astype(np.float32) - c.astype(np.float32)).mean(axis=2)
        mae = float(diff[fg_mask > 32].mean()) if (fg_mask is not None and np.any(fg_mask > 32)) else float(diff.mean())
        heat = cv2.applyColorMap(np.clip(diff * 3.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        return _stamp_badge(_fit_bgr(heat), f"|Ref-Crs| MAE:{mae:.1f}", (255, 200, 130))

    pred = refined_bgr if refined_bgr is not None else coarse_bgr
    pred_tag = "Ref" if refined_bgr is not None else "Crs"
    if pred is None or gt_bgr is None:
        return _blank_tile("N/A", "Missing Pred/GT")
    if pred.shape != gt_bgr.shape:
        pred = cv2.resize(pred, (gt_bgr.shape[1], gt_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    mask_use = eval_mask if eval_mask is not None else fg_mask
    err = np.abs(pred.astype(np.float32) - gt_bgr.astype(np.float32)).mean(axis=2)
    heat = cv2.applyColorMap(np.clip(err * 3.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    if mask_use is not None:
        m = mask_use if mask_use.shape == gt_bgr.shape[:2] else cv2.resize(
            mask_use, (gt_bgr.shape[1], gt_bgr.shape[0]), interpolation=cv2.INTER_NEAREST
        )
        sel = m > 127
        heat = np.where(sel[..., None], heat, (heat.astype(np.float32) * 0.25).astype(np.uint8))
    score = _masked_psnr(pred, gt_bgr, mask_use)
    badge = f"{pred_tag} FG-PSNR: {score:.2f}dB" if score is not None else f"{pred_tag} |Pred-GT| x3"
    return _stamp_badge(_fit_bgr(heat), badge, (130, 255, 220))


def _build_view_row(
    row_title: str,
    row_subtitle: str,
    ref_i0_bgr: Optional[np.ndarray],
    angle_badge: str,
    view_dirs: Dict[str, Optional[Path]],
    frame_idx: int,
    is_free_view: bool,
    num_persons: int = 4,
) -> np.ndarray:
    label_cell = np.full((TILE_H, LABEL_W, 3), (22, 25, 32), dtype=np.uint8)
    cv2.rectangle(label_cell, (0, 0), (LABEL_W - 1, TILE_H - 1), (58, 62, 72), 1)
    cv2.putText(label_cell, row_title, (10, TILE_H // 2 - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 244, 255), 1, cv2.LINE_AA)
    cv2.putText(label_cell, row_subtitle, (10, TILE_H // 2 + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, (150, 200, 255), 1, cv2.LINE_AA)
    cv2.putText(label_cell, f"frame={frame_idx:03d}", (10, TILE_H // 2 + 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.41, (150, 158, 175), 1, cv2.LINE_AA)

    # 1. Input I0
    col1 = _stamp_badge(_fit_bgr(ref_i0_bgr), angle_badge, (255, 235, 150)) if ref_i0_bgr is not None else _blank_tile("Missing I0")

    # 2. Coarse RGB
    coarse_path = _find_frame(view_dirs.get("coarse_rgb"), frame_idx)
    coarse_bgr = _read_bgr(coarse_path)
    col2 = _fit_bgr(coarse_bgr) if coarse_bgr is not None else _blank_tile("N/A", "No Coarse RGB")

    # 3. FG Mask (alpha or explicit mask)
    mask_path = _find_frame(view_dirs.get("fg_mask"), frame_idx, prefixes=("alpha_", ""))
    if mask_path is None and view_dirs.get("fg_mask") is not None:
        mask_path = _find_frame(view_dirs.get("fg_mask"), frame_idx, prefixes=("",))
        if mask_path is None:
            # check *_union.png convention
            cands = list(Path(view_dirs["fg_mask"]).glob(f"{frame_idx:05d}*union*.png"))
            mask_path = cands[0] if cands else None
    fg_mask = _read_gray(mask_path)
    col3 = _render_mask_tile(fg_mask)

    # 4. Instance Map
    inst_path = _find_frame(view_dirs.get("instance"), frame_idx)
    inst_id_dir = view_dirs.get("instance_id")
    if inst_id_dir is None and view_dirs.get("instance") is not None:
        sibling = Path(view_dirs["instance"]).parent / "instance_id"
        if sibling.exists():
            inst_id_dir = sibling
    id_path = _find_frame(inst_id_dir, frame_idx)
    col4 = _render_instance_tile(inst_path, id_path, num_persons=num_persons)

    # 5. Depth
    depth_gray = _read_gray(_find_frame(view_dirs.get("depth"), frame_idx))
    col5 = _render_depth_tile(depth_gray, fg_mask)

    # 6. Normal
    normal_bgr = _read_bgr(_find_frame(view_dirs.get("normal"), frame_idx))
    col6 = _fit_bgr(normal_bgr) if normal_bgr is not None else _blank_tile("N/A", "No Normal")

    # 7. Refined RGB
    refined_bgr = _read_bgr(_find_frame(view_dirs.get("refined_rgb"), frame_idx))
    col7 = _fit_bgr(refined_bgr) if refined_bgr is not None else _blank_tile("N/A", "Coarse-Only")

    # 8. GT RGB
    if is_free_view:
        gt_bgr = None
        col8 = _blank_tile("No GT", "(Free-View Orbit)")
    else:
        gt_bgr = _read_bgr(_find_frame(view_dirs.get("gt_rgb"), frame_idx))
        col8 = _fit_bgr(gt_bgr) if gt_bgr is not None else _blank_tile("N/A", "Missing GT")

    # 9. Error / Diff
    eval_mask_path = _find_frame(view_dirs.get("eval_mask"), frame_idx)
    eval_mask = _read_gray(eval_mask_path)
    col9 = _render_error_or_diff_tile(is_free_view, coarse_bgr, refined_bgr, gt_bgr, eval_mask, fg_mask)

    return np.concatenate([label_cell, col1, col2, col3, col4, col5, col6, col7, col8, col9], axis=1)


def generate_three_timepoint_panels(
    scene_name: str,
    ref_i0_path: Path,
    same_view: Dict[str, Optional[Path]],
    cross_view: Dict[str, Optional[Path]],
    free_view: Dict[str, Optional[Path]],
    out_dir: Path,
    total_frames: int = 81,
    orbit_frames: int = 48,
    cross_cam_label: str = "camB",
    cross_angle_deg: Optional[float] = None,
    orbit_azimuths_deg: Optional[List[float]] = None,
    num_persons: int = 3,
    method_tag: str = "LiveCrowd",
) -> List[Path]:
    """Render and write panel_tXXX_{init,mid,end}.jpg into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_i0_bgr = _read_bgr(Path(ref_i0_path))

    t_init = 0
    t_mid = max((total_frames - 1) // 2, 0)
    t_end = max(total_frames - 1, 0)

    o_init = 0
    o_mid = max(orbit_frames // 2, 0)
    o_end = max(orbit_frames - 1, 0)

    checkpoints = [
        ("init", t_init, o_init),
        ("mid", t_mid, o_mid),
        ("end", t_end, o_end),
    ]

    total_w = LABEL_W + TILE_W * len(COLUMN_HEADERS)
    col_bar = np.full((HEADER_H, total_w, 3), (26, 30, 40), dtype=np.uint8)
    cv2.putText(col_bar, "View \\ Modality", (10, 29),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 208, 225), 1, cv2.LINE_AA)
    for idx, text in enumerate(COLUMN_HEADERS):
        x0 = LABEL_W + idx * TILE_W
        cv2.line(col_bar, (x0, 0), (x0, HEADER_H - 1), (58, 62, 72), 1)
        cv2.putText(col_bar, text, (x0 + 10, 29),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 248, 255), 1, cv2.LINE_AA)

    written: List[Path] = []
    for slot_name, f_idx, o_idx in checkpoints:
        title_bar = np.full((TITLE_H, total_w, 3), (15, 18, 25), dtype=np.uint8)
        headline = (
            f"{method_tag} | Scene: {scene_name} | Slot: {slot_name.upper()} "
            f"(Seq Frame t={f_idx:03d}/{total_frames - 1:03d}, Free-View Orbit idx={o_idx:03d}/{max(orbit_frames - 1, 0):03d})"
        )
        cv2.putText(title_bar, headline, (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 245, 200), 2, cv2.LINE_AA)

        cross_badge = (
            f"I0 -> {cross_cam_label} ({cross_angle_deg:.1f} deg)"
            if cross_angle_deg is not None else f"I0 -> {cross_cam_label} (Cross)"
        )
        if orbit_azimuths_deg and 0 <= o_idx < len(orbit_azimuths_deg):
            az_text = f"I0 -> Orbit ({orbit_azimuths_deg[o_idx]:+.0f} deg)"
            orbit_sub = f"Azimuth {orbit_azimuths_deg[o_idx]:+.0f} deg"
        else:
            az_deg = -180.0 + 360.0 * o_idx / max(orbit_frames, 1)
            az_text = f"I0 -> Orbit ({az_deg:+.0f} deg)"
            orbit_sub = f"Azimuth {az_deg:+.0f} deg"

        row1 = _build_view_row(
            "Row 1: Same-View", "Cam A (0.0 deg)", ref_i0_bgr, "Ref I0 (Same-View 0 deg)",
            same_view, f_idx, is_free_view=False, num_persons=num_persons
        )
        row2 = _build_view_row(
            "Row 2: Eval View",
            f"{cross_cam_label} ({cross_angle_deg:.1f} deg)" if cross_angle_deg is not None else cross_cam_label,
            ref_i0_bgr, cross_badge,
            cross_view, f_idx, is_free_view=False, num_persons=num_persons
        )
        row3 = _build_view_row(
            "Row 3: Free-View", orbit_sub, ref_i0_bgr, az_text,
            free_view, o_idx, is_free_view=True, num_persons=num_persons
        )

        panel = np.vstack([title_bar, col_bar, row1, row2, row3])
        out_path = out_dir / f"panel_t{f_idx:03d}_{slot_name}.jpg"
        cv2.imwrite(str(out_path), panel, [cv2.IMWRITE_JPEG_QUALITY, 94])
        written.append(out_path)
    return written


def _view_dict_from_condition_dir(
    cond_dir: Optional[Path],
    refined_dir: Optional[Path] = None,
    gt_dir: Optional[Path] = None,
    eval_mask_dir: Optional[Path] = None,
) -> Dict[str, Optional[Path]]:
    if cond_dir is None:
        return {
            "coarse_rgb": None, "fg_mask": None, "instance": None, "instance_id": None,
            "depth": None, "normal": None, "refined_rgb": refined_dir,
            "gt_rgb": gt_dir, "eval_mask": eval_mask_dir,
        }
    cond_dir = Path(cond_dir)
    coarse_sub = cond_dir / "coarse" if (cond_dir / "coarse").exists() else (
        cond_dir / "coarse_rgb" if (cond_dir / "coarse_rgb").exists() else cond_dir / "rgb"
    )
    fg_sub = cond_dir / "alpha" if (cond_dir / "alpha").exists() else (
        cond_dir / "masks" if (cond_dir / "masks").exists() else coarse_sub
    )
    return {
        "coarse_rgb": coarse_sub if coarse_sub.exists() else None,
        "fg_mask": fg_sub if fg_sub.exists() else None,
        "instance": (cond_dir / "instance") if (cond_dir / "instance").exists() else None,
        "instance_id": (cond_dir / "instance_id") if (cond_dir / "instance_id").exists() else None,
        "depth": (cond_dir / "depth") if (cond_dir / "depth").exists() else None,
        "normal": (cond_dir / "normal") if (cond_dir / "normal").exists() else None,
        "refined_rgb": refined_dir,
        "gt_rgb": gt_dir,
        "eval_mask": eval_mask_dir,
    }


def main():
    ap = argparse.ArgumentParser(description="Generate standard init/mid/end 3x9 diagnostic panels.")
    ap.add_argument("--benchmark-clip", type=Path, required=True, help="Path to benchmark clip dir")
    ap.add_argument("--cond-root", type=Path, default=None, help="Root containing camA/, camB/, orbit/ condition subdirs")
    ap.add_argument("--orbit-cond-dir", type=Path, default=None, help="Explicit orbit condition dir if separate")
    ap.add_argument("--refined-root", type=Path, default=None, help="Optional root containing camA/, camB/, orbit/ refined RGBs")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output panels/ directory")
    ap.add_argument("--cross-cam", default="camB", help="Cross-view camera tag for Row 2")
    ap.add_argument("--method-tag", default="LiveCrowd")
    args = ap.parse_args()

    clip = args.benchmark_clip.resolve()
    ref_i0 = clip / "ref_camA_f0.png"
    if not ref_i0.exists():
        ref_i0 = clip / "gt/camA/00000.png"
    cams_file = clip / "cameras.json" if (clip / "cameras.json").exists() else clip / "gt/cameras.json"
    cams_meta = json.loads(cams_file.read_text(encoding="utf-8"))
    scene_name = cams_meta.get("scene", clip.name)
    persons = cams_meta.get("persons", ["person_0", "person_1"])
    total_frames = int(cams_meta.get("window", {}).get("frames", 81))

    cross_angle = None
    if "camA" in cams_meta.get("cams", {}) and args.cross_cam in cams_meta.get("cams", {}):
        a_axis = np.asarray(cams_meta["cams"]["camA"]["w2c"], dtype=np.float64)[2, :3]
        b_axis = np.asarray(cams_meta["cams"][args.cross_cam]["w2c"], dtype=np.float64)[2, :3]
        cross_angle = float(np.degrees(np.arccos(np.clip(
            np.dot(a_axis, b_axis) / (np.linalg.norm(a_axis) * np.linalg.norm(b_axis)), -1.0, 1.0
        ))))

    orbit_meta = cams_meta.get("orbit", {})
    orbit_frames = int(orbit_meta.get("frames", 48))
    orbit_az = orbit_meta.get("azimuth_deg", None)

    orbit_cond = args.orbit_cond_dir
    if orbit_cond is None and args.cond_root is not None:
        if (args.cond_root / "orbit").exists():
            orbit_cond = args.cond_root / "orbit"
        elif (args.cond_root / "camC_orbit").exists():
            orbit_cond = args.cond_root / "camC_orbit"
    if orbit_cond is not None and (orbit_cond / "coarse").exists():
        orbit_pngs = sorted([p for p in (orbit_cond / "coarse").glob("*.png") if not p.name.startswith("alpha_")])
        if orbit_pngs:
            orbit_frames = len(orbit_pngs)

    eval_mask_root = clip / "eval_masks"
    same_eval_mask = (eval_mask_root / "camA") if (eval_mask_root / "camA").exists() else None
    cross_eval_mask = (eval_mask_root / args.cross_cam) if (eval_mask_root / args.cross_cam).exists() else None

    same_view = _view_dict_from_condition_dir(
        (args.cond_root / "camA") if args.cond_root else None,
        refined_dir=(args.refined_root / "camA") if (args.refined_root and (args.refined_root / "camA").exists()) else None,
        gt_dir=clip / "gt/camA",
        eval_mask_dir=same_eval_mask,
    )
    cross_view = _view_dict_from_condition_dir(
        (args.cond_root / args.cross_cam) if args.cond_root else None,
        refined_dir=(args.refined_root / args.cross_cam) if (args.refined_root and (args.refined_root / args.cross_cam).exists()) else None,
        gt_dir=clip / f"gt/{args.cross_cam}",
        eval_mask_dir=cross_eval_mask,
    )
    free_view = _view_dict_from_condition_dir(
        orbit_cond,
        refined_dir=(args.refined_root / "orbit") if (args.refined_root and (args.refined_root / "orbit").exists()) else None,
        gt_dir=None,
        eval_mask_dir=None,
    )

    paths = generate_three_timepoint_panels(
        scene_name=scene_name,
        ref_i0_path=ref_i0,
        same_view=same_view,
        cross_view=cross_view,
        free_view=free_view,
        out_dir=args.out_dir,
        total_frames=total_frames,
        orbit_frames=orbit_frames,
        cross_cam_label=args.cross_cam,
        cross_angle_deg=cross_angle,
        orbit_azimuths_deg=orbit_az,
        num_persons=len(persons),
        method_tag=args.method_tag,
    )
    print(json.dumps({"panels": [str(p) for p in paths]}, indent=2))


if __name__ == "__main__":
    main()
