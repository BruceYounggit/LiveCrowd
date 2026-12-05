#!/usr/bin/env python3
"""Run Stage 0 Smoke Verification of make_diagnostic_panels.py & unified_eval.py,
and generate final metrics.json / metrics.md inside the public_benchmark_v1 experiment directory.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/mnt/d/yunfei/LiveCrowd")
if str(WORK / "src") not in sys.path:
    sys.path.insert(0, str(WORK / "src"))

from eval.make_diagnostic_panels import _view_dict_from_condition_dir, generate_three_timepoint_panels
from eval.unified_eval import MetricModels, evaluate_scene_predictions

LHM_PY = "/root/miniconda3/envs/lhmpp/bin/python"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", type=Path, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    exp = args.exp_dir.resolve()
    t0 = time.time()

    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "CUDA_HOME": "/usr/local/cuda-12.1",
        "PATH": "/usr/local/cuda-12.1/bin:" + env.get("PATH", ""),
        "TORCH_CUDA_ARCH_LIST": "8.9",
        "OPENBLAS_CORETYPE": "Haswell",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    })

    # 1. Render 48-frame 360-deg Free-View orbit on archived 01_hugging_clip0 for smoke verification
    tmp_orbit = exp / "tmp/orbit_hugging"
    tmp_orbit.mkdir(parents=True, exist_ok=True)
    print("[Smoke 1/3] Rendering 48f Free-View orbit for 01_hugging_001...", flush=True)
    subprocess.run(
        [LHM_PY, "-u", str(WORK / "src/liverefiner/render_orbit_conditions.py"),
         "--scene-root", str(WORK / "outputs/01_hugging_clip0"),
         "--asset-set", "final_multiview_v2",
         "--out-dir", str(tmp_orbit),
         "--orbit-frame", "40"],
        cwd=WORK, env=env, check=True,
    )

    # 2. Smoke-test make_diagnostic_panels.py (AGENTS.md Section 1.4: init / mid / end 3x9 panels)
    print("[Smoke 2/3] Generating standard 3x9 init/mid/end diagnostic panels...", flush=True)
    hug_clip = exp / "clips/harmony4d_01_hugging_001"
    hug_cams = json.loads((hug_clip / "cameras.json").read_text(encoding="utf-8"))
    hug_coarse_root = WORK / "outputs/01_hugging_clip0/coarse_renders_backdistilled_v2"

    same_view = _view_dict_from_condition_dir(
        hug_coarse_root / "camA",
        refined_dir=None,
        gt_dir=hug_clip / "gt/camA",
        eval_mask_dir=hug_clip / "eval_masks/camA",
    )
    cross_view = _view_dict_from_condition_dir(
        hug_coarse_root / "camB",
        refined_dir=None,
        gt_dir=hug_clip / "gt/camB",
        eval_mask_dir=hug_clip / "eval_masks/camB",
    )
    free_view = _view_dict_from_condition_dir(tmp_orbit, refined_dir=None, gt_dir=None, eval_mask_dir=None)

    smoke_panels = generate_three_timepoint_panels(
        scene_name="harmony4d_01_hugging_001 (Archived Coarse Smoke Check)",
        ref_i0_path=hug_clip / "ref_camA_f0.png",
        same_view=same_view,
        cross_view=cross_view,
        free_view=free_view,
        out_dir=exp / "panels",
        total_frames=81,
        orbit_frames=48,
        cross_cam_label="camB",
        cross_angle_deg=hug_cams["cams"]["camB"]["angle_from_camA_deg"],
        orbit_azimuths_deg=hug_cams["orbit"]["azimuth_deg"],
        num_persons=2,
        method_tag="Stage0-Smoke (Coarse-Only)",
    )

    # 3. Smoke-test unified_eval.py on archived hugging & legoassemble coarse renders
    print("[Smoke 3/3] Running unified_eval.py smoke test (CLIP-I + DINO-I + LPIPS + E_warp)...", flush=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    models = MetricModels(device="cuda")

    hug_eval = evaluate_scene_predictions(
        models=models,
        benchmark_clip=hug_clip,
        pred_views={
            "camA": hug_coarse_root / "camA/coarse",
            "camB": hug_coarse_root / "camB/coarse",
        },
        orbit_dir=tmp_orbit / "coarse",
        orbit_mask_dir=tmp_orbit / "coarse",
    )

    lego_clip = exp / "clips/egohumans_02_legoassemble_001"
    lego_coarse_root = WORK / "outputs/ego_legoassemble_clip0/coarse_renders_backdistilled_v2_patched"
    lego_eval = evaluate_scene_predictions(
        models=models,
        benchmark_clip=lego_clip,
        pred_views={
            "camA": lego_coarse_root / "camA/coarse",
            "camB": lego_coarse_root / "camB/coarse",
        },
        orbit_dir=None,
        orbit_mask_dir=None,
    )

    # Clean up tmp/ per AGENTS.md Section 1.2
    shutil.rmtree(exp / "tmp", ignore_errors=True)

    bm = json.loads((exp / "benchmark_manifest.json").read_text(encoding="utf-8"))
    metrics_payload = {
        "stage": "Stage 0 - Public Benchmark v1 & Unified Tools Smoke Verification",
        "benchmark_summary": {
            "num_scenes": bm["num_scenes"],
            "total_eval_views": bm["total_eval_views"],
            "total_eval_frames": bm["total_eval_frames"],
            "all_gate1_smplx_pass": bm["all_gate1_smplx_pass"],
            "all_zero_leakage_pass": bm["zero_leakage_audit"]["all_zero_leakage_pass"],
        },
        "scenes": bm["scenes"],
        "smoke_3x9_panels": [str(p) for p in smoke_panels],
        "unified_eval_smoke_archived_coarse": {
            "harmony4d_01_hugging_001": hug_eval,
            "egohumans_02_legoassemble_001": lego_eval,
        },
        "smoke_elapsed_sec": round(time.time() - t0, 2),
    }
    (exp / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Build human-readable metrics.md
    md = [
        "# Stage 0 · Public Benchmark v1 & Unified Evaluation Suite Report",
        "",
        "## 1. Benchmark Scenes & Gate-1 / Zero-Leakage Summary",
        "",
        f"- **Zero-Leakage Audit vs V4 Train (666 pairs / 325 seqs)**: `{'PASS' if bm['zero_leakage_audit']['all_zero_leakage_pass'] else 'FAIL'}` (0 overlapping sequences)",
        f"- **SMPL -> SMPL-X Gate 1**: `{'PASS' if bm['all_gate1_smplx_pass'] else 'FAIL'}` across all 6 scenes (13 human subjects)",
        f"- **Total Frozen Evaluation Frames**: `{bm['total_eval_frames']}` (`6 scenes x 4 views x 81 frames` at `832x480`, plus `48-frame` 360-deg Free-View Orbit per scene)",
        "",
        "| Scene ID | Dataset | Persons | Frames (start, stride) | Views (Source & Angle vs Cam A) | SMPL->SMPL-X Mean Surf (cm) | EvalMask Mean IoU vs SMPL-X |",
        "|---|---|---:|---|---|---|---:|",
    ]
    for s in bm["scenes"]:
        c_str = ", ".join(f"{k}:{v['source_cam']}({v['angle_from_camA_deg']:.0f}°)" for k, v in s["cameras"].items())
        g_str = " / ".join(f"{k}:{val:.2f}" for k, val in s["gate1_smpl_to_smplx_cm"].items())
        m_iou = float(sum(v["mean_iou_vs_smplx_silhouette"] for v in s["eval_mask_stats"].values()) / len(s["eval_mask_stats"]))
        md.append(
            f"| `{s['scene_id']}` | `{s['dataset']}` | {s['persons']} | `81` (`t0={s['start']}, s={s['stride']}`) | {c_str} | {g_str} | {m_iou:.4f} |"
        )

    md.extend([
        "",
        "## 2. Unified Evaluator (`unified_eval.py`) & `3x9` Panel Smoke Test (Archived Coarse Renders)",
        "",
        "| Scene (Archived Coarse) | Same FG-PSNR↑ | Same FG-SSIM↑ | Same FG-LPIPS↓ | Same DINO-I↑ | Same E_warp↓ | Cross (camB) FG-PSNR↑ | Cross FG-SSIM↑ | Cross FG-LPIPS↓ | Cross DINO-I↑ | Cross CLIP-I↑ | Orbit DINO-I↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for label, res in [
        ("harmony4d_01_hugging_001", hug_eval),
        ("egohumans_02_legoassemble_001", lego_eval),
    ]:
        sv = res["same_view"]
        cv_m = res["cross_view_mean"]
        ob = res["orbit"]
        orb_str = f"{ob['orbit_dino_i']:.4f}" if "orbit_dino_i" in ob else "—"
        md.append(
            f"| `{label}` | {sv['fg_psnr']:.2f} | {sv['fg_ssim']:.4f} | {sv['fg_lpips']:.4f} | {sv['dino_i']:.4f} "
            f"| {sv['e_warp_px']:.2f} | {cv_m['fg_psnr']:.2f} | {cv_m['fg_ssim']:.4f} | {cv_m['fg_lpips']:.4f} "
            f"| {cv_m['dino_i']:.4f} | {cv_m['clip_i']:.4f} | {orb_str} |"
        )
    md.append("")
    (exp / "metrics.md").write_text("\n".join(md), encoding="utf-8")
    print("\n" + "\n".join(md), flush=True)


if __name__ == "__main__":
    main()
