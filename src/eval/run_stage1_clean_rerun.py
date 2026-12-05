#!/usr/bin/env python3
"""Stage 1: clean-slate end-to-end re-run of the CURRENT pipeline on one benchmark scene.

Chain (all existing code, no per-scene patches):
  public_benchmark_v1 clip (gt/cameras/smplx)  ->  run_dynamic_clip.py (4DGS recon, 81f, camA-D conditions)
  -> render_orbit_conditions.py (48f 360 orbit) -> prepare_fg_gray.py -> v4_build_ar_roi_conditions.py
  -> infer_autoregressive.py (frozen V4: camA same_view s=1.0, camB / orbit cross_view s=0.7)
  -> paste ROI crops back to 832x480 -> 3x9 init/mid/end panels -> unified_eval (Coarse vs Refined) -> videos.

Output: outputs/<dataset>/<ts>-clean_rerun_<scene>/  (config/status/metrics/panels/videos/logs, tmp/ = recon assets)
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

WORK = Path("/mnt/d/yunfei/LiveCrowd")
sys.path.insert(0, str(WORK / "src"))
from eval.build_public_benchmark import BENCHMARK_SCENES

LHM_PY = "/root/miniconda3/envs/lhmpp/bin/python"
BENCH = WORK / "outputs/multi_dataset/20261205082027-public_benchmark_v1"
CKPT = WORK / "outputs/liverefiner/v4_fg_roi_refiner/checkpoint_step1000.pt"
PROMPT_CACHE = (WORK / "outputs/liverefiner/v4_dataset_fg_roi/cache_test/test/"
                "v4_harmony4d_01_hugging_001_hugging_camA_harmony4d_hugging_001_001_test.pt")
FFMPEG = "/usr/bin/ffmpeg"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, env, log, cwd=WORK, check=True):
    cmd = [str(c) for c in cmd]
    with open(log, "a", encoding="utf-8") as lf:
        lf.write("\n$ " + " ".join(cmd) + "\n")
        lf.flush()
        res = subprocess.run(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    if check and res.returncode != 0:
        raise RuntimeError(f"exit {res.returncode}: {' '.join(cmd[:3])} (see {log})")
    return res.returncode


def paste_back(pred_dir, box, out_dir, n, size=(832, 480)):
    out_dir.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = box
    for i in range(n):
        crop = cv2.imread(str(pred_dir / f"{i:05d}.png"), cv2.IMREAD_COLOR)
        canvas = np.full((size[1], size[0], 3), 128, np.uint8)
        canvas[y0:y1, x0:x1] = cv2.resize(crop, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_dir / f"{i:05d}.png"), canvas)


def encode_mp4(frames_glob_dir, out_path, fps=16):
    paths = sorted(p for p in Path(frames_glob_dir).glob("*.png") if not p.name.startswith("alpha_"))
    first = cv2.imread(str(paths[0]))
    h, w = first.shape[:2]
    proc = subprocess.Popen(
        [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
         "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)], stdin=subprocess.PIPE)
    for p in paths:
        proc.stdin.write(np.ascontiguousarray(cv2.imread(str(p))).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed {out_path}")
    return len(paths)


def tri_video(rows, out_path, labels, fps=16):
    """rows: list of frame-dir lists (per view row, columns = [coarse, refined, gt]); writes a grid mp4."""
    def read(d, i):
        paths = sorted(p for p in Path(d).glob("*.png") if not p.name.startswith("alpha_"))
        if d is None:
            return None
        img = cv2.imread(str(paths[min(i, len(paths) - 1)]))
        return cv2.resize(img, (416, 240), interpolation=cv2.INTER_AREA)
    n = min(len(sorted(p for p in Path(r[0]).glob("*.png") if not p.name.startswith("alpha_"))) for r in rows)
    proc = None
    for i in range(n):
        grid_rows = []
        for r, lab in zip(rows, labels):
            tiles = []
            for col, d in enumerate(r):
                if d is None:
                    t = np.full((240, 416, 3), 30, np.uint8)
                    cv2.putText(t, "No GT", (150, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)
                else:
                    t = read(d, i)
                tiles.append(t)
            row = np.concatenate(tiles, axis=1)
            cv2.putText(row, f"{lab} f{i:03d}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            grid_rows.append(row)
        frame = np.vstack(grid_rows)
        if proc is None:
            h, w = frame.shape[:2]
            proc = subprocess.Popen(
                [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                 "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)], stdin=subprocess.PIPE)
        proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    proc.stdin.close()
    proc.wait()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--exp-dir", type=Path, default=None)
    ap.add_argument("--skip-recon", action="store_true")
    args = ap.parse_args()

    spec = next(s for s in BENCHMARK_SCENES if s["scene_id"] == args.scene)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    exp = args.exp_dir or (WORK / "outputs" / spec["dataset"] / f"{ts}-clean_rerun_{args.scene}")
    exp = Path(exp).resolve()
    for sub in ("logs", "panels", "videos", "tmp"):
        (exp / sub).mkdir(parents=True, exist_ok=True)
    log = exp / "logs/pipeline.log"
    clip = exp / "tmp/clip"
    bench_clip = BENCH / "clips" / args.scene
    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat()
    stages = {}

    def mark(name, t):
        stages[name] = round(time.time() - t, 1)
        (exp / "status.json").write_text(json.dumps({
            "status": "running", "scene": args.scene, "gpu": args.gpu, "started_at_utc": started,
            "stages_sec": stages}, indent=2), encoding="utf-8")
        print(f"[{args.scene}] {name} done {stages[name]}s", flush=True)

    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": str(args.gpu), "CUDA_HOME": "/usr/local/cuda-12.4",
                "PATH": "/usr/local/cuda-12.4/bin:" + env.get("PATH", ""), "TORCH_CUDA_ARCH_LIST": "8.9",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "OPENBLAS_CORETYPE": "Haswell",
                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONPATH": "src"})
    (exp / "config.json").write_text(json.dumps({
        "exp_name": exp.name, "stage": "Stage 1 clean-slate re-run", "scene": args.scene, "spec": spec,
        "gpu": args.gpu, "created_at_utc": started, "benchmark_clip": str(bench_clip),
        "refiner_checkpoint": str(CKPT), "refiner_checkpoint_sha256": sha(CKPT),
        "refiner_contract": {"same_view_strength": 1.0, "cross_view_strength": 0.7,
                             "zero_conv_inputs": "coarse_normal_inst", "steps": 50, "cfg": 6.0,
                             "seed": 20261203, "windows_81f": [0, 20, 40, 60], "windows_48f": [0, 20, 27]},
        "prompt_cache": str(PROMPT_CACHE),
        "asset_set": "final_multiview_v2_patched (current run_dynamic_clip.py default)",
        "notes": "Only camA/camB (+ camC/D coarse) rendered in ROI refine path; cross-view GT never read at inference."},
        indent=2), encoding="utf-8")

    # ---- 1. recon (current run_dynamic_clip.py) ----
    t = time.time()
    if not clip.exists():
        shutil.copytree(bench_clip, clip, ignore=shutil.ignore_patterns("eval_masks", "qc"))
    cfg_yaml = clip / "pipeline_config.yaml"
    if cfg_yaml.exists():
        import yaml
        pc = yaml.safe_load(cfg_yaml.read_text())
        if isinstance(pc, dict) and isinstance(pc.get("background"), dict):
            pc["background"]["camA_path"] = str(clip / "runs/run_bg_strict/camA_i0_inpaint.png")
            cfg_yaml.write_text(yaml.safe_dump(pc, sort_keys=False))
    cams = json.loads((clip / "cameras.json").read_text())
    cam_arg = ",".join(f"{k}={v['source_cam']}" for k, v in cams["cams"].items())
    if not args.skip_recon:
        rc = run([LHM_PY, "-u", WORK / "src/liverefiner/run_dynamic_clip.py",
                  "--source", spec["source"], "--output", clip, "--pair-root", exp / "tmp/raw_pairs",
                  "--dataset", spec["dataset"], "--sequence", args.scene, "--start", spec["start"],
                  "--frames", spec["frames"], "--stride", spec["stride"], "--cameras", cam_arg,
                  "--gpu", args.gpu, "--anti-bleed-dilate", 9, "--resume"], env, log, check=False)
        if rc != 0 and not (clip / "liverefiner_conditions/render_summary.json").exists():
            raise RuntimeError("recon failed before conditions were rendered; see logs/pipeline.log")
    mark("recon_4dgs_and_conditions", t)

    # ---- 2. 48f 360 orbit ----
    t = time.time()
    orbit = clip / "orbit"
    if not (orbit / "render_summary.json").exists():
        run([LHM_PY, "-u", WORK / "src/liverefiner/render_orbit_conditions.py", "--scene-root", clip,
             "--asset-set", "final_multiview_v2_patched", "--out-dir", orbit, "--orbit-frame", 40,
             "--frames", 48], env, log)
    mark("orbit_render", t)

    # ---- 3. FG-gray + ROI conditions ----
    t = time.time()
    link = clip / "coarse_renders_backdistilled_v2"
    if not link.exists():
        link.symlink_to("liverefiner_conditions")
    fg = clip / "fg_gray"
    if not (fg / "report.json").exists() and not (fg / "masks/camA/00080.png").exists():
        run([LHM_PY, "-u", WORK / "src/liverefiner/prepare_fg_gray.py", "--scene-root", clip,
             "--frames", 81, "--out-dir", fg], env, log)
    cond = clip / "ar_cond"
    if not (cond / "roi_conditions.json").exists():
        run([LHM_PY, "-u", WORK / "src/liverefiner/v4_build_ar_roi_conditions.py", "--mode", "clip",
             "--fg-root", fg, "--render-root", clip / "liverefiner_conditions", "--views", "camA,camB",
             "--frames", 81, "--out", cond], env, log)
    if not (cond / "camC/coarse_rgb/00047.png").exists():
        run([LHM_PY, "-u", WORK / "src/liverefiner/v4_build_ar_roi_conditions.py", "--mode", "orbit",
             "--orbit-root", orbit, "--frames", 48, "--out", cond / "camC"], env, log)
    roi = json.loads((cond / "roi_conditions.json").read_text())
    orbit_meta_path = cond / "camC/roi_conditions.json"
    mark("fg_gray_and_roi_conditions", t)

    # ---- 4. frozen V4 AR inference ----
    t = time.time()
    ref = cond / "ref_i0_fg.png"
    base = ["--checkpoint", CKPT, "--zero-conv-inputs", "coarse_normal_inst", "--steps", 50,
            "--guidance-scale", 6.0, "--seed", 20261203, "--prompt-cache", PROMPT_CACHE,
            "--ref-path", ref, "--ref-guard", ref]
    out_ar = clip / "ar_out"
    for cam, view, frames, starts, strength in (
            ("camA", "same_view", 81, "0,20,40,60", 1.0), ("camB", "cross_view", 81, "0,20,40,60", 0.7),
            ("camC", "cross_view", 48, "0,20,27", 0.7)):
        seg = out_ar / cam
        if (seg / "inference_summary.json").exists():
            continue
        gt_args = [] if cam == "camC" else ["--gt-dir", cond / cam / "gt_rgb", "--mask-dir", cond / cam / "masks"]
        run([LHM_PY, "-u", WORK / "src/liverefiner/infer_autoregressive.py", *base,
             "--coarse-dir", cond / cam / "coarse_rgb", "--depth-dir", cond / cam / "depth",
             "--normal-dir", cond / cam / "normal", "--instance-dir", cond / cam / "instance", *gt_args,
             "--view-type", view, "--frames", frames, "--window-starts", starts, "--strength", strength,
             "--output-dir", seg], env, log)
    mark("v4_ar_inference", t)

    # ---- 5. paste ROI outputs back to 832x480 ----
    t = time.time()
    refined = exp / "tmp/refined_full"
    paste_back(out_ar / "camA/pred_rgb", roi["cams"]["camA"]["crop_box_xyxy"], refined / "camA/pred_rgb", 81)
    paste_back(out_ar / "camB/pred_rgb", roi["cams"]["camB"]["crop_box_xyxy"], refined / "camB/pred_rgb", 81)
    ob = json.loads(orbit_meta_path.read_text()) if orbit_meta_path.exists() else None
    if ob is not None and "crop_box_xyxy" in ob:
        obox = ob["crop_box_xyxy"]
    else:
        # build_orbit derives the box from alpha; recompute with the same helper
        sys.path.insert(0, str(WORK / "src/liverefiner"))
        from v4_build_ar_roi_conditions import crop_box as _cb
        k = np.ones((3, 3), np.uint8)
        alphas = [cv2.morphologyEx((cv2.imread(str(orbit / f"coarse/alpha_{i:05d}.png"), 0) >= 1).astype(np.uint8),
                                   cv2.MORPH_CLOSE, k) for i in range(48)]
        obox = list(_cb(alphas, 0.10))
    paste_back(out_ar / "camC/pred_rgb", obox, refined / "orbit/pred_rgb", 48)
    mark("paste_back", t)

    # ---- 6. panels + eval + videos ----
    t = time.time()
    from eval.make_diagnostic_panels import _view_dict_from_condition_dir, generate_three_timepoint_panels
    cond_root = clip / "liverefiner_conditions"
    ev = bench_clip
    same = _view_dict_from_condition_dir(cond_root / "camA", refined / "camA/pred_rgb", ev / "gt/camA",
                                         BENCH / "clips" / args.scene / "eval_masks/camA")
    cross = _view_dict_from_condition_dir(cond_root / "camB", refined / "camB/pred_rgb", ev / "gt/camB",
                                          BENCH / "clips" / args.scene / "eval_masks/camB")
    free = _view_dict_from_condition_dir(orbit, refined / "orbit/pred_rgb", None, None)
    panels = generate_three_timepoint_panels(
        scene_name=args.scene, ref_i0_path=ev / "ref_camA_f0.png", same_view=same, cross_view=cross,
        free_view=free, out_dir=exp / "panels", total_frames=81, orbit_frames=48, cross_cam_label="camB",
        cross_angle_deg=cams["cams"]["camB"]["angle_from_camA_deg"],
        orbit_azimuths_deg=cams["orbit"]["azimuth_deg"], num_persons=len(cams["persons"]),
        method_tag="LiveCrowd current pipeline (V4 refine)")

    from eval.unified_eval import MetricModels, evaluate_scene_predictions, format_markdown_report
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    models = MetricModels(device="cuda")
    results = {}
    results["Coarse 4DGS"] = evaluate_scene_predictions(
        models, bench_clip,
        {"camA": cond_root / "camA/coarse", "camB": cond_root / "camB/coarse"},
        orbit_dir=orbit / "coarse", orbit_mask_dir=orbit / "coarse")
    results["V4 refined (frozen)"] = evaluate_scene_predictions(
        models, bench_clip,
        {"camA": refined / "camA/pred_rgb", "camB": refined / "camB/pred_rgb"},
        orbit_dir=refined / "orbit/pred_rgb", orbit_mask_dir=orbit / "coarse")
    extra_cd = evaluate_scene_predictions(
        models, bench_clip, {"camC": cond_root / "camC/coarse", "camD": cond_root / "camD/coarse"})
    (exp / "metrics.json").write_text(json.dumps({
        "scene": args.scene, "protocol": "832x480 full frame, frozen eval_masks, FG composite on gray 128; "
        "refined output pasted back from ROI crop onto gray 128 (no GT used)",
        "methods": results, "coarse_extra_views_C_D": extra_cd["views"],
        "panels": [str(p) for p in panels], "ar_summaries": {
            cam: json.loads((out_ar / cam / "inference_summary.json").read_text()) for cam in ("camA", "camB", "camC")},
        "stages_sec": stages}, indent=2), encoding="utf-8")
    (exp / "metrics.md").write_text(format_markdown_report(f"Stage 1 clean re-run · {args.scene}", results),
                                    encoding="utf-8")

    n1 = tri_video([[cond_root / "camA/coarse", refined / "camA/pred_rgb", ev / "gt/camA"],
                    [cond_root / "camB/coarse", refined / "camB/pred_rgb", ev / "gt/camB"]],
                   exp / "videos/compare_camA_camB_81f.mp4", ["Same-View A", "Eval-View B"])
    n2 = tri_video([[orbit / "coarse", refined / "orbit/pred_rgb", None]], exp / "videos/compare_orbit_48f.mp4",
                   ["Free-View Orbit"])
    probe = {}
    for v in ("compare_camA_camB_81f.mp4", "compare_orbit_48f.mp4"):
        raw = subprocess.check_output(["/usr/bin/ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                                       "-show_entries", "stream=codec_name,width,height,nb_read_frames",
                                       "-of", "json", str(exp / "videos" / v)])
        probe[v] = json.loads(raw)["streams"][0]
    (exp / "videos/ffprobe_report.json").write_text(json.dumps(probe, indent=2), encoding="utf-8")
    mark("panels_eval_videos", t)

    (exp / "status.json").write_text(json.dumps({
        "status": "done", "scene": args.scene, "gpu": args.gpu, "started_at_utc": started,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(), "elapsed_sec": round(time.time() - t0, 1),
        "stages_sec": stages}, indent=2), encoding="utf-8")
    print(f"[{args.scene}] ALL DONE {round(time.time() - t0)}s -> {exp}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # leave a failure trace
        import traceback
        traceback.print_exc()
        sys.exit(1)
