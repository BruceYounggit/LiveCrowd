import argparse
import json
import os
import subprocess
import time
from pathlib import Path

WORK = Path("/mnt/d/yunfei/LiveCrowd")
LHM_PY = "/root/miniconda3/envs/lhmpp/bin/python"
SAM2_PY = "/root/miniconda3/envs/sam2/bin/python"
REF_PY = "/mnt/d/yunfei/envs/depthsplat_ff/bin/python"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pair-root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--frames", type=int, default=21)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--cameras", default=None,
                        help="explicit tag=camera mapping; auto-select when omitted")
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--skip-reconstruction", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--anti-bleed-dilate", type=int, default=0,
                        help="grow other-person masks by this ellipse kernel in step2b/step2f")
    args = parser.parse_args()
    out = args.output.resolve()
    pair_root = args.pair_root.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pair_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "LIVECROWD_DATASET": str(args.source),
        "LIVECROWD_OUT": str(out),
        "LIVECROWD_CONFIG": str(out / "pipeline_config.yaml"),
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_HOME": "/usr/local/cuda-12.4",
        "PATH": "/usr/local/cuda-12.4/bin:" + env.get("PATH", ""),
        "TORCH_CUDA_ARCH_LIST": "8.9",
        "OPENBLAS_CORETYPE": "Haswell",
    })
    tags = ([item.split("=", 1)[0] for item in args.cameras.split(",")]
            if args.cameras else [])
    if not tags and (out / "gt/cameras.json").exists():
        tags = list(json.loads((out / "gt/cameras.json").read_text())["cams"])
    persons = [item["id"] for item in json.loads((out / "persons.json").read_text())["persons"]] if (out / "persons.json").exists() else []

    def completed(name):
        if name == "prepare_clip":
            return (out / "scene_manifest.json").exists()
        if name == "smpl_to_smplx":
            return (out / "smplx/metrics.json").exists()
        if name == "geometry":
            return (out / "masks/geom.npz").exists()
        if name == "sam2_geometry_masks":
            return bool(persons) and all((out / f"masks/{person}.png").exists() for person in persons)
        if name == "build_pose_json":
            return bool(persons) and all((out / f"pose_json/{person}/smplx_params/00000.json").exists() for person in persons)
        if name == "lhm_prepare":
            return (out / "occlusion_ab/prepared/summary.json").exists()
        if name == "lhm_infer":
            return bool(persons) and all((out / f"occlusion_ab/runs/visible_dcr_given/{person}/posed.ply").exists() for person in persons)
        if name == "multiview_inputs":
            return bool(persons) and all((out / f"multiview_refiner_inputs/{person}/metadata.json").exists() for person in persons)
        if name == "pseudo_gt":
            return (out / "multiview_refiner_pseudo_gt/summary.json").exists()
        if name == "brightness":
            return (out / "multiview_refiner_pseudo_gt_patched/calibration_summary.json").exists()
        if name == "sam2_rgb_first_frame":
            return (out / "masks_sam2_camA/masks.json").exists()
        if name == "writeback":
            return bool(persons) and all((out / f"occlusion_ab/adapted_multiview_v2_patched/{person}.npz").exists() for person in persons)
        if name == "build_assets":
            return (out / "occlusion_ab/final_multiview_v2_patched/summary.json").exists()
        if name == "background":
            return (out / "runs/run_bg_strict/status.json").exists()
        if name.startswith("sam2_video_"):
            tag = name.removeprefix("sam2_video_")
            metadata_path = out / f"masks_sam2_{tag}/masks.json"
            if not metadata_path.exists():
                return False
            metadata = json.loads(metadata_path.read_text())
            frame_count = len(list((out / f"gt/{tag}").glob("*.png")))
            return int(metadata.get("frames", 0)) == frame_count
        if name == "render_conditions":
            return (out / "liverefiner_conditions/render_summary.json").exists()
        if name == "build_pairs":
            manifest = pair_root / f"pairs_{args.dataset}_{args.sequence}.jsonl"
            if not manifest.exists():
                return False
            rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
            frame_count = len(list((out / "gt/camA").glob("*.png")))
            return bool(rows) and all(
                len(list(Path(row["fg_mask_dir"]).glob("*_union.png"))) == frame_count
                for row in rows)
        return False

    steps = []

    def add(name, python, script, *script_args):
        steps.append((name, [python, "-u", str(WORK / script), *map(str, script_args)]))

    camera_args = ["--cameras", args.cameras] if args.cameras else []
    bleed_args = (["--anti-bleed-dilate", str(args.anti_bleed_dilate)]
                  if args.anti_bleed_dilate > 0 else [])
    other_args = (["--other-dilation", str(args.anti_bleed_dilate)]
                  if args.anti_bleed_dilate > 0 else [])
    add("prepare_clip", LHM_PY, "src/liverefiner/prepare_dynamic_clip.py",
        "--source", args.source, "--output", out, "--start", args.start,
        "--frames", args.frames, "--stride", args.stride, *camera_args)
    if not args.skip_reconstruction:
        add("smpl_to_smplx", LHM_PY, "src/step1_smpl_to_smplx.py", "--shape-mode", "stable")
        add("geometry", LHM_PY, "src/step2a_geom.py")
        add("sam2_geometry_masks", SAM2_PY, "src/step2b_sam2.py", *bleed_args)
        add("build_pose_json", LHM_PY, "src/build_pose_json.py", "--index", 0, "--cam", "camA")
        add("lhm_prepare", LHM_PY, "src/step2d_occlusion_recon.py", "prepare")
        add("lhm_infer", LHM_PY, "src/step2d_occlusion_recon.py", "infer",
            "--variant", "visible_dcr", "--shape", "given")
        add("multiview_inputs", LHM_PY, "src/render_hugging_multiview_inputs.py")
        add("pseudo_gt", REF_PY, "src/run_hugging_multiview_refiner.py",
            "--input-dir", out / "multiview_refiner_inputs",
            "--output-dir", out / "multiview_refiner_pseudo_gt",
            "--checkpoint", WORK / "outputs/thuman21_refiner/checkpoints_v2/best.pt",
            "--batch-size", 2)
        add("sam2_rgb_first_frame", SAM2_PY, "src/generate_sam2_rgb_masks.py", "--cam", "camA")
        add("brightness", LHM_PY, "src/calibrate_pseudo_gt_brightness.py",
            "--input-root", out / "multiview_refiner_pseudo_gt",
            "--output-root", out / "multiview_refiner_pseudo_gt_patched",
            "--asset-root", out / "multiview_refiner_inputs",
            "--gain-min", 0.65, "--gain-max", 1.15)
        add("background", REF_PY, "src/step2e_single_image_bg.py", "--backend", "sd")
        add("writeback", LHM_PY, "src/step2f_adapt_occlusion.py",
            "--person", "all", "--use-multiview-refiner", "--steps", 300,
            "--color-prior-weight", 0.01, "--train-scale", "--scale-lr", 0.005,
            "--scale-delta-min", -0.15, "--scale-delta-max", 0.35, "--plate-weight", 0.02,
            "--cam-loss-weight", 4.0, "--alpha-supervision", "sam2",
            "--pseudo-alpha-supervision", "background", "--cam-alpha-weight", 10.0,
            "--holdout-every", 0, "--auto-clothing-prior", *other_args,
            "--multiview-input-root", out / "multiview_refiner_inputs",
            "--multiview-pseudo-root", out / "multiview_refiner_pseudo_gt_patched",
            "--multiview-output-dir", out / "occlusion_ab/adapted_multiview_v2_patched")
        add("build_assets", LHM_PY, "src/step2g_build_occlusion_assets.py",
            "--adapted-dir", out / "occlusion_ab/adapted_multiview_v2_patched",
            "--output-dir", out / "occlusion_ab/final_multiview_v2_patched")
    steps.append(("_expand_camera_steps", None))
    log_path = out.parent / f"{out.name}_pipeline.log"
    records = []
    with log_path.open("a", encoding="utf-8") as log:
        step_index = 0
        while step_index < len(steps):
            name, command = steps[step_index]
            if name == "_expand_camera_steps":
                if not tags:
                    tags = list(json.loads((out / "gt/cameras.json").read_text())["cams"])
                dynamic_steps = []
                for tag in tags:
                    dynamic_steps.append((f"sam2_video_{tag}", [
                        SAM2_PY, "-u", str(WORK / "src/generate_sam2_rgb_masks.py"),
                        "--cam", tag, "--video", "--force"]))
                dynamic_steps.append(("render_conditions", [
                    LHM_PY, "-u", str(WORK / "src/liverefiner/render_dynamic_conditions.py"),
                    "--out-root", str(out), "--asset-set", "final_multiview_v2_patched"]))
                dynamic_steps.append(("build_pairs", [
                    LHM_PY, "-u", str(WORK / "src/liverefiner/build_dynamic_pairs.py"),
                    "--clip", str(out), "--condition-root", str(out / "liverefiner_conditions"),
                    "--pair-root", str(pair_root), "--dataset", args.dataset,
                    "--sequence", args.sequence, "--split", args.split,
                    "--views", ",".join(tags)]))
                steps[step_index:step_index + 1] = dynamic_steps
                continue
            if args.resume and completed(name):
                print(f"[{name}] skip completed", flush=True)
                records.append({"step": name, "status": "skipped_completed"})
                step_index += 1
                continue
            started = time.time()
            log.write(json.dumps({"step": name, "command": command}) + "\n")
            log.flush()
            print(f"[{name}] start", flush=True)
            subprocess.run(command, cwd=WORK, env=env, check=True,
                           stdout=log, stderr=subprocess.STDOUT)
            record = {"step": name, "elapsed_sec": time.time() - started, "status": "completed"}
            records.append(record)
            print(f"[{name}] done {record['elapsed_sec']:.1f}s", flush=True)
            step_index += 1
    (out / "liverefiner_dynamic_pipeline.json").write_text(
        json.dumps({"steps": records, "pair_root": str(pair_root)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
