#!/usr/bin/env python3
"""Stage 2A: Evaluate CrowdGaussian (CVPR 2026) 2D CrowdRefiner on Stage 1 scenes.

Loads the 10k-step CrowdRefiner checkpoint (`scl10k_on/last.pt`) using
`SDTurboRefiner.arch_from_checkpoint(ck)` (latent_fusion=True, train_unet=True),
runs single-step refinement (tau=200) on Coarse 4DGS + Normal renders for
`camA` (81f), `camB` (81f), and `orbit` (48f), pastes back to 832x480,
and evaluates with `unified_eval.py` + `make_diagnostic_panels.py`.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

WORK = Path("/mnt/d/yunfei/LiveCrowd")
CG_REPO = Path("/mnt/d/yunfei/dygsa/DCR/crowdgaussian")
SD_SNAP = "/root/.cache/huggingface/hub/models--stabilityai--sd-turbo/snapshots/b261bac6fd2cf515557d5d0707481eafa0485ec2"
CG_CKPT = CG_REPO / "outputs/exp_refiner/scl10k_on/last.pt"
BENCH_ROOT = WORK / "outputs/multi_dataset/20261205082027-public_benchmark_v1"

STAGE1_EXPS = {
    "harmony4d_01_hugging_001": WORK / "outputs/harmony4d/20261205093642-clean_rerun_harmony4d_01_hugging_001",
    "harmony4d_08_ballroom2_007": WORK / "outputs/harmony4d/20261205093701-clean_rerun_harmony4d_08_ballroom2_007",
    "egohumans_02_legoassemble_001": WORK / "outputs/egohumans/20261205093715-clean_rerun_egohumans_02_legoassemble_001",
}


def load_refiner(ckpt_path: Path, device: str):
    if str(CG_REPO) not in sys.path:
        sys.path.insert(0, str(CG_REPO))
    import compat_shims.torchvision_patch  # noqa: F401
    from crowdgaussian.stage2.refiner import SDTurboRefiner

    ck = torch.load(str(ckpt_path), map_location="cpu")
    arch = SDTurboRefiner.arch_from_checkpoint(ck)
    refiner = SDTurboRefiner(SD_SNAP, device=device, dtype=torch.float16, **arch)
    refiner.vae.decoder.load_state_dict({k: v.half() for k, v in ck["lora"].items()})
    refiner.pose_net.load_state_dict({k: v.half() for k, v in ck["pose_net"].items()})
    if "unet" in ck:
        refiner.unet.load_state_dict({k: v.half() for k, v in ck["unet"].items()})
    refiner.eval()
    return refiner


@torch.no_grad()
def refine_sequence(refiner, rgb_dir: Path, nrm_dir: Path, out_dir: Path, tau: int = 200, batch_size: int = 4):
    out_dir.mkdir(parents=True, exist_ok=True)
    rgb_files = sorted(rgb_dir.glob("*.png"))
    nrm_files = sorted(nrm_dir.glob("*.png"))
    assert len(rgb_files) == len(nrm_files) and len(rgb_files) > 0, f"Mismatch in {rgb_dir} vs {nrm_dir}"

    dev = refiner.device
    for i in range(0, len(rgb_files), batch_size):
        b_rgb = rgb_files[i : i + batch_size]
        b_nrm = nrm_files[i : i + batch_size]
        imgs, nrms = [], []
        orig_hw = None
        for rp, np_ in zip(b_rgb, b_nrm):
            im = cv2.cvtColor(cv2.imread(str(rp)), cv2.COLOR_BGR2RGB)
            nm = cv2.cvtColor(cv2.imread(str(np_)), cv2.COLOR_BGR2RGB)
            orig_hw = im.shape[:2]
            # SD-Turbo expects 512x512 or multiple of 64; resize to 512x512 for CrowdRefiner then resize back
            im_t = torch.from_numpy(im).permute(2, 0, 1).float() / 255.0
            nm_t = torch.from_numpy(nm).permute(2, 0, 1).float() / 255.0
            im_t = F.interpolate(im_t.unsqueeze(0), size=(512, 512), mode="bilinear", align_corners=False)[0]
            nm_t = F.interpolate(nm_t.unsqueeze(0), size=(512, 512), mode="bilinear", align_corners=False)[0]
            imgs.append(im_t * 2.0 - 1.0)
            nrms.append(nm_t * 2.0 - 1.0)
        x = torch.stack(imgs, dim=0).to(dev, dtype=torch.float16)
        c = torch.stack(nrms, dim=0).to(dev, dtype=torch.float16)
        out = refiner(x, c, tau=tau)
        out = (out.clamp(-1, 1) + 1.0) * 0.5
        out = F.interpolate(out.float(), size=orig_hw, mode="bilinear", align_corners=False)
        for j, rp in enumerate(b_rgb):
            arr = (out[j].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            cv2.imwrite(str(out_dir / rp.name), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--tau", type=int, default=200)
    ap.add_argument("--scenes", nargs="+", default=list(STAGE1_EXPS.keys()))
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    device = "cuda:0"

    ts = dt.datetime.now().strftime("%Y%m%d%H%M%S")
    exp_dir = WORK / "outputs/multi_dataset" / f"{ts}-baseline_crowdgaussian_cvpr26"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "logs").mkdir(exist_ok=True)
    (exp_dir / "panels").mkdir(exist_ok=True)

    (exp_dir / "config.json").write_text(json.dumps({
        "method": "CrowdGaussian (CVPR 2026) - CrowdRefiner scl10k_on",
        "checkpoint": str(CG_CKPT),
        "tau": args.tau,
        "scenes": args.scenes,
    }, indent=2))
    (exp_dir / "status.json").write_text(json.dumps({"state": "running", "start": ts}, indent=2))

    t0 = time.time()
    refiner = load_refiner(CG_CKPT, device)
    all_metrics = {}

    for scene in args.scenes:
        s_dir = STAGE1_EXPS[scene]
        clip_dir = s_dir / "tmp/clip"
        bench_clip = BENCH_ROOT / "clips" / scene
        out_scene = exp_dir / scene
        out_scene.mkdir(parents=True, exist_ok=True)

        for view in ["camA", "camB", "orbit"]:
            rgb_dir = clip_dir / "liverefiner_conditions" / view / "coarse"
            nrm_dir = clip_dir / "liverefiner_conditions" / view / "normal"
            refine_sequence(refiner, rgb_dir, nrm_dir, out_scene / view, tau=args.tau)

        # Evaluate with unified_eval.py
        eval_json = out_scene / "metrics.json"
        cmd = [
            "/root/miniconda3/envs/lhmpp/bin/python", "-u", str(WORK / "src/eval/unified_eval.py"),
            "--pred-same-dir", str(out_scene / "camA"),
            "--pred-cross-dir", str(out_scene / "camB"),
            "--pred-orbit-dir", str(out_scene / "orbit"),
            "--gt-same-dir", str(bench_clip / "gt/camA"),
            "--gt-cross-dir", str(bench_clip / "gt/camB"),
            "--mask-same-dir", str(bench_clip / "eval_masks/camA"),
            "--mask-cross-dir", str(bench_clip / "eval_masks/camB"),
            "--mask-orbit-dir", str(clip_dir / "liverefiner_conditions/orbit/mask"),
            "--ref-i0", str(bench_clip / "ref_camA_f0.png"),
            "--out-json", str(eval_json),
            "--label", f"CrowdGaussian_{scene}",
        ]
        subprocess.run(cmd, check=True)
        all_metrics[scene] = json.loads(eval_json.read_text())

        # Generate 3x9 diagnostic panels
        subprocess.run([
            "/root/miniconda3/envs/lhmpp/bin/python", "-u", str(WORK / "src/eval/make_diagnostic_panels.py"),
            "--clip-dir", str(clip_dir),
            "--bench-clip", str(bench_clip),
            "--refined-same-dir", str(out_scene / "camA"),
            "--refined-cross-dir", str(out_scene / "camB"),
            "--refined-orbit-dir", str(out_scene / "orbit"),
            "--out-dir", str(exp_dir / "panels" / scene),
            "--scene-name", f"CrowdGaussian (CVPR'26) | {scene}",
        ], check=True)

    (exp_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2))
    lines = ["# Stage 2A: CrowdGaussian (CVPR 2026) Unified Evaluation\n",
             "| Scene | Same FG-PSNR↑ | Same DINO-I↑ | Same E_warp↓ | Cross FG-PSNR↑ | Cross DINO-I↑ | Cross CLIP-I↑ | Orbit DINO-I↑ |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for sc, m in all_metrics.items():
        s, c, o = m.get("same_view", {}), m.get("cross_view", {}), m.get("orbit", {})
        lines.append(f"| {sc} | {s.get('fg_psnr',0):.2f} | {s.get('dino_i',0):.4f} | {s.get('e_warp',0):.2f} | "
                     f"{c.get('fg_psnr',0):.2f} | {c.get('dino_i',0):.4f} | {c.get('clip_i',0):.4f} | {o.get('dino_i',0):.4f} |")
    (exp_dir / "metrics.md").write_text("\n".join(lines) + "\n")
    (exp_dir / "status.json").write_text(json.dumps({"state": "done", "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    print(f"[Stage 2A DONE] {exp_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
