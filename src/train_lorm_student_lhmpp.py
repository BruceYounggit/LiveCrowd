#!/usr/bin/env python3
"""LORM real-multi-view adaptation on LHMPP-700M-PixelShuffle."""
import argparse
import glob
import json
import os
import random
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

WORK = Path("/mnt/d/yunfei/LiveCrowd")
OUT = WORK / "outputs/01_hugging_clip0"
LHMPP = Path("/mnt/d/yunfei/dygsa/LHM-plusplus")
DCR = Path("/mnt/d/yunfei/dygsa/DCR/crowdgaussian")
LHM_CKPT = LHMPP / "pretrained_models/models/Damo_XR_Lab--LHMPP-700M-PixelShuffle/snapshots/master"

os.chdir(LHMPP)
sys.path.insert(0, str(LHMPP))
sys.path.insert(0, str(DCR))

import torch._dynamo

torch._dynamo.config.disable = True
torch._dynamo.config.suppress_errors = True
torch.set_float32_matmul_precision("high")

from crowdgaussian.datasets.smplx189 import dataset_hands_to_lhm_flat_true, decode_smplx189
from crowdgaussian.stage1.lora import LoRALinear, lora_disabled
from crowdgaussian.utils import geometry


class SubjectRecord(dict):
    @property
    def key(self):
        return self["key"]


def dense_point_indices(original_points, train_points):
    body_count = original_points * 3 // 4
    generator = torch.Generator().manual_seed(0)
    return torch.cat([
        torch.randperm(body_count, generator=generator)[:int(train_points) * 3 // 4],
        body_count + torch.randperm(original_points - body_count, generator=generator)[:int(train_points) // 4],
    ])


def ensure_dense_point_cache(original_points, train_points):
    cache = LHMPP / f"pretrained_models/dense_sample_points/1_{train_points}.ply"
    if cache.exists():
        return
    from pytorch3d.io import load_ply, save_ply
    source = LHMPP / f"pretrained_models/dense_sample_points/1_{original_points}.ply"
    points, _ = load_ply(str(source))
    save_ply(str(cache), points[dense_point_indices(original_points, train_points)],
             faces=torch.empty((0, 3), dtype=torch.int64))


def build_lhmpp_model(device, train_points=40000):
    from accelerate import Accelerator
    from core.models import model_dict
    from safetensors.torch import load_file

    Accelerator()
    config = json.loads((LHM_CKPT / "config.json").read_text())
    original_points = int(config.get("dense_sample_pts", 160000))
    if int(train_points) != original_points:
        ensure_dense_point_cache(original_points, train_points)
    config["dense_sample_pts"] = int(train_points)
    model = model_dict["human_lrm_a4o"](**config)
    state = load_file(str(LHM_CKPT / "model.safetensors"), device="cpu")
    if int(train_points) != original_points:
        indices = dense_point_indices(original_points, train_points)
        prefix = "renderer.smplx_model."
        for key, value in list(state.items()):
            if key.startswith(prefix) and value.ndim > 0 and value.shape[0] == original_points:
                state[key] = value[indices]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not key.startswith("id_face_net.")
                         and not key.startswith("neural_renderer.appearance_adapter.") for key in missing):
        raise RuntimeError(f"unexpected={unexpected[:20]} missing={missing[:20]}")
    if missing:
        print(f"[lhmpp] auxiliary face weights loaded by constructor: {len(missing)}", flush=True)
    model.to(device)
    model.eval()
    model.use_pred_shape_for_render = False
    return model


def replace_linear(model, name, module, rank, alpha, injected):
    lora = LoRALinear(module.in_features, module.out_features, rank, alpha,
                      bias=module.bias is not None).to(module.weight.device, module.weight.dtype)
    with torch.no_grad():
        lora.weight.copy_(module.weight)
        if module.bias is not None:
            lora.bias.copy_(module.bias)
    parent_path, leaf = name.rsplit(".", 1)
    setattr(model.get_submodule(parent_path), leaf, lora)
    injected[name] = lora


class LoRAConv2d(torch.nn.Module):
    def __init__(self, module, rank, alpha):
        super().__init__()
        self.weight = torch.nn.Parameter(module.weight.detach().clone(), requires_grad=False)
        self.bias = torch.nn.Parameter(module.bias.detach().clone(), requires_grad=False) if module.bias is not None else None
        self.stride, self.padding, self.dilation = module.stride, module.padding, module.dilation
        self.groups = module.groups
        self.scaling = alpha / rank
        self.lora_scale = 1.0
        self.lora_A = torch.nn.Parameter(torch.zeros(rank, module.in_channels, 1, 1, device=module.weight.device, dtype=module.weight.dtype))
        self.lora_B = torch.nn.Parameter(torch.zeros(module.out_channels, rank, *module.kernel_size, device=module.weight.device, dtype=module.weight.dtype))
        torch.nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        torch.nn.init.zeros_(self.lora_B)

    def forward(self, x):
        base = F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        if self.lora_scale == 0.0:
            return base
        update = F.conv2d(F.conv2d(x, self.lora_A), self.lora_B, stride=self.stride,
                          padding=self.padding, dilation=self.dilation)
        return base + self.scaling * self.lora_scale * update


class GaussianColorLoRA(torch.nn.Module):
    def __init__(self, rank=8):
        super().__init__()
        self.lora_A = torch.nn.Parameter(torch.randn(rank, 7) * 0.02)
        self.lora_B = torch.nn.Parameter(torch.zeros(3, rank))
        self.scaling = 1.0

    def forward(self, base_rgb, projected_rgb, confidence):
        inputs = torch.cat([base_rgb, projected_rgb, confidence], dim=-1)
        residual = F.linear(F.linear(inputs, self.lora_A), self.lora_B)
        return torch.where(confidence > 0.5, (projected_rgb + 0.25 * torch.tanh(residual)).clamp(0, 1), base_rgb)


class VisibleRenderFusionLoRA(torch.nn.Module):
    def __init__(self, rank=8):
        super().__init__()
        self.lora_A = torch.nn.Parameter(torch.randn(rank, 7) * 0.02)
        self.lora_B = torch.nn.Parameter(torch.zeros(3, rank))
        self.scaling = 1.0
        self.lora_scale = 1.0

    def forward(self, neural_rgb, gaussian_rgb, gaussian_mask):
        if gaussian_rgb.ndim == 4:
            gaussian_rgb = gaussian_rgb.unsqueeze(1)
        while gaussian_mask.ndim < 5:
            gaussian_mask = gaussian_mask.unsqueeze(1)
        batch, views = neural_rgb.shape[:2]
        if tuple(gaussian_mask.shape) != (batch, views, 1, *neural_rgb.shape[-2:]):
            raise ValueError(f"gaussian_mask shape {tuple(gaussian_mask.shape)} does not match neural RGB")
        inputs = torch.cat([neural_rgb, gaussian_rgb, gaussian_mask], dim=2)
        inputs = inputs.reshape(batch * views, *inputs.shape[2:])
        if self.lora_scale == 0.0:
            return neural_rgb
        residual = F.conv2d(F.conv2d(inputs, self.lora_A[:, :, None, None]), self.lora_B[:, :, None, None])
        residual = residual.reshape(batch, views, 3, *residual.shape[-2:])
        gate = gaussian_mask.clamp(0, 1)
        return neural_rgb + gate * (0.1 * self.scaling * self.lora_scale * torch.tanh(residual))


def inject_lhmpp_lora(model, rank=16, neural_rank=8, appearance_only=False, conv_rank=0):
    injected = {}
    for name, module in list(model.named_modules()):
        if not isinstance(module, torch.nn.Linear):
            continue
        if appearance_only and not (name == "renderer.gs_net.out_layers.shs"
                                     or name.startswith("neural_renderer.")):
            continue
        target_rank = None
        if name.startswith("transformer.point_backbone.") and (name.endswith(".attn.qkv") or name.endswith(".attn.proj")):
            target_rank = rank
        elif name.startswith("transformer.image_backbone.") and (name.endswith(".attn.qkv") or name.endswith(".attn.proj")):
            target_rank = neural_rank
        elif name.startswith("transformer.pi_transformer_enc.") and name.rsplit(".", 1)[-1] in ("to_q", "to_k", "to_v", "to_out.0"):
            target_rank = rank
        elif name == "renderer.gs_net.out_layers.shs":
            target_rank = rank
        elif name.startswith("renderer.mlp_net."):
            target_rank = rank
        elif name.startswith("neural_renderer."):
            target_rank = neural_rank
        if target_rank is not None:
            replace_linear(model, name, module, target_rank, target_rank, injected)
    if conv_rank > 0:
        for name, module in list(model.named_modules()):
            if (name.startswith("neural_renderer.") and not name.startswith("neural_renderer.appearance_adapter.")
                    and isinstance(module, torch.nn.Conv2d) and module.groups == 1):
                lora = LoRAConv2d(module, conv_rank, conv_rank)
                parent_path, leaf = name.rsplit(".", 1)
                setattr(model.get_submodule(parent_path), leaf, lora)
                injected[name] = lora
    if not injected:
        raise RuntimeError("no LHM++ LoRA targets found")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for module in injected.values():
        module.lora_A.requires_grad_(True)
        module.lora_B.requires_grad_(True)
    return injected


def estimate_flat_occlusion(image):
    border = np.concatenate([image[:20].reshape(-1, 3), image[-20:].reshape(-1, 3),
                             image[:, :20].reshape(-1, 3), image[:, -20:].reshape(-1, 3)])
    background = np.median(border, axis=0)
    foreground = np.linalg.norm(image.astype(np.float32) - background, axis=2) > 42
    count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8), 8)
    if count <= 1:
        return np.zeros(image.shape[:2], dtype=bool)
    foreground = labels == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    quantized = image // 12
    codes = (quantized[:, :, 0].astype(np.int32)
             + 256 * quantized[:, :, 1].astype(np.int32)
             + 65536 * quantized[:, :, 2].astype(np.int32))
    values, counts = np.unique(codes[foreground], return_counts=True)
    detected = np.zeros(image.shape[:2], dtype=np.uint8)
    for value, frequency in zip(values, counts):
        channels = (int(value) % 256, (int(value) // 256) % 256, int(value) // 65536)
        if frequency < 0.025 * foreground.sum() or min(channels) >= 20:
            continue
        component_count, components, component_stats, _ = cv2.connectedComponentsWithStats(
            ((codes == value) & foreground).astype(np.uint8), 8)
        for component in range(1, component_count):
            if component_stats[component, cv2.CC_STAT_AREA] >= 0.01 * foreground.sum():
                detected[components == component] = 1
    detected = cv2.morphologyEx(detected, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    detected = cv2.dilate(detected, np.ones((9, 9), np.uint8))
    return (detected > 0) & foreground


def build_batch(record, run_dir, device, source_size=512, render_scale=0.5, view_indices=None,
                recolor_seed=None, neutralize_occlusion=False, inpaint_occlusion=False,
                white_occlusion=False, block_occlusion_seed=None, load_gt=True):
    source = Path(record["source"])
    source_bgr = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if source_bgr is None:
        raise FileNotFoundError(source)
    npy_path = source.parent.parent / "param" / f"{source.stem}.npy"
    params = np.load(npy_path, allow_pickle=True).item()  # Trusted local HuGe100K 0-D object dict.
    decoded = {key: value.to(device) for key, value in decode_smplx189(params["smpl_params"]).items()}
    decoded_1v = {key: value for key, value in dataset_hands_to_lhm_flat_true(decoded).items()}
    mask = cv2.imread(str(run_dir / record["target_mask"]), cv2.IMREAD_GRAYSCALE)
    occlusion_mask = cv2.imread(str(run_dir / record["occlusion_mask"]), cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(mask > 0)
    if block_occlusion_seed is not None and block_occlusion_seed % 3 == 0:
        rng = np.random.default_rng(int(block_occlusion_seed) + int(record["index"]))
        desired = float(rng.uniform(0.2, 0.7))
        person_area = max(int((mask > 0).sum()), 1)
        best_mask, best_score = None, float("inf")
        for _ in range(40):
            candidate = np.zeros_like(mask)
            for _ in range(int(rng.integers(1, 4))):
                center_x = int(rng.integers(max(0, xs.min()), min(mask.shape[1], xs.max() + 1)))
                center_y = int(rng.integers(max(0, ys.min()), min(mask.shape[0], ys.max() + 1)))
                axis_x = int(rng.integers(max(12, mask.shape[1] // 12), max(16, mask.shape[1] // 3)))
                axis_y = int(rng.integers(max(16, mask.shape[0] // 12), max(20, mask.shape[0] // 3)))
                if rng.random() < 0.5:
                    cv2.rectangle(candidate, (center_x - axis_x, center_y - axis_y),
                                  (center_x + axis_x, center_y + axis_y), 255, -1)
                else:
                    cv2.ellipse(candidate, (center_x, center_y), (axis_x, axis_y), 0, 0, 360, 255, -1)
            ratio = float(np.logical_and(candidate > 0, mask > 0).sum() / person_area)
            score = abs(ratio - desired)
            if score < best_score:
                best_mask, best_score = candidate, score
        occlusion_mask = best_mask
    effective_occlusion_ratio = float(np.logical_and(occlusion_mask > 0, mask > 0).sum() / max((mask > 0).sum(), 1))
    input_w = max(14, int(round(source_size / 14)) * 14)
    input_h = max(14, int(round(source_size * 5.0 / 3 / 14)) * 14)

    def crop_pad(array, fill):
        ys, xs = np.where(mask > 0)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        array = array[y0:y1, x0:x1]
        h, w = array.shape[:2]
        if h / w < 5.0 / 3:
            target_h = max(h, int(round(w * 5.0 / 3)))
            top = (target_h - h) // 2
            return np.pad(array, ((top, target_h - h - top), (0, 0)) + ((0, 0),) * (array.ndim - 2), constant_values=fill)
        target_w = max(w, int(round(h * 3.0 / 5)))
        left = (target_w - w) // 2
        return np.pad(array, ((0, 0), (left, target_w - w - left)) + ((0, 0),) * (array.ndim - 2), constant_values=fill)

    def prep(path, recolor=False):
        rgb = path.copy() if isinstance(path, np.ndarray) else cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        if recolor:
            rng = np.random.default_rng(int(recolor_seed))
            count, labels = cv2.connectedComponents((occlusion_mask > 0).astype(np.uint8), 8)
            for label in range(1, count):
                rgb[labels == label] = rng.integers(0, 256, size=3).astype(np.uint8)
        rgb = crop_pad(rgb, 255)
        person_mask = crop_pad(mask, 0)
        rgb = rgb.astype(np.float32) / 255.0
        keep = (person_mask > 127).astype(np.float32)[..., None]
        rgb = rgb * keep + (1.0 - keep)
        input_w = max(14, int(round(source_size / 14)) * 14)
        input_h = max(14, int(round(source_size * 5.0 / 3 / 14)) * 14)
        rgb = cv2.resize(rgb, (input_w, input_h), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(rgb).float().permute(2, 0, 1)[None, None].to(device)

    clean_image = prep(run_dir / record["clean"])
    occluded_source = cv2.cvtColor(cv2.imread(str(run_dir / record["occluded"])), cv2.COLOR_BGR2RGB)
    detected_occlusion = None
    if neutralize_occlusion or inpaint_occlusion:
        detected_occlusion = estimate_flat_occlusion(occluded_source)
        occluded_source = occluded_source.copy()
        if inpaint_occlusion:
            bgr = cv2.cvtColor(occluded_source, cv2.COLOR_RGB2BGR)
            bgr = cv2.inpaint(bgr, detected_occlusion.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA)
            occluded_source = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            occluded_source[detected_occlusion] = 128
    if white_occlusion:
        occluded_source[occlusion_mask > 0] = 255
    occluded_image = prep(occluded_source, recolor=recolor_seed is not None and not white_occlusion)
    aligned_occlusion = crop_pad(occlusion_mask, 0)
    aligned_occlusion = cv2.resize(aligned_occlusion, (input_w, input_h), interpolation=cv2.INTER_NEAREST)
    occlusion_mask_tensor = torch.from_numpy((aligned_occlusion > 0).astype(np.float32))[None, None, None].to(device)
    visible = ((mask > 0) & (occlusion_mask == 0)).astype(np.float32)
    appearance = np.concatenate([
        occluded_source.astype(np.float32) / 255.0 * visible[..., None],
        visible[..., None],
    ], axis=2)
    appearance = crop_pad(appearance, 0.0)
    appearance = cv2.resize(appearance, (input_w, input_h), interpolation=cv2.INTER_AREA)
    appearance_map = torch.from_numpy(appearance).float().permute(2, 0, 1)[None, None].to(device)
    aligned_person = cv2.resize(crop_pad(mask, 0), (input_w, input_h), interpolation=cv2.INTER_NEAREST)
    person_mask_tensor = torch.from_numpy((aligned_person > 0).astype(np.float32))[None, None].to(device)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    cropped_h, cropped_w = y1 - y0, x1 - x0
    if cropped_h / cropped_w < 5.0 / 3:
        canvas_h = max(cropped_h, int(round(cropped_w * 5.0 / 3)))
        canvas_w = cropped_w
        pad_top = (canvas_h - cropped_h) // 2
        pad_left = 0
    else:
        canvas_w = max(cropped_w, int(round(cropped_h * 3.0 / 5)))
        canvas_h = cropped_h
        pad_top = 0
        pad_left = (canvas_w - cropped_w) // 2
    original_h, original_w = source_bgr.shape[:2]
    fit_h = 480
    fit_scale = fit_h / original_h
    fit_w = max(1, int(round(original_w * fit_scale)))
    fit_x, fit_y = (840 - fit_w) // 2, 12
    source_c2ws, source_intrs, _ = geometry.hugetc_pose_to_render_cameras([params["poses"][19]], device=device)
    source_intrs = source_intrs.clone()
    scale_x = (fit_w / original_w) * (input_w / canvas_w)
    scale_y = (fit_h / original_h) * (input_h / canvas_h)
    source_intrs[..., 0, 0] *= scale_x
    source_intrs[..., 1, 1] *= scale_y
    source_intrs[..., 0, 2] = (source_intrs[..., 0, 2] * (fit_w / original_w) + fit_x - x0 + pad_left) * (input_w / canvas_w)
    source_intrs[..., 1, 2] = (source_intrs[..., 1, 2] * (fit_h / original_h) + fit_y - y0 + pad_top) * (input_h / canvas_h)
    zero = lambda *shape: torch.zeros(1, 1, *shape, device=device)
    recon = {
        "betas": decoded["betas"].reshape(1, 10),
        "root_pose": zero(3), "body_pose": zero(21, 3), "jaw_pose": zero(3),
        "leye_pose": zero(3), "reye_pose": zero(3), "lhand_pose": zero(15, 3),
        "rhand_pose": zero(15, 3), "expr": zero(100), "trans": zero(3),
    }
    if view_indices is None:
        view_indices = record["target_view_indices"]
    selected_poses = [params["poses"][index] for index in view_indices]
    c2ws, intrs, cam_meta = geometry.hugetc_pose_to_render_cameras(selected_poses, device=device)
    intrs = intrs.clone()
    intrs[..., 0, 0] *= render_scale
    intrs[..., 1, 1] *= render_scale
    intrs[..., 0, 2] *= render_scale
    intrs[..., 1, 2] *= render_scale
    base_h, base_w = int(intrs[0, 0, 1, 2] * 2), int(intrs[0, 0, 0, 2] * 2)
    render_h = max(14, round(base_h / 14) * 14)
    render_w = max(14, round(base_w / 14) * 14)
    intrs[..., 0, 2] += (render_w - base_w) / 2
    intrs[..., 1, 2] += (render_h - base_h) / 2
    gt_views = None
    if load_gt:
        gt_frames = []
        for view in view_indices:
            relative = f"multiview/{record['index']:06d}/view_{view:02d}.jpg"
            bgr = cv2.imread(str(run_dir / relative))
            if bgr is None:
                raise FileNotFoundError(run_dir / relative)
            gt_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        gt_views = torch.from_numpy(np.stack(gt_frames).astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
        gt_views = F.interpolate(gt_views, size=(render_h, render_w), mode="bilinear", align_corners=False)
    return {
        "record": record, "clean_image": clean_image, "occluded_image": occluded_image,
        "occlusion_mask": occlusion_mask_tensor, "appearance_map": appearance_map,
        "person_mask": person_mask_tensor, "source_c2ws": source_c2ws, "source_intrs": source_intrs,
        "recon": recon, "decoded_1v": decoded_1v, "c2ws": c2ws, "intrs": intrs,
        "bg": torch.ones(1, len(view_indices), 3, device=device), "gt": gt_views,
        "render_h": render_h, "render_w": render_w, "view_indices": list(view_indices),
        "detected_occlusion_ratio": float(detected_occlusion.mean()) if detected_occlusion is not None else None,
        "effective_occlusion_ratio": effective_occlusion_ratio,
        "cam_meta": cam_meta,
    }


def project_visible_gaussians(model, batch, gs_attrs, query_points, transform, color_lora, audit_path=None):
    source_smpl = dict(batch["decoded_1v"])
    while transform.ndim > 4:
        transform = transform[0]
    if transform.ndim == 4 and transform.shape[0] == 1:
        transform = transform[0]
    source_smpl["transform_mat_neutral_pose"] = transform
    for key in geometry.PER_VIEW_SMPLX_KEYS:
        source_smpl[key] = source_smpl[key][0]
    source_models, _ = model.renderer.animate_gs_model(
        gs_attrs[0], query_points["neutral_coords"][0], source_smpl,
        mesh_meta=query_points["mesh_meta"],
    )
    posed_xyz = source_models[0].xyz
    w2c = torch.linalg.inv(batch["source_c2ws"][0, 0])
    camera_xyz = posed_xyz @ w2c[:3, :3].T + w2c[:3, 3]
    intrinsic = batch["source_intrs"][0, 0]
    height, width = batch["appearance_map"].shape[-2:]
    projected_u = intrinsic[0, 0] * camera_xyz[:, 0] / camera_xyz[:, 2].clamp_min(1e-6) + intrinsic[0, 2]
    projected_v = intrinsic[1, 1] * camera_xyz[:, 1] / camera_xyz[:, 2].clamp_min(1e-6) + intrinsic[1, 2]
    depth_valid = camera_xyz[:, 2] > 0.2
    if depth_valid.any():
        low_u, high_u = torch.quantile(projected_u[depth_valid], torch.tensor([0.005, 0.995], device=posed_xyz.device))
        low_v, high_v = torch.quantile(projected_v[depth_valid], torch.tensor([0.005, 0.995], device=posed_xyz.device))
        mask_y, mask_x = torch.where(batch["person_mask"][0, 0] > 0)
        target_low_u, target_high_u = float(mask_x.min()), float(mask_x.max())
        target_low_v, target_high_v = float(mask_y.min()), float(mask_y.max())
        scale_u = ((target_high_u - target_low_u) / (high_u - low_u).clamp_min(1e-6)).clamp(0.5, 2.0)
        scale_v = ((target_high_v - target_low_v) / (high_v - low_v).clamp_min(1e-6)).clamp(0.5, 2.0)
        center_u, center_v = (low_u + high_u) * 0.5, (low_v + high_v) * 0.5
        target_center_u = (target_low_u + target_high_u) * 0.5
        target_center_v = (target_low_v + target_high_v) * 0.5
        projected_u = target_center_u + (projected_u - center_u) * scale_u
        projected_v = target_center_v + (projected_v - center_v) * scale_v
    else:
        scale_u = scale_v = torch.ones((), device=posed_xyz.device)
    in_frame = ((camera_xyz[:, 2] > 0.2) & (projected_u >= 0) & (projected_u <= width - 1)
                & (projected_v >= 0) & (projected_v <= height - 1))
    grid = torch.stack([2 * projected_u / max(width - 1, 1) - 1,
                        2 * projected_v / max(height - 1, 1) - 1], dim=-1)[None, :, None]
    sampled = F.grid_sample(batch["appearance_map"][0, 0].unsqueeze(0), grid, mode="bilinear",
                            padding_mode="zeros", align_corners=True)[0, :, :, 0].T
    confidence = sampled[:, 3] * in_frame.to(sampled.dtype)
    visible = in_frame & (confidence > 0.5)
    base_rgb = gs_attrs[0].shs[:, 0]
    gs_attrs[0].shs = color_lora(base_rgb, sampled[:, :3], confidence[:, None])[:, None]
    stats = {
        "gaussians": int(posed_xyz.shape[0]),
        "in_frame_fraction": float(in_frame.float().mean()),
        "visible_fraction": float(visible.float().mean()),
        "mean_visible_confidence": float(confidence[visible].mean()) if visible.any() else 0.0,
        "source_bbox_scale_xy": [float(scale_u), float(scale_v)],
    }
    if in_frame.any():
        u = projected_u[in_frame]
        v = projected_v[in_frame]
        stats["projected_bbox_xyxy"] = [float(u.min()), float(v.min()), float(u.max()), float(v.max())]
        point_mask = torch.zeros((height, width), dtype=torch.uint8, device=posed_xyz.device)
        point_mask[v.round().long(), u.round().long()] = 1
        point_dilated = F.max_pool2d(point_mask[None, None].float(), 15, stride=1, padding=7)[0, 0] > 0
        person_dilated = F.max_pool2d(batch["person_mask"], 15, stride=1, padding=7)[0, 0] > 0
        intersection = (point_dilated & person_dilated).sum()
        union = (point_dilated | person_dilated).sum()
        stats["silhouette_iou_15px"] = float(intersection / union.clamp_min(1))
        if audit_path is not None:
            image = (batch["appearance_map"][0, 0, :3].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            overlay = image.copy()
            pixels = overlay[v.round().long().cpu().numpy(), u.round().long().cpu().numpy()]
            pixels[:] = (0, 255, 0)
            cv2.imwrite(str(audit_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    return stats


def forward_render(model, batch, occluded=True, adapters=True, grad=False, use_neural_mask=False,
                   mask_encoder_features=False, use_appearance_adapter=False,
                   use_visible_projection=False, visible_color_lora=None, visible_fusion_lora=None,
                   return_aux=False, projection_audit=None, output_renderer="neural",
                   use_pred_shape_for_render=False):
    image = batch["occluded_image"] if occluded else batch["clean_image"]
    infer_kwargs = {"ref_imgs_bool": torch.ones(1, 1, dtype=torch.bool, device=image.device)}
    if use_pred_shape_for_render:
        infer_kwargs.update(return_pred_shape=True, use_pred_shape_for_render=True)
    if occluded and mask_encoder_features:
        infer_kwargs["occlusion_mask"] = batch["occlusion_mask"]
    ctx = torch.enable_grad() if grad else torch.no_grad()
    adapter_ctx = nullcontext() if adapters else lora_disabled(model._livecrowd_injected)
    with ctx, adapter_ctx:
        outputs = model.infer_single_view.__wrapped__(
            model, image, None, None, batch["c2ws"], batch["intrs"], batch["bg"],
            batch["recon"], **infer_kwargs)
        gs_attrs, query_points, transform, latent, image_feats, motion_emb, pos_emb = outputs[:7]
        pred_shape = outputs[7] if use_pred_shape_for_render and len(outputs) > 7 else None
        projection_stats = None
        if occluded and adapters and use_visible_projection:
            projection_stats = project_visible_gaussians(
                model, batch, gs_attrs, query_points, transform, visible_color_lora,
                audit_path=projection_audit,
            )
        smplx = dict(batch["decoded_1v"])
        if pred_shape is not None:
            smplx["betas"] = model.smplx_params_with_pred_shape_betas(
                {"betas": smplx["betas"]}, pred_shape
            )["betas"]
        smplx["transform_mat_neutral_pose"] = transform
        smplx = geometry.broadcast_smplx_to_views(smplx, batch["c2ws"].shape[1])
        renders = []
        alphas = []
        for view in range(batch["c2ws"].shape[1]):
            single = model.renderer.get_single_view_smpl_data(smplx, view)
            render_results = model.renderer.forward_animate_gs(
                gs_attrs, query_points, single,
                batch["c2ws"][:, view:view + 1], batch["intrs"][:, view:view + 1],
                batch["render_h"], batch["render_w"], batch["bg"][:, view:view + 1],
                patch_size=1, features=latent)
            render_kwargs = {}
            if adapters and use_appearance_adapter:
                render_kwargs["appearance_map"] = batch["appearance_map"]
            if output_renderer == "gs":
                rgb = render_results["comp_rgb"].permute(0, 1, 3, 4, 2)
                neural_mask = render_results["comp_mask"].permute(0, 1, 3, 4, 2)
            else:
                rgb, neural_mask = model.neural_renderer(
                    image_feats, render_results["comp_features"], motion_emb,
                    batch["render_h"], batch["render_w"], pos_emb_list=pos_emb, **render_kwargs)
            if use_neural_mask:
                rgb = rgb * neural_mask + (1.0 - neural_mask)
            if occluded and adapters and use_visible_projection:
                fused = visible_fusion_lora(
                    rgb.permute(0, 1, 4, 2, 3), render_results["comp_rgb"], render_results["comp_mask"]
                )
                rgb = fused.permute(0, 1, 3, 4, 2)
            renders.append(rgb[0, 0].permute(2, 0, 1))
            alphas.append(neural_mask[0, 0, :, :, 0])
        rendered = torch.stack(renders)
        if return_aux:
            return rendered, torch.stack(alphas), projection_stats
        return rendered


def rgb_loss(pred, target, perceptual_model=None, lpips_weight=0.0):
    foreground = (target.mean(1, keepdim=True) < 0.98).float()
    weights = F.max_pool2d(foreground, kernel_size=7, stride=1, padding=3)
    weights = weights / weights.sum().clamp_min(1.0)
    error = (pred.clamp(0, 1) - target).square()
    mse = (error * weights).sum()
    color = ((pred.clamp(0, 1) - target).abs() * weights).sum()
    try:
        from kornia.losses import ssim_loss
        ssim = ssim_loss(pred.clamp(0, 1), target, window_size=11)
    except Exception:
        ssim = mse
    loss = mse + 0.1 * color + ssim
    perceptual_value = torch.zeros((), device=pred.device)
    if perceptual_model is not None and lpips_weight > 0:
        perceptual_value = perceptual_model(pred.clamp(0, 1) * 2 - 1, target * 2 - 1).mean()
        loss = loss + lpips_weight * perceptual_value
    return loss, {"mse": float(mse.detach()), "color_l1": float(color.detach()),
                  "ssim": float(ssim.detach()), "lpips": float(perceptual_value.detach())}


def distillation_loss(student_rgb, student_alpha, teacher_rgb, teacher_alpha, perceptual_model=None,
                      lpips_weight=0.0, alpha_weight=0.5):
    loss, parts = rgb_loss(student_rgb, teacher_rgb, perceptual_model, lpips_weight)
    alpha_l1 = F.l1_loss(student_alpha.clamp(0, 1), teacher_alpha.clamp(0, 1))
    alpha_bce = F.binary_cross_entropy(student_alpha.clamp(1e-6, 1 - 1e-6), teacher_alpha.clamp(0, 1))
    loss = loss + alpha_weight * alpha_l1 + 0.1 * alpha_weight * alpha_bce
    parts.update({"alpha_l1": float(alpha_l1.detach()), "alpha_bce": float(alpha_bce.detach())})
    return loss, parts


def tensor_image(tensor):
    return (tensor.permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


def delivery_panel(batch, base, student, per_view, path, teacher=None):
    tile_w = 192
    tile_h = round(tile_w * batch["render_h"] / batch["render_w"])
    label_h, pad = 24, 3
    if teacher is None:
        columns = ("Input I_occ", "Base neural", "LORM neural", "GT")
        tensors = (batch["occluded_image"][0, 0][None].expand(base.shape[0], -1, -1, -1), base, student, batch["gt"])
        metric_names = {1: "base_occluded", 2: "student_occluded"}
    else:
        columns = ("Input I_occ", "Teacher clean", "Base neural", "LORM neural", "GT")
        tensors = (batch["occluded_image"][0, 0][None].expand(base.shape[0], -1, -1, -1), teacher, base, student, batch["gt"])
        metric_names = {1: "teacher_clean", 2: "base_occluded", 3: "student_occluded"}
    canvas = np.full((2 * (tile_h + label_h + pad) + pad, len(columns) * (tile_w + pad) + pad, 3), 24, np.uint8)
    for view in range(2):
        for col, (label, tensor) in enumerate(zip(columns, tensors)):
            image = tensor_image(tensor[view])[:, :, ::-1]
            scale = min(tile_w / image.shape[1], tile_h / image.shape[0])
            resized = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)),
                                 interpolation=cv2.INTER_AREA)
            fitted = np.full((tile_h, tile_w, 3), 255, np.uint8)
            top, left = (tile_h - resized.shape[0]) // 2, (tile_w - resized.shape[1]) // 2
            fitted[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
            image = fitted
            x, y = pad + col * (tile_w + pad), pad + view * (tile_h + label_h + pad)
            cv2.rectangle(canvas, (x, y), (x + tile_w, y + label_h), (42, 42, 42), -1)
            cv2.putText(canvas, f"{batch['view_indices'][view]} | {label}", (x + 4, y + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            canvas[y + label_h:y + label_h + tile_h, x:x + tile_w] = image
            if col in metric_names:
                metric = per_view[view][metric_names[col]]
                cv2.putText(canvas, f"PSNR {metric['foreground_psnr_db']:.2f}  SSIM {metric['foreground_ssim']:.3f}  "
                                    f"LPIPS {metric['lpips']:.3f}",
                            (x + 4, y + label_h + tile_h - 6), cv2.FONT_HERSHEY_SIMPLEX,
                            0.32, (80, 255, 160), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])


def validation_panel(model, batch, path, renders=None, use_neural_mask=False, mask_encoder_features=False,
                     use_appearance_adapter=False, use_visible_projection=False, visible_color_lora=None,
                     visible_fusion_lora=None):
    if renders is None:
        teacher = forward_render(model, batch, occluded=False, adapters=False, use_neural_mask=use_neural_mask)
        base = forward_render(model, batch, occluded=True, adapters=False, use_neural_mask=use_neural_mask)
        student = forward_render(model, batch, occluded=True, adapters=True, use_neural_mask=use_neural_mask,
                                 mask_encoder_features=mask_encoder_features,
                                 use_appearance_adapter=use_appearance_adapter,
                                 use_visible_projection=use_visible_projection,
                                 visible_color_lora=visible_color_lora,
                                 visible_fusion_lora=visible_fusion_lora)
    else:
        teacher, base, student = renders
    target = batch["gt"]
    view_ids = list(np.linspace(0, batch["c2ws"].shape[1] - 1, min(4, batch["c2ws"].shape[1])).astype(int))
    tile_w = 192
    tile_h = round(tile_w * batch["render_h"] / batch["render_w"])
    label_h, pad = 22, 3
    rows = (("GT", target), ("Input I_occ", batch["occluded_image"][0, 0][None].expand(target.shape[0], -1, -1, -1)),
            ("Teacher clean", teacher), ("Base I_occ", base), ("Student I_occ", student))
    canvas = np.full((len(rows) * (tile_h + label_h + pad) + pad, len(view_ids) * (tile_w + pad) + pad, 3), 25, np.uint8)
    metrics = {}
    for column, view in enumerate(view_ids):
        x = pad + column * (tile_w + pad)
        for row, (label, tensor) in enumerate(rows):
            image = cv2.resize(tensor_image(tensor[view])[:, :, ::-1], (tile_w, tile_h))
            y = pad + row * (tile_h + label_h + pad)
            cv2.rectangle(canvas, (x, y), (x + tile_w, y + label_h), (45, 45, 45), -1)
            cv2.putText(canvas, f"{label} | v{batch['view_indices'][view]}", (x + 3, y + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
            canvas[y + label_h:y + label_h + tile_h, x:x + tile_w] = image
        foreground = target[view].mean(0) < 0.98
        if foreground.any():
            metrics[str(view)] = {}
            for name, render in (("teacher_clean", teacher), ("base_occluded", base), ("student_occluded", student)):
                metrics[str(view)][name] = float(10 * torch.log10(1 / ((render[view][:, foreground] - target[view][:, foreground]) ** 2).mean().clamp_min(1e-8)))
    cv2.imwrite(str(path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 94])
    return metrics


def save_checkpoint(path, step, injected, optimizer, metadata=None, scheduler=None, appearance_adapter=None,
                    visible_color_lora=None, visible_fusion_lora=None):
    payload = {"step": step, "lora": {name: {"A": module.lora_A.detach().cpu(),
                                               "B": module.lora_B.detach().cpu()}
                                       for name, module in injected.items()},
               "optimizer": optimizer.state_dict(), "metadata": metadata or {},
               "scheduler": scheduler.state_dict() if scheduler is not None else None,
               "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                       "python": random.getstate()}}
    if appearance_adapter is not None:
        payload["appearance_adapter"] = {key: value.detach().cpu() for key, value in appearance_adapter.state_dict().items()}
    if visible_color_lora is not None:
        payload["visible_color_lora"] = {key: value.detach().cpu() for key, value in visible_color_lora.state_dict().items()}
    if visible_fusion_lora is not None:
        payload["visible_fusion_lora"] = {key: value.detach().cpu() for key, value in visible_fusion_lora.state_dict().items()}
    tmp = str(path) + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_lora(path, injected, allow_new_adapters=False):
    checkpoint = Path(path)
    if not checkpoint.is_absolute():
        checkpoint = WORK / checkpoint
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)  # Trusted local checkpoint.
    missing = set(injected) - set(payload["lora"])
    if missing and not allow_new_adapters:
        raise RuntimeError(f"checkpoint missing {len(missing)} adapters: {sorted(missing)[:10]}")
    for name, module in injected.items():
        if name not in payload["lora"]:
            continue
        for key in ("A", "B"):
            source = payload["lora"][name][key]
            target = getattr(module, f"lora_{key}")
            if source.shape == target.shape:
                target.data.copy_(source.to(target.device, target.dtype))
            elif key == "A" and source.shape[0] < target.shape[0] and source.shape[1:] == target.shape[1:]:
                target.data.zero_()
                target.data[:source.shape[0]].copy_(source.to(target.device, target.dtype))
            elif key == "B" and source.shape[1] < target.shape[1] and source.shape[:1] == target.shape[:1]:
                target.data.zero_()
                target.data[:, :source.shape[1]].copy_(source.to(target.device, target.dtype))
            else:
                raise RuntimeError(f"incompatible adapter {name} {key}: {source.shape} -> {target.shape}")
    return payload


def render_metrics(pred, target, foreground_mask=None):
    foreground = target.mean(0) < 0.98 if foreground_mask is None else foreground_mask.bool()
    height, width = foreground.shape
    torso = torch.zeros_like(foreground)
    torso[round(height * 0.22):round(height * 0.72), round(width * 0.25):round(width * 0.75)] = True
    torso &= foreground
    result = {}
    try:
        from kornia.losses import ssim_loss
        ssim_map = 1.0 - ssim_loss(pred.clamp(0, 1)[None], target[None], window_size=11, reduction="none")
    except Exception:
        ssim_map = torch.zeros_like(foreground[None], dtype=pred.dtype)
    for name, mask in (("foreground", foreground), ("torso", torso)):
        if mask.any():
            error = (pred[:, mask] - target[:, mask]).square().mean()
            result[f"{name}_psnr_db"] = float(10 * torch.log10(1 / error.clamp_min(1e-8)))
            result[f"{name}_color_mae"] = float((pred[:, mask] - target[:, mask]).abs().mean())
            result[f"{name}_ssim"] = float(ssim_map[0, 0][mask].mean())
    return result


def evaluate_checkpoint(model, records, data_run, device, args, run_root, checkpoint_path):
    import lpips
    from transformers import CLIPModel, CLIPImageProcessor
    perceptual = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    clip_dir = glob.glob("/root/.cache/huggingface/hub/models--openai--clip-vit-large-patch14/snapshots/*")[0]
    clip = CLIPModel.from_pretrained(clip_dir).to(device).eval()
    processor = CLIPImageProcessor.from_pretrained(clip_dir)
    aggregate = []
    for index, record in enumerate(records):
        batch = build_batch(record, data_run, device, source_size=args.source_size,
                            render_scale=args.render_scale, neutralize_occlusion=args.neutralize_occlusion,
                            inpaint_occlusion=args.inpaint_occlusion,
                            white_occlusion=args.distill_teacher or args.white_occlusion)
        teacher = forward_render(model, batch, occluded=False, adapters=False, use_neural_mask=args.use_neural_mask)
        base = forward_render(model, batch, occluded=True, adapters=False, use_neural_mask=args.use_neural_mask)
        student = forward_render(model, batch, occluded=True, adapters=True, use_neural_mask=args.use_neural_mask,
                                 mask_encoder_features=args.mask_encoder_features,
                                 use_appearance_adapter=args.use_appearance_adapter,
                                 use_visible_projection=args.use_visible_projection,
                                 visible_color_lora=model.visible_color_lora,
                                 visible_fusion_lora=model.visible_fusion_lora)
        if args.student_base_blend > 0.0:
            student = base + args.student_base_blend * (student - base)
        per_view = []
        with torch.no_grad():
            for view in range(batch["gt"].shape[0]):
                metrics = {"view": batch["view_indices"][view]}
                for name, render in (("teacher_clean", teacher), ("base_occluded", base), ("student_occluded", student)):
                    metrics[name] = render_metrics(render[view], batch["gt"][view])
                    if index == 0 and int(batch["view_indices"][view]) == 19:
                        pred = render[view].clamp(0, 1)
                        target = batch["gt"][view]
                        fg_gt = target.mean(0) < 0.98
                        fg_pred = pred.mean(0) < 0.98
                        intersection = fg_gt & fg_pred
                        union = fg_gt | fg_pred
                        iou = intersection.sum().float() / union.sum().float().clamp_min(1)
                        full_psnr = 10 * torch.log10(
                            1.0 / (pred - target).square().mean().clamp_min(1e-8)
                        )
                        inter_psnr = 10 * torch.log10(
                            1.0 / (pred[:, intersection] - target[:, intersection]).square().mean().clamp_min(1e-8)
                        )
                        print(
                            f"[mask-diag] idx={record['index']} view=19 method={name} "
                            f"fg_ratio={fg_gt.float().mean():.3f} | mask_IoU={iou:.3f} | "
                            f"full_psnr={full_psnr:.2f} | fg_psnr={metrics[name]['foreground_psnr_db']:.2f} | "
                            f"torso_psnr={metrics[name]['torso_psnr_db']:.2f} | inter_psnr={inter_psnr:.2f}",
                            flush=True,
                        )
                        print(
                            f"[mask-diag] method={name} pred range=[{pred.min():.3f}, {pred.max():.3f}] | "
                            f"target range=[{target.min():.3f}, {target.max():.3f}]",
                            flush=True,
                        )
                target_image = tensor_image(batch["gt"][view])
                foreground = target_image.mean(2) < 250
                ys, xs = np.where(foreground)
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                crop_pair = []
                for tensor in (batch["gt"][view], teacher[view], base[view], student[view]):
                    image = tensor_image(tensor)[y0:y1, x0:x1]
                    crop_pair.append(cv2.resize(image, (192, 256), interpolation=cv2.INTER_AREA))
                lp_inputs = torch.from_numpy(np.stack(crop_pair).astype(np.float32) / 127.5 - 1).permute(0, 3, 1, 2).to(device)
                lp_values = perceptual(lp_inputs, lp_inputs[:1].expand(4, -1, -1, -1)).flatten().cpu().tolist()
                clip_inputs = processor(images=crop_pair, return_tensors="pt").pixel_values.to(device)
                clip_features = F.normalize(clip.get_image_features(pixel_values=clip_inputs), dim=-1)
                clip_values = (clip_features @ clip_features[0]).cpu().tolist()
                for offset, name in enumerate(("teacher_clean", "base_occluded", "student_occluded"), start=1):
                    metrics[name]["lpips"] = float(lp_values[offset])
                    metrics[name]["clip_i"] = float(clip_values[offset])
                per_view.append(metrics)
        panel_path = run_root / f"panel_delivery_sample{index:03d}_idx{record['index']:06d}.jpg"
        delivery_panel(batch, base, student, per_view, panel_path,
                       teacher=teacher if args.diagnostic_indices else None)
        validation_panel(model, batch, run_root / f"panel_audit_sample{index:03d}_idx{record['index']:06d}.jpg",
                         renders=(teacher, base, student),
                         use_neural_mask=args.use_neural_mask,
                         mask_encoder_features=args.mask_encoder_features,
                         use_appearance_adapter=args.use_appearance_adapter,
                         use_visible_projection=args.use_visible_projection,
                         visible_color_lora=model.visible_color_lora,
                         visible_fusion_lora=model.visible_fusion_lora)
        means = {}
        for name in ("teacher_clean", "base_occluded", "student_occluded"):
            means[name] = {key: float(np.mean([view[name][key] for view in per_view]))
                           for key in per_view[0][name]}
        result = {"index": record["index"], "occlusion_ratio": record["occlusion_ratio"],
                  "panel": str(panel_path), "means": means, "views": per_view}
        aggregate.append(result)
        json.dump(result, open(run_root / f"metrics_sample{index:03d}.json", "w"), indent=1)
        print(f"[lhmpp-eval] sample={index} idx={record['index']} occ={record['occlusion_ratio']:.3f} "
              f"base={means['base_occluded']['foreground_psnr_db']:.3f}dB "
              f"student={means['student_occluded']['foreground_psnr_db']:.3f}dB", flush=True)
    summary = {"checkpoint": str(checkpoint_path), "base_model": "LHMPP-700M-PixelShuffle",
               "inference_points": args.train_points, "samples": aggregate,
               "aggregate": {name: {key: float(np.mean([sample["means"][name][key] for sample in aggregate]))
                                    for key in aggregate[0]["means"][name]}
                             for name in aggregate[0]["means"]}}
    json.dump(summary, open(run_root / "evaluation.json", "w"), indent=1)
    json.dump({"status": "completed", "exit_code": 0, "base_model": "LHMPP-700M-PixelShuffle",
               "purpose": "LORM severe-occlusion held-out evaluation", "checkpoint": str(checkpoint_path),
               "inference_points": args.train_points, "sample_indices": [record["index"] for record in records],
               "aggregate": summary["aggregate"]}, open(run_root / "status.json", "w"), indent=1)
    print("saved", run_root, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="run_lhmpp_lorm_smoke")
    parser.add_argument("--data-run", default="run_m1a_data")
    parser.add_argument("--pool-size", type=int, default=1)
    parser.add_argument("--pool-offset", type=int, default=0)
    parser.add_argument("--severe-first", action="store_true")
    parser.add_argument("--severe-within-pool", action="store_true")
    parser.add_argument("--selection-group", choices=("severe", "extreme"))
    parser.add_argument("--diagnostic-indices", type=int, nargs="+", default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--min-occlusion", type=float, default=0.0)
    parser.add_argument("--max-occlusion", type=float, default=1.0)
    parser.add_argument("--recolor-occlusion", action="store_true")
    parser.add_argument("--neutralize-occlusion", action="store_true")
    parser.add_argument("--inpaint-occlusion", action="store_true")
    parser.add_argument("--white-occlusion", action="store_true")
    parser.add_argument("--block-occlusion", action="store_true")
    parser.add_argument("--use-neural-mask", action="store_true")
    parser.add_argument("--mask-encoder-features", action="store_true")
    parser.add_argument("--use-appearance-adapter", action="store_true")
    parser.add_argument("--use-visible-projection", action="store_true")
    parser.add_argument("--visible-rank", type=int, default=8)
    parser.add_argument("--distill-teacher", action="store_true")
    parser.add_argument("--alpha-loss-weight", type=float, default=0.5)
    parser.add_argument("--student-base-blend", type=float, default=0.0)
    parser.add_argument("--lpips-weight", type=float, default=0.0)
    parser.add_argument("--appearance-only", action="store_true")
    parser.add_argument("--conv-rank", type=int, default=0)
    parser.add_argument("--allow-new-adapters", action="store_true")
    parser.add_argument("--restart-step", action="store_true")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--n-views", type=int, default=2)
    parser.add_argument("--source-size", type=int, default=512)
    parser.add_argument("--train-points", type=int, default=40000)
    parser.add_argument("--render-scale", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--appearance-lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--neural-rank", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--device", default="0")
    parser.add_argument("--resume")
    args = parser.parse_args()
    if args.neutralize_occlusion and args.inpaint_occlusion:
        parser.error("--neutralize-occlusion and --inpaint-occlusion are mutually exclusive")
    if not 0.0 <= args.student_base_blend <= 1.0:
        parser.error("--student-base-blend must be in [0, 1]")
    if args.selection_group and (not args.eval_only or args.data_run != "run_m1a_fresh_eval128_data"):
        parser.error("--selection-group requires --eval-only with run_m1a_fresh_eval128_data")
    if args.diagnostic_indices and (not args.eval_only or args.data_run != "run_m1a_fresh_eval128_data"):
        parser.error("--diagnostic-indices requires --eval-only with run_m1a_fresh_eval128_data")
    if args.diagnostic_indices and args.selection_group:
        parser.error("--diagnostic-indices and --selection-group are mutually exclusive")
    if args.distill_teacher and (args.use_appearance_adapter or args.inpaint_occlusion):
        parser.error("--distill-teacher requires LoRA-only training without appearance adapter or 2D inpaint")
    if args.distill_teacher and not (0.2 <= args.min_occlusion <= args.max_occlusion <= 0.7):
        parser.error("--distill-teacher requires an occlusion range within [0.2, 0.7]")
    if args.distill_teacher and not args.block_occlusion:
        parser.error("--distill-teacher requires --block-occlusion to mix geometric and silhouette masks")
    if args.visible_rank < 1:
        parser.error("--visible-rank must be positive")

    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    data_run = OUT / "runs" / args.data_run
    all_records = [json.loads(line) for line in open(data_run / "manifest_multiview.jsonl")]
    if args.severe_first:
        all_records.sort(key=lambda record: float(record["occlusion_ratio"]), reverse=True)
    if args.severe_within_pool:
        candidates = [record for record in all_records[args.pool_offset:]
                      if args.min_occlusion <= float(record["occlusion_ratio"]) <= args.max_occlusion]
        candidates.sort(key=lambda record: float(record["occlusion_ratio"]), reverse=True)
        records = candidates[:args.pool_size]
    else:
        records = all_records[args.pool_offset:args.pool_offset + args.pool_size]
    if args.selection_group:
        selection = json.loads((OUT / "runs/final_audit_selection.json").read_text())[args.selection_group]
        by_index = {record["index"]: record for record in all_records}
        records = [by_index[record["index"]] for record in selection]
    if args.diagnostic_indices:
        by_index = {record["index"]: record for record in all_records}
        missing = sorted(set(args.diagnostic_indices) - set(by_index))
        if missing:
            parser.error(f"diagnostic indices not found: {missing}")
        records = [by_index[index] for index in args.diagnostic_indices]
    for record in records:
        record["key"] = Path(record["source"]).stem
    records = [SubjectRecord(record) for record in records]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_root = OUT / "runs" / f"{args.run_name}_{stamp}"
    (run_root / "logs").mkdir(parents=True, exist_ok=True)
    (run_root / "artifacts").mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(run_root / "config.json", "w"), indent=1)
    json.dump({"step": args.run_name, "status": "running", "started_at": datetime.now(timezone.utc).isoformat(),
               "base_model": "LHMPP-700M-PixelShuffle",
               "purpose": "LORM Teacher RGB+Alpha distillation" if args.distill_teacher else "LORM real-mv main method"},
              open(run_root / "status.json", "w"), indent=1)

    model = build_lhmpp_model(device, train_points=args.train_points)
    injected = inject_lhmpp_lora(model, rank=args.rank, neural_rank=args.neural_rank,
                                 appearance_only=args.appearance_only, conv_rank=args.conv_rank)
    model._livecrowd_injected = injected
    visible_color_lora = GaussianColorLoRA(args.visible_rank).to(device)
    visible_fusion_lora = VisibleRenderFusionLoRA(args.visible_rank).to(device)
    visible_color_lora.requires_grad_(args.use_visible_projection)
    visible_fusion_lora.requires_grad_(args.use_visible_projection)
    model.visible_color_lora = visible_color_lora
    model.visible_fusion_lora = visible_fusion_lora
    appearance_adapter = model.neural_renderer.appearance_adapter
    appearance_adapter.requires_grad_(args.use_appearance_adapter)
    appearance_ids = {id(parameter) for name, module in injected.items()
                      if name.startswith("renderer.") or name.startswith("neural_renderer.")
                      for parameter in (module.lora_A, module.lora_B)}
    if args.use_appearance_adapter:
        appearance_ids.update(id(parameter) for parameter in appearance_adapter.parameters())
    if args.use_visible_projection:
        appearance_ids.update(id(parameter) for module in (visible_color_lora, visible_fusion_lora)
                              for parameter in module.parameters())
    backbone_params = [parameter for parameter in model.parameters()
                       if parameter.requires_grad and id(parameter) not in appearance_ids]
    appearance_params = [parameter for parameter in model.parameters()
                         if parameter.requires_grad and id(parameter) in appearance_ids]
    optimizer = torch.optim.AdamW([{"params": backbone_params, "lr": args.lr},
                                   {"params": appearance_params, "lr": args.appearance_lr}], weight_decay=0.0)

    def lr_factor(step):
        if step < args.warmup_steps:
            return (step + 1) / max(args.warmup_steps, 1)
        progress = (step - args.warmup_steps) / max(args.steps - args.warmup_steps, 1)
        return args.min_lr_ratio + (1.0 - args.min_lr_ratio) * 0.5 * (1.0 + np.cos(np.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    start_step = 0
    metadata = {"base_model": "LHMPP-700M-PixelShuffle", "checkpoint": str(LHM_CKPT),
                "train_points": args.train_points, "inference_points": 160000,
                "rank": args.rank, "neural_rank": args.neural_rank,
                "use_neural_mask": args.use_neural_mask, "lpips_weight": args.lpips_weight,
                "mask_encoder_features": args.mask_encoder_features,
                "use_appearance_adapter": args.use_appearance_adapter,
                "use_visible_projection": args.use_visible_projection, "visible_rank": args.visible_rank,
                "distill_teacher": args.distill_teacher, "alpha_loss_weight": args.alpha_loss_weight,
                "white_occlusion": args.distill_teacher or args.white_occlusion,
                "block_occlusion": args.block_occlusion,
                "appearance_only": args.appearance_only, "conv_rank": args.conv_rank,
                "occlusion_preprocessing": "inpaint" if args.inpaint_occlusion else "neutralize" if args.neutralize_occlusion else "raw"}
    if args.resume:
        payload = load_lora(args.resume, injected, allow_new_adapters=args.allow_new_adapters)
        if args.use_appearance_adapter and payload.get("appearance_adapter") is not None:
            appearance_adapter.load_state_dict(payload["appearance_adapter"])
        if args.use_visible_projection and payload.get("visible_color_lora") is not None:
            visible_color_lora.load_state_dict(payload["visible_color_lora"])
        if args.use_visible_projection and payload.get("visible_fusion_lora") is not None:
            visible_fusion_lora.load_state_dict(payload["visible_fusion_lora"])
        if not args.eval_only and not args.restart_step:
            optimizer.load_state_dict(payload["optimizer"])
        if payload.get("scheduler") is not None and not args.eval_only and not args.restart_step:
            scheduler.load_state_dict(payload["scheduler"])
        if args.restart_step:
            for group, base_lr in zip(optimizer.param_groups, (args.lr, args.appearance_lr)):
                group["lr"] = base_lr * lr_factor(0)
        start_step = 0 if args.restart_step else int(payload["step"])
    if not args.eval_only and start_step >= args.steps:
        raise ValueError(f"resume step {start_step} is not below --steps {args.steps}; use --restart-step or a larger step budget")
    print(f"[lhmpp] adapters={len(injected)} trainable_tensors={sum(p.numel() for p in model.parameters() if p.requires_grad)}", flush=True)
    if args.eval_only:
        if not args.resume:
            raise ValueError("--eval-only requires --resume")
        evaluate_checkpoint(model, records, data_run, device, args, run_root, args.resume)
        return

    perceptual_model = None
    if args.lpips_weight > 0:
        import lpips
        perceptual_model = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        perceptual_model.requires_grad_(False)

    for step in range(start_step, args.steps):
        record = records[step % len(records)]
        target_views = record["target_view_indices"]
        view_start = (step // max(len(records) // len(target_views), 1)) % len(target_views)
        view_indices = [target_views[(view_start + offset) % len(target_views)]
                        for offset in range(args.n_views)]
        batch = build_batch(record, data_run, device, source_size=args.source_size,
                            render_scale=args.render_scale, view_indices=view_indices,
                            recolor_seed=step if args.recolor_occlusion else None,
                            neutralize_occlusion=args.neutralize_occlusion,
                            inpaint_occlusion=args.inpaint_occlusion,
                            white_occlusion=args.distill_teacher or args.white_occlusion,
                            block_occlusion_seed=step if args.block_occlusion else None,
                            load_gt=not args.distill_teacher)
        optimizer.zero_grad(set_to_none=True)
        if args.distill_teacher:
            with torch.no_grad():
                teacher_rgb, teacher_alpha, _ = forward_render(
                    model, batch, occluded=False, adapters=False, grad=False,
                    use_neural_mask=args.use_neural_mask, return_aux=True,
                )
            student_rgb, student_alpha, projection_stats = forward_render(
                model, batch, occluded=True, adapters=True, grad=True,
                use_neural_mask=args.use_neural_mask,
                mask_encoder_features=args.mask_encoder_features,
                use_appearance_adapter=args.use_appearance_adapter,
                use_visible_projection=args.use_visible_projection,
                visible_color_lora=visible_color_lora,
                visible_fusion_lora=visible_fusion_lora,
                return_aux=True,
                projection_audit=run_root / "projection_audit.jpg" if step == 0 else None,
            )
            loss, parts = distillation_loss(
                student_rgb, student_alpha, teacher_rgb, teacher_alpha,
                perceptual_model, args.lpips_weight, args.alpha_loss_weight,
            )
        else:
            pred = forward_render(model, batch, occluded=True, adapters=True, grad=True,
                                  use_neural_mask=args.use_neural_mask,
                                  mask_encoder_features=args.mask_encoder_features,
                                  use_appearance_adapter=args.use_appearance_adapter,
                                  use_visible_projection=args.use_visible_projection,
                                  visible_color_lora=visible_color_lora,
                                  visible_fusion_lora=visible_fusion_lora)
            loss, parts = rgb_loss(pred, batch["gt"], perceptual_model, args.lpips_weight)
        loss.backward()
        trainable_params = [parameter for parameter in model.parameters() if parameter.requires_grad]
        trainable_grads = [parameter.grad for parameter in trainable_params if parameter.grad is not None]
        gradients_finite = bool(trainable_grads) and all(bool(torch.isfinite(grad).all()) for grad in trainable_grads)
        nonzero_grads = sum(bool(torch.count_nonzero(grad)) for grad in trainable_grads)
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        leaked = [name for name, parameter in model.named_parameters()
                  if parameter.grad is not None and not parameter.requires_grad]
        non_lora_trainable = [name for name, parameter in model.named_parameters()
                              if parameter.requires_grad and not (name.endswith("lora_A") or name.endswith("lora_B"))]
        finite = (bool(torch.isfinite(loss)) and gradients_finite and nonzero_grads > 0
                  and not leaked and not non_lora_trainable and bool(torch.isfinite(grad_norm)))
        if finite:
            optimizer.step()
            scheduler.step()
        print(f"[lhmpp] step={step} loss={float(loss):.6f} mse={parts['mse']:.6f} ssim={parts['ssim']:.6f} lpips={parts['lpips']:.6f} "
              f"alpha_l1={parts.get('alpha_l1', 0.0):.6f} alpha_bce={parts.get('alpha_bce', 0.0):.6f} "
              f"non_lora_trainable={len(non_lora_trainable)} "
              f"grad={float(grad_norm):.4f} grad_tensors={len(trainable_grads)} nonzero_grads={nonzero_grads} leaked={len(leaked)} finite={finite} "
              f"lr={scheduler.get_last_lr()} "
              f"mem={torch.cuda.max_memory_reserved()/1e9:.1f}GB", flush=True)
        json.dump({"step": step, "loss": float(loss), **parts, "grad_norm": float(grad_norm),
                   "effective_occlusion_ratio": batch["effective_occlusion_ratio"],
                   "projection": projection_stats if args.distill_teacher else None,
                   "grad_tensors": len(trainable_grads), "nonzero_grad_tensors": nonzero_grads,
                   "gradients_finite": gradients_finite,
                   "frozen_grad_leak": leaked, "non_lora_trainable": non_lora_trainable, "finite": finite},
                  open(run_root / f"metrics_step{step:04d}.json", "w"), indent=1)
        if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
            save_checkpoint(run_root / "artifacts" / "last.pt", step + 1, injected, optimizer, metadata, scheduler,
                            appearance_adapter if args.use_appearance_adapter else None,
                            visible_color_lora if args.use_visible_projection else None,
                            visible_fusion_lora if args.use_visible_projection else None)
        if (step + 1) % args.val_every == 0 or step + 1 == args.steps:
            val_batch = batch
            if val_batch["gt"] is None:
                val_batch = build_batch(record, data_run, device, source_size=args.source_size,
                                        render_scale=args.render_scale, view_indices=view_indices,
                                        neutralize_occlusion=args.neutralize_occlusion,
                                        inpaint_occlusion=args.inpaint_occlusion,
                                        white_occlusion=args.distill_teacher or args.white_occlusion,
                                        block_occlusion_seed=step if args.block_occlusion else None,
                                        load_gt=True)
            metrics = validation_panel(model, val_batch, run_root / f"panel_step{step + 1:04d}.jpg",
                                       use_neural_mask=args.use_neural_mask,
                                       mask_encoder_features=args.mask_encoder_features,
                                       use_appearance_adapter=args.use_appearance_adapter,
                                       use_visible_projection=args.use_visible_projection,
                                       visible_color_lora=visible_color_lora,
                                       visible_fusion_lora=visible_fusion_lora)
            json.dump(metrics, open(run_root / f"validation_step{step + 1:04d}.json", "w"), indent=1)
        if not finite:
            break

    save_checkpoint(run_root / "artifacts" / "student_lora.pt", step + 1, injected, optimizer, metadata, scheduler,
                    appearance_adapter if args.use_appearance_adapter else None,
                    visible_color_lora if args.use_visible_projection else None,
                    visible_fusion_lora if args.use_visible_projection else None)
    json.dump({"step": args.run_name, "status": "completed" if finite else "failed",
               "exit_code": 0 if finite else 1, "completed_at": datetime.now(timezone.utc).isoformat(),
               "experiment_root": str(run_root), "base_model": "LHMPP-700M-PixelShuffle",
               "purpose": "LORM Teacher RGB+Alpha distillation" if args.distill_teacher else "LORM real-mv main method",
               "pool_size": args.pool_size,
               "steps": step + 1, "n_views": args.n_views, "source_size": args.source_size,
               "render_scale": args.render_scale, "train_points": args.train_points,
               "n_adapters": len(injected),
               "student_checkpoint": "artifacts/student_lora.pt",
               "artifacts": ["config.json", "artifacts/student_lora.pt", "panel_step*.jpg", "validation_step*.json"]},
              open(run_root / "status.json", "w"), indent=1)
    print("saved", run_root, flush=True)


if __name__ == "__main__":
    main()
