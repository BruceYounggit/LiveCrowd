from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F


LATENT_CHANNELS = 48
INPAINT_MASK_CHANNELS = 4
MASKED_VIDEO_CHANNELS = 48
CONTROL_CHANNELS = 100
PATCH_CHANNELS = 148
FOREGROUND_LOSS_WEIGHT = 3.0
CFG_DROPOUT_MAX = 0.05
LORA_RANK = 32
LORA_ALPHA = 32
VIEW_TYPES = ("same_view", "cross_view")
Y_RGB_MODES = ("coarse_anchored", "asymmetric", "v3_lowpass")
LOWPASS_PASSES = 2


def lowpass_video(video, passes=LOWPASS_PASSES):
    for _ in range(passes):
        video = F.avg_pool3d(video.float(), kernel_size=(1, 3, 3), stride=1,
                             padding=(0, 1, 1)).to(video.dtype)
    return video


@dataclass(frozen=True)
class PairContract:
    ref_file_path: Path
    start_file_path: Path | None
    target_gt_path: Path
    view_type: str

    def __post_init__(self):
        if self.view_type not in VIEW_TYPES:
            raise ValueError(f"unknown view_type: {self.view_type}")
        if self.ref_file_path is None:
            raise ValueError("ref_file_path must always be the source-view HD I0")
        if self.view_type == "same_view" and self.start_file_path is None:
            raise ValueError("same_view requires start_file_path=I0")
        if self.view_type == "cross_view" and self.start_file_path is not None:
            raise ValueError("cross_view requires start_file_path=None")


def assert_latent_contract(noisy, y, patch):
    if noisy.shape[1] != LATENT_CHANNELS:
        raise AssertionError(f"noisy channels={noisy.shape[1]}, expected 48")
    if y.shape[1] != CONTROL_CHANNELS:
        raise AssertionError(f"y channels={y.shape[1]}, expected 100")
    if patch.shape[1] != PATCH_CHANNELS:
        raise AssertionError(f"patch channels={patch.shape[1]}, expected 148")
    if noisy.shape[2:] != y.shape[2:] or noisy.shape[2:] != patch.shape[2:]:
        raise AssertionError("noisy, y, and patch latent shapes must match")


def build_y_blocks(view_type, z_coarse, y_inpaint, y_rgb_mode="coarse_anchored"):
    if view_type not in VIEW_TYPES:
        raise ValueError(f"unknown view_type: {view_type}")
    if y_rgb_mode not in Y_RGB_MODES:
        raise ValueError(f"unknown y_rgb_mode: {y_rgb_mode}")
    if z_coarse.shape[1] != LATENT_CHANNELS or y_inpaint.shape[1] != CONTROL_CHANNELS:
        raise AssertionError("z_coarse must be 48 channels and y_inpaint 100 channels")
    mask = y_inpaint[:, LATENT_CHANNELS:LATENT_CHANNELS + INPAINT_MASK_CHANNELS]
    kept_video = y_inpaint[:, -MASKED_VIDEO_CHANNELS:]
    if view_type == "same_view":
        if y_rgb_mode in ("asymmetric", "v3_lowpass"):
            video = torch.cat((kept_video[:, :, :1],
                               torch.zeros_like(z_coarse[:, :, 1:])), dim=2)
        else:
            video = torch.cat((kept_video[:, :, :1], z_coarse[:, :, 1:]), dim=2)
    else:
        mask = torch.ones_like(mask)
        video = lowpass_video(z_coarse) if y_rgb_mode == "v3_lowpass" else z_coarse
    y = torch.cat((mask, video), dim=1)
    validate_y_blocks(view_type, z_coarse, y_inpaint, y, y_rgb_mode=y_rgb_mode)
    return y


def validate_y_blocks(view_type, z_coarse, y_inpaint, y, y_rgb_mode="coarse_anchored"):
    if y_rgb_mode not in Y_RGB_MODES:
        raise ValueError(f"unknown y_rgb_mode: {y_rgb_mode}")
    mask = y[:, :INPAINT_MASK_CHANNELS].float()
    video = y[:, INPAINT_MASK_CHANNELS:]
    if view_type == "same_view":
        if mask[:, :, 0].max() > 1e-3 or mask[:, :, 1:].min() < 1.0 - 1e-3:
            raise AssertionError("same_view y_mask must be f0=0, later=1")
        kept_frame0 = y_inpaint[:, -MASKED_VIDEO_CHANNELS:][:, :, :1]
        if not torch.allclose(video[:, :, :1], kept_frame0, atol=1e-3, rtol=1e-3):
            raise AssertionError("same_view y_rgb f0 must equal the kept I0 latent")
        if y_rgb_mode in ("asymmetric", "v3_lowpass"):
            if not torch.equal(video[:, :, 1:], torch.zeros_like(video[:, :, 1:])):
                raise AssertionError("same_view y_rgb f1..end must be zero")
        else:
            if not torch.equal(video[:, :, 1:], z_coarse[:, :, 1:]):
                raise AssertionError("same_view y_rgb f1..end must equal z_coarse, not GT")
            if torch.equal(video[:, :, 1:], torch.zeros_like(video[:, :, 1:])):
                raise AssertionError("same_view y_rgb later frames must not stay zero")
    else:
        if mask.min() < 1.0 - 1e-3:
            raise AssertionError("cross_view y_mask must be all 1.0 (generate)")
        expected = lowpass_video(z_coarse) if y_rgb_mode == "v3_lowpass" else z_coarse
        if not torch.allclose(video, expected, atol=1e-3, rtol=1e-3):
            raise AssertionError("cross_view y_rgb must equal low-passed target-view z_coarse")
        if float(video.abs().max()) == 0.0:
            raise AssertionError("cross_view y_rgb must not be all zero")


def assert_no_gt_leak(y, z_gt):
    video = y[:, INPAINT_MASK_CHANNELS:]
    if video.shape != z_gt.shape:
        raise AssertionError("y video and z_gt shapes must match")
    if torch.allclose(video, z_gt, atol=1e-3, rtol=1e-3):
        raise AssertionError("y_rgb must not be identical to z_gt")


def build_inpaint_control(z_ctrl, z_mask, z_masked):
    if z_ctrl.shape[1] != LATENT_CHANNELS:
        raise AssertionError(f"z_ctrl channels={z_ctrl.shape[1]}, expected 48")
    if z_mask.shape[1] != INPAINT_MASK_CHANNELS:
        raise AssertionError(f"z_mask channels={z_mask.shape[1]}, expected 4")
    if z_masked.shape[1] != MASKED_VIDEO_CHANNELS:
        raise AssertionError(f"z_masked channels={z_masked.shape[1]}, expected 48")
    if z_ctrl.shape[0] != z_mask.shape[0] or z_ctrl.shape[0] != z_masked.shape[0]:
        raise AssertionError("inpaint latent batch sizes must match")
    if z_ctrl.shape[2:] != z_mask.shape[2:] or z_ctrl.shape[2:] != z_masked.shape[2:]:
        raise AssertionError("inpaint latent shapes must match")
    return torch.cat((z_ctrl, z_mask, z_masked), dim=1)


def build_patch_input(noisy, y):
    if noisy.shape[1] != LATENT_CHANNELS:
        raise AssertionError(f"noisy channels={noisy.shape[1]}, expected 48")
    if y.shape[1] != CONTROL_CHANNELS:
        raise AssertionError(f"y channels={y.shape[1]}, expected 100")
    patch = torch.cat((noisy, y), dim=1)
    assert_latent_contract(noisy, y, patch)
    return patch


def flow_matching_sample(z_gt, noise, t):
    if z_gt.shape != noise.shape:
        raise ValueError("z_gt and noise shapes must match")
    if t.ndim == 1:
        t = t[:, None, None, None, None]
    if t.shape[0] != z_gt.shape[0]:
        raise ValueError("t batch size must match latent batch size")
    sample = (1.0 - t) * z_gt + t * noise
    target = noise - z_gt
    return sample, target


def masked_flow_loss(pred_velocity, target_velocity, fg_mask_latent):
    if pred_velocity.shape != target_velocity.shape:
        raise ValueError("velocity shapes must match")
    if fg_mask_latent.shape[0] != pred_velocity.shape[0]:
        raise ValueError("foreground mask batch size must match")
    if fg_mask_latent.shape[1] != 1:
        raise ValueError("fg_mask_latent must have one channel")
    if fg_mask_latent.shape[2:] != pred_velocity.shape[2:]:
        raise ValueError("foreground mask latent shape must match prediction")
    weights = 1.0 + (FOREGROUND_LOSS_WEIGHT - 1.0) * fg_mask_latent.clamp(0.0, 1.0)
    return ((pred_velocity - target_velocity).square() * weights).mean()


def validate_cached_pair(pair, z_gt, z_coarse, z_depth, z_normal, z_inst,
                         z_ref_i0, y_inpaint, fg_mask_latent, prompt_embeds,
                         prompt_lengths=None):
    tensors = {
        "z_gt": z_gt,
        "z_coarse": z_coarse,
        "z_depth": z_depth,
        "z_normal": z_normal,
        "z_inst": z_inst,
        "z_ref_i0": z_ref_i0,
        "y_inpaint": y_inpaint,
        "fg_mask_latent": fg_mask_latent,
    }
    for name, tensor in tensors.items():
        if tensor.ndim != 5:
            raise AssertionError(f"{name} must be [B,C,F,H,W], got {tuple(tensor.shape)}")
        if tensor.shape[0] != z_gt.shape[0]:
            raise AssertionError(f"{name} batch size mismatch")
    for name in ("z_gt", "z_coarse", "z_depth", "z_normal", "z_inst"):
        if tensors[name].shape[1] != LATENT_CHANNELS:
            raise AssertionError(f"{name} must have 48 channels")
        if tensors[name].shape[2:] != z_gt.shape[2:]:
            raise AssertionError(f"{name} latent shape mismatch")
    if z_ref_i0.shape[1] != LATENT_CHANNELS or z_ref_i0.shape[2] != 1:
        raise AssertionError("z_ref_i0 must have 48 channels and one temporal frame")
    if z_ref_i0.shape[-2:] != z_gt.shape[-2:]:
        raise AssertionError("z_ref_i0 spatial shape must match z_gt")
    if y_inpaint.shape[1] != CONTROL_CHANNELS or y_inpaint.shape[2:] != z_gt.shape[2:]:
        raise AssertionError("y_inpaint must have 100 channels and match z_gt")
    if prompt_embeds.ndim != 3:
        raise AssertionError("prompt_embeds must be [B,tokens,hidden]")
    if prompt_embeds.shape[0] != z_gt.shape[0]:
        raise AssertionError("prompt embedding batch size mismatch")
    if prompt_lengths is not None:
        if prompt_lengths.ndim != 1 or prompt_lengths.shape[0] != z_gt.shape[0]:
            raise AssertionError("prompt_lengths must be [B]")
        if torch.any(prompt_lengths < 1) or torch.any(prompt_lengths > prompt_embeds.shape[1]):
            raise AssertionError("prompt length outside cached embedding range")
    PairContract(Path(pair["ref_file_path"]),
                 Path(pair["start_file_path"]) if pair.get("start_file_path") else None,
                 Path(pair["target_gt_path"]), pair["view_type"])
    return {name: tuple(tensor.shape) for name, tensor in tensors.items()}
