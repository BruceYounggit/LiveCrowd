import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .contracts import assert_no_gt_leak, build_y_blocks, validate_cached_pair


class LatentPairDataset(Dataset):
    def __init__(self, manifest, y_rgb_mode="coarse_anchored"):
        self.manifest = Path(manifest)
        self.y_rgb_mode = y_rgb_mode
        self.records = [json.loads(line) for line in self.manifest.read_text(encoding="utf-8").splitlines()
                        if line.strip()]
        if not self.records:
            raise ValueError(f"empty latent manifest: {self.manifest}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        cache_path = Path(record["cache_path"])
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        required = (
            "z_gt", "z_coarse", "z_depth", "z_normal", "z_inst",
            "z_ref_i0", "y_inpaint", "fg_mask_latent", "prompt_embeds",
        )
        missing = [key for key in required if key not in payload]
        if missing:
            raise KeyError(f"{cache_path} missing keys: {missing}")
        pair = {
            "ref_file_path": record["ref_file_path"],
            "start_file_path": record.get("start_file_path"),
            "target_gt_path": record["target_gt_path"],
            "view_type": record["view_type"],
        }
        prompt_lengths = payload.get("prompt_lengths")
        prompt_embeds = payload["prompt_embeds"]
        if prompt_embeds.ndim == 2:
            prompt_embeds = prompt_embeds[None]
        validate_cached_pair(
            pair,
            payload["z_gt"][None], payload["z_coarse"][None], payload["z_depth"][None],
            payload["z_normal"][None], payload["z_inst"][None], payload["z_ref_i0"][None],
            payload["y_inpaint"][None], payload["fg_mask_latent"][None], prompt_embeds,
            prompt_lengths=prompt_lengths,
        )
        y = build_y_blocks(pair["view_type"], payload["z_coarse"][None], payload["y_inpaint"][None],
                           y_rgb_mode=self.y_rgb_mode)
        assert_no_gt_leak(y, payload["z_gt"][None])
        result = {key: payload[key] for key in required}
        result["pair"] = pair
        result["cache_path"] = str(cache_path)
        if "negative_prompt_embeds" in payload:
            if payload["negative_prompt_embeds"].shape != payload["prompt_embeds"].shape:
                raise ValueError(f"{cache_path} negative prompt embedding shape mismatch")
            result["negative_prompt_embeds"] = payload["negative_prompt_embeds"]
        if prompt_lengths is not None:
            result["prompt_lengths"] = prompt_lengths
        return result
