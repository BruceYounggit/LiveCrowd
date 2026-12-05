#!/usr/bin/env python3
"""把 Gen3R 里 diffusers 格式的 WanT5EncoderModel 转成官方 Wan2.2 代码要的 .pth。

官方 wan/modules/t5.py 里 `umt5_xxl(encoder_only=True)` 返回 T5Model：
  T5Model.token_embedding  +  T5Model.encoder.{blocks,norm}
而 diffusers 的 WanT5EncoderModel 直接把 T5Encoder 摊平，键是 `blocks.* / norm.* / token_embedding.*`。
所以只需要给 blocks/norm 加 `encoder.` 前缀。
"""
import glob
import os

import torch
from safetensors.torch import load_file

SRC = "/mnt/d/yunfei/dygsa/Gen3R/checkpoints/text_encoder"
DST = "/mnt/d/yunfei/LiveCrowd/models/wan22_ckpt/models_t5_umt5-xxl-enc-bf16.pth"


def main():
    sd = {}
    for f in sorted(glob.glob(os.path.join(SRC, "*.safetensors"))):
        print("loading", f)
        sd.update(load_file(f))
    out = {}
    for k, v in sd.items():
        nk = k  # 官方 umt5_xxl(encoder_only=True) 直接返回 T5Encoder，键名与本文件一致
        out[nk] = v.to(torch.bfloat16)
    print("keys", len(out), "sample", list(out)[:2], list(out)[-2:])
    torch.save(out, DST)
    print("saved", DST, round(os.path.getsize(DST) / 1e9, 2), "GB")


if __name__ == "__main__":
    main()
