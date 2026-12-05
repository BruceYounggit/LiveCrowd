import argparse
import json
from pathlib import Path

import torch

from liverefiner.cache_latents import mask_latents


def repair(path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    y = payload["y_inpaint"]
    if y.ndim != 4 or y.shape[0] != 100:
        raise AssertionError(f"{path}: unexpected y_inpaint shape {tuple(y.shape)}")
    t = y.shape[1]
    values = torch.ones(t * 4 - 3, dtype=torch.float32)
    values[0] = 0.0
    expected = mask_latents(values, (1, 48, t, y.shape[2], y.shape[3]))[0].to(y.dtype)
    before = y[48:52].float().mean(dim=(1, 2, 3)).tolist()
    y[48:52] = expected
    payload["y_inpaint"] = y
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return before, y[48:52].float().mean(dim=(1, 2, 3)).tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    args = parser.parse_args()
    report = []
    for manifest in args.manifest:
        records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()
                   if line.strip()]
        for record in records:
            if record["view_type"] != "same_view":
                continue
            path = Path(record["cache_path"])
            if not path.exists():
                raise FileNotFoundError(path)
            before, after = repair(path)
            report.append({"pair_id": record["pair_id"], "cache_path": str(path),
                           "mask_mean_before": before, "mask_mean_after": after})
            print(record["pair_id"], before, "->", after, flush=True)
    if not report:
        raise RuntimeError("no same-view caches repaired")
    print(json.dumps({"repaired": len(report)}, indent=2))


if __name__ == "__main__":
    main()
