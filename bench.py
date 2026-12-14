"""PyTorch DiT speed on this machine: one 768-frame held-out window, teacher vs student steps,
eager bfloat16 vs torch.compile vs float16. Each variant's latent is compared with eager's.

    python bench.py ckpt/adapter-01000.safetensors [--device mps]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "hook"))
from aft import lora_deltas  # noqa: E402
from acemusic.backend.pytorch.dit import AceMusicFlashDiT  # noqa: E402


def cast(module, dtype):
    """Switch the 16-bit tensors only; fp32 buffers (rotary frequencies, refiner scale) stay fp32."""
    for t in [*module.parameters(), *module.buffers()]:
        if t.dtype in (torch.bfloat16, torch.float16):
            t.data = t.data.to(dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter", type=Path)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--data", type=Path, default=ROOT / "data/heldout")
    ap.add_argument("--out", type=Path, default=ROOT / "results/bench.json")
    args = ap.parse_args()
    path = next(p for p in sorted(args.data.glob("win-*.npz")) if not p.name.startswith("._") and len(np.load(p)["ids"]) == 768)
    w = np.load(path)
    enc = np.load(args.data / f"enc-{w['cond']}.npz")
    sync = torch.mps.synchronize if args.device == "mps" else torch.cuda.synchronize

    dit = AceMusicFlashDiT(ROOT / "models/dit", args.device)
    dit.encoders = None  # the teacher run's encodings stand in for the text encoders
    text = [torch.from_numpy(enc[k]).to(args.device, torch.bfloat16)[None] for k in ("prompt", "lyric")]
    dit._conditions = lambda condition: (text, {"prompt": True, "lyric": True})

    def run(steps, sampler):
        times, out = [], None
        for _ in range(3):  # the first run warms up (and compiles)
            sync()
            start = time.perf_counter()
            out, _ = dit.generate(w["ids"].tolist(), {}, np.zeros((0, 128), np.float32), steps=steps,
                                  sampler=sampler, noise=w["states"][0])
            sync()
            times.append(time.perf_counter() - start)
        return float(np.median(times[1:])), out.float().cpu().numpy()

    results, eager = [], {}
    for weights, steps, sampler in (("teacher", 15, "ab3"), ("student", 4, "euler")):
        if weights == "student":  # teacher first, then the adapter goes into the weights in place
            params = dict(dit.model.transformer.named_parameters())
            for key, delta in lora_deltas(args.adapter).items():
                p = params[key.removeprefix("model.transformer.")]
                p.data = (p.data.float() + torch.from_numpy(delta).to(args.device)).to(p.dtype)
        for variant in ("eager-bf16", "compile-bf16", "eager-fp16"):
            dtype = torch.float16 if variant.endswith("fp16") else torch.bfloat16
            cast(dit.model, dtype)
            text[:] = [t.to(dtype) for t in text]
            dit.forward = torch.compile(dit.model, dynamic=False) if variant.startswith("compile") else dit.model
            try:
                seconds, latent = run(steps, sampler)
            except Exception as error:  # report a variant this device cannot run, keep the others
                results.append({"weights": weights, "variant": variant, "error": f"{type(error).__name__}: {str(error)[:200]}"})
                print(results[-1], flush=True)
                continue
            eager.setdefault(weights, latent)
            row = {"weights": weights, "variant": variant, "nfe": steps + (sampler == "ab3"), "seconds": round(seconds, 3),
                   "err_vs_eager": float(np.linalg.norm(latent - eager[weights]) / np.linalg.norm(eager[weights])),
                   "finite": bool(np.isfinite(latent).all())}
            results.append(row)
            print(row, flush=True)
        cast(dit.model, torch.bfloat16)
        text[:] = [t.to(torch.bfloat16) for t in text]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"device": args.device, "torch": torch.__version__, "window": path.name, "rows": results}, indent=1))


if __name__ == "__main__":
    main()
