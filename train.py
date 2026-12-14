"""Train the 4-step student: a LoRA on the Flash DiT backbone, PyTorch on Metal (MPS).

    python train.py [--steps 1000] [--data data/train] [--out ckpt]

The teacher (hook/aft.py) saved its AB3 states at the nodes of the 4-step Euler grid. At node k
the student gets the teacher's state and learns the teacher's mean velocity to node k+1, so 4
Euler steps of the student follow the teacher's 17-forward path. Resumes from OUT/last.pt.
"""

import argparse
import json
import math
import random
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, inject_adapter_in_model
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint

import acemusic.backend.pytorch.dit_tower as dit_tower
from acemusic.backend.pytorch.dit import AceMusicFlashDiT
from acemusic.backend.pytorch.dit_sampling import euler_times

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "hook"))
from aft import STUDENT_STEPS, TEACHER_STEPS  # noqa: E402

# Every Linear of the backbone, except the GDN input projection of the refiner layers 18-23:
# the refiner reads that weight directly (dit_tower._gdn_with_query), past any adapter.
TARGETS = (
    r"layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_z|in_proj_a|in_proj_b|out_proj)|mlp\.(gate|up|down)_proj)"
    r"|layers\.([0-9]|1[0-7])\.linear_attn\.in_proj_qkv"
)


def load_student(models, rank, device="mps"):
    dit = AceMusicFlashDiT(models / "dit", device)
    dit.encoders = None  # conditions come pre-encoded from the teacher run
    model = dit.model
    inject_adapter_in_model(LoraConfig(r=rank, lora_alpha=rank, target_modules=TARGETS), model.transformer)
    for name, p in model.named_parameters():
        p.requires_grad_("lora_" in name)
        if "lora_" in name:
            p.data = p.data.float()
    return dit


def adapter_state(model, rank):
    """peft names -> checkpoint keys read by hook/aft.lora_deltas."""
    out = {}
    for name, p in model.transformer.named_parameters():
        if "lora_" in name:
            module, ab = name.split(".lora_")
            out[f"model.transformer.{module}.lora_{ab[0]}"] = p.detach().float().cpu().contiguous()
    return out, {"scale": "1.0", "rank": str(rank), "targets": TARGETS}


def load_windows(data):
    windows = []
    for path in sorted(data.glob("win-*.npz")):
        if path.name.startswith("._"):
            continue
        w = dict(np.load(path))
        enc = np.load(data / f"enc-{w['cond']}.npz")
        w["prompt"], w["lyric"] = enc["prompt"], enc["lyric"]
        windows.append(w)
    return windows


def example(w, k, grid, silence, device):
    """Student input at node k and the teacher's mean velocity to node k+1, as tensors."""
    states = torch.from_numpy(w["states"]).to(device)
    frames, locked = states.shape[1], len(w["reference"]) - int(w["redo"])
    t0, t1 = float(grid[k * 4]), float(grid[k * 4 + 4])
    x = states[k].clone()
    if locked:  # the overlap rows, as upstream's velocity() sets them
        ref = torch.from_numpy(w["reference"]).to(device)
        x[:locked] = (1 - t0) * ref[:locked] + t0 * states[0][:locked]
    target = (states[k] - states[k + 1]) / (t0 - t1)
    inputs = dict(
        value=x,
        source=silence.repeat(math.ceil(frames / len(silence)), 1)[:frames],
        chunk_mask=torch.ones(frames, dtype=torch.long, device=device),
        music_tokens=torch.from_numpy(w["ids"]).long().to(device),
        time=torch.tensor([t0], device=device),
        prompt=torch.from_numpy(w["prompt"]).to(device, torch.bfloat16)[None],
        lyric=torch.from_numpy(w["lyric"]).to(device, torch.bfloat16)[None],
    )
    return inputs, target, locked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data/train")
    ap.add_argument("--out", type=Path, default=ROOT / "ckpt")
    ap.add_argument("--models", type=Path, default=ROOT / "models")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--save-every", type=int, default=100)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = "mps"

    windows = load_windows(args.data)
    print(f"{len(windows)} windows", flush=True)
    shift = json.loads((args.models / "dit/config.json").read_text())["sampler"]["shift"]
    grid = euler_times(TEACHER_STEPS, shift).tolist()
    dit = load_student(args.models, args.rank, device)
    model = dit.model
    refiner = dit_tower._refiner_layer
    dit_tower._refiner_layer = lambda *a: checkpoint(refiner, *a, use_reentrant=False)
    for layer in model.transformer.layers[:18]:
        layer.forward = partial(checkpoint, layer.forward, use_reentrant=False)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))
    )
    start = 0
    if (args.out / "last.pt").exists():
        state = torch.load(args.out / "last.pt", map_location=device)
        model.load_state_dict(state["lora"], strict=False)
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        start = state["step"]
        print("resumed at", start, flush=True)
    rng = random.Random(start)
    log = open(args.out / "train.jsonl", "a")
    for step in range(start, args.steps):
        w = rng.choice(windows)
        k = rng.randrange(STUDENT_STEPS)
        inputs, target, locked = example(w, k, grid, dit.silence, device)
        with torch.autocast("mps", dtype=torch.bfloat16):
            pred = model(**inputs).float()
        loss = (pred[locked:] - target[locked:]).pow(2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        log.write(json.dumps({"step": step + 1, "k": k, "loss": loss.item(), "lr": sched.get_last_lr()[0]}) + "\n")
        log.flush()
        if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
            tensors, meta = adapter_state(model, args.rank)
            save_file(tensors, args.out / f"adapter-{step + 1:05d}.safetensors", metadata=meta)
            lora = {n: p for n, p in model.state_dict().items() if "lora_" in n}
            torch.save({"lora": lora, "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step + 1},
                       args.out / "last.pt.tmp")
            (args.out / "last.pt.tmp").replace(args.out / "last.pt")
            print(f"step {step + 1} loss {loss.item():.4f}", flush=True)


if __name__ == "__main__":
    main()
