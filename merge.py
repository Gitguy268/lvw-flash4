"""Write a drop-in dit/ folder with the adapter added to the backbone weights.

    python merge.py ckpt/adapter-01000.safetensors OUT_DIR

OUT_DIR/dit replaces models/dit; run it with 4 Euler steps (API: "sampler": "euler", "steps": 4).
"""

import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "hook"))
from aft import lora_deltas  # noqa: E402

adapter, out = Path(sys.argv[1]), Path(sys.argv[2]) / "dit"
source = ROOT / "models/dit"
out.mkdir(parents=True, exist_ok=True)
deltas = lora_deltas(adapter)
with safe_open(source / "weights.safetensors", "pt") as f:
    metadata = f.metadata() or {}
    tensors = {key: f.get_tensor(key) for key in f.keys()}
missing = set(deltas) - set(tensors)
assert not missing, sorted(missing)[:3]
for key, delta in deltas.items():
    tensors[key] = (tensors[key].float() + torch.from_numpy(delta)).to(tensors[key].dtype)
metadata["lvw_flash4"] = f"backbone + {adapter.name}; run with 4 Euler steps"
save_file(tensors, out / "weights.safetensors", metadata=metadata)
shutil.copy(source / "config.json", out / "config.json")
shutil.copytree(source / "tokenizer", out / "tokenizer", dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("._*"))
print("wrote", out, len(deltas), "layers changed")
