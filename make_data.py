"""Teacher data: real songs from the built-in examples, DiT windows recorded by hook/aft.py.

    python make_data.py train    # 70 songs, each window also with one extra noise seed
    python make_data.py heldout  # 8 other songs for the gate; keeps their teacher audio

Resumable: a song whose run finished is skipped.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXAMPLES = json.loads((ROOT / "upstream/acemusic/data/examples.json").read_text())
HELDOUT = list(range(5, 200, 25))  # 8 examples spread over the list's languages and genres
TRAIN = [i for i in range(0, 200, 2) if i not in HELDOUT and i + 1 not in HELDOUT][:70]
DURATION = 52  # 1300 frames: a first window, a continuation and a tail window


def run(index, out, extra_seeds, keep_audio):
    example = EXAMPLES[index]
    done = out / "done" / example["id"]
    if done.exists():
        return
    runs = out / "runs" / example["id"]
    shutil.rmtree(runs, ignore_errors=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "hook"), AFT_RECORD=str(out), AFT_STEPS="16",
               AFT_EXTRA_SEEDS=str(extra_seeds), AFT_TIMES=str(out / "times.jsonl"))
    subprocess.run(
        [sys.executable, "-m", "acemusic.generate", "--models", str(ROOT / "models"),
         "--target", str(ROOT / "models/lm-mlx-4bit"), "--drafter", str(ROOT / "models/no-drafter"),
         "--caption", example["caption"],
         "--lyrics", example.get("lyrics") or "", "--duration", str(DURATION), "--seed", str(index),
         "--out", str(runs), "--quiet"],
        env=env, check=True, cwd=ROOT / "upstream",
    )
    if not keep_audio:
        shutil.rmtree(runs)
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(str(index))
    print("done", example["id"], flush=True)


if __name__ == "__main__":
    split = sys.argv[1]
    out = ROOT / "data" / split
    for index in TRAIN if split == "train" else HELDOUT:
        run(index, out, extra_seeds=1 if split == "train" else 0, keep_audio=split == "heldout")
