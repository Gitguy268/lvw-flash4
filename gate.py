"""Gate: the 4-step student against the 17-forward teacher on held-out song windows (MLX).

    python gate.py ckpt/adapter-01000.safetensors [--data data/heldout] [--out results]

Every config renders the same held-out windows from the teacher's own noise, tokens, condition
and overlap. Scores are on the rows each window adds (past the overlap):
  latent  relative RMSE of the DiT latent against the teacher's
  lsd     multi-resolution log-spectral distance (dB) of the decoded audio against the teacher's
PASS: the student's mean lsd is at least 20% below plain 4-step Euler's, and its latent error lower.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
from scipy.signal import stft

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "hook"))
import aft  # noqa: E402

aft.install()
from acemusic.backend.mlx.audio_decoder import AceMusicFlashAudioDecoder  # noqa: E402
from acemusic.backend.mlx.dit import AceMusicFlashDiT  # noqa: E402

CONFIGS = [  # name, sampler, solver steps (intervals), adapter?
    ("euler-4", "euler", 4, False),
    ("ab3-8nfe", "ab3", 7, False),
    ("student-4", "euler", 4, True),
]


def lsd(a, b):
    """Mean over 3 STFT sizes of the RMS dB difference of magnitude spectra (mono)."""
    a, b = a.mean(1), b.mean(1)
    out = []
    for n in (512, 1024, 2048):
        A = np.abs(stft(a, nperseg=n, noverlap=n * 3 // 4)[2])
        B = np.abs(stft(b, nperseg=n, noverlap=n * 3 // 4)[2])
        d = 20 * np.log10(A + 1e-5) - 20 * np.log10(B + 1e-5)
        out.append(np.sqrt((d**2).mean(0)).mean())
    return float(np.mean(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter", type=Path)
    ap.add_argument("--data", type=Path, default=ROOT / "data/heldout")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--models", type=Path, default=ROOT / "models")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mx.set_default_device(mx.gpu)
    windows = []
    for path in sorted(p for p in args.data.glob("win-*.npz") if not p.name.startswith("._")):
        w = dict(np.load(path))
        w["condition"] = json.loads(str(np.load(args.data / f"enc-{w['cond']}.npz")["condition"]))
        w["name"] = path.stem
        windows.append(w)
    print(len(windows), "held-out windows", flush=True)

    decoder = AceMusicFlashAudioDecoder(args.models / "decoder")

    def audio(latent):
        return np.array(decoder.decode(mx.array(latent)))

    teacher = [audio(w["states"][-1][len(w["reference"]):]) for w in windows]
    listen = args.out / "listen"
    listen.mkdir(exist_ok=True)
    for i in range(min(3, len(windows))):
        sf.write(listen / f"{i}-teacher-17nfe.flac", teacher[i], 48000)

    results = {}
    for name, sampler, steps, student in CONFIGS + [("teacher-replay", "ab3", 16, False)]:
        if student:
            os.environ["AFT_LORA"] = str(args.adapter)
        else:
            os.environ.pop("AFT_LORA", None)
        dit = AceMusicFlashDiT(args.models / "dit")
        rows = []
        subset = [next(w for w in windows if len(w["ids"]) == 768)] if name == "teacher-replay" else windows
        for i, w in enumerate(subset):  # teacher-replay: one full window, for the self-check and its time
            new = len(w["reference"])
            latent, info = dit.generate(
                w["ids"].tolist(), w["condition"], mx.array(w["reference"]), seed=int(w["seed"]),
                redo=int(w["redo"]), steps=steps, scale=1.0, sampler=sampler, noise=mx.array(w["states"][0]),
            )
            latent = np.array(latent)[new:]
            ref = w["states"][-1][new:]
            row = {"window": w["name"], "continuation": bool(new), "frames": len(w["ids"]), "nfe": info["nfe"],
                   "seconds": info["seconds"] - info["condition_seconds"], "latent": float(np.linalg.norm(latent - ref) / np.linalg.norm(ref))}
            if name != "teacher-replay":
                wav = audio(latent)
                row["lsd"] = lsd(wav, teacher[i])
                if i < 3:
                    sf.write(listen / f"{i}-{name}.flac", wav, 48000)
            rows.append(row)
            print(name, row, flush=True)
        del dit
        mx.clear_cache()
        full = [r for r in rows if r["frames"] == 768]
        results[name] = {
            "nfe": rows[0]["nfe"],
            "latent": float(np.mean([r["latent"] for r in rows])),
            "lsd": float(np.mean([r["lsd"] for r in rows])) if "lsd" in rows[0] else None,
            "lsd_continuation": float(np.mean([r["lsd"] for r in rows if r["continuation"]])) if "lsd" in rows[0] else None,
            "seconds_768": float(np.median([r["seconds"] for r in full])) if full else None,
            "rows": rows,
        }
    # Self-check: the teacher replayed from its saved noise must give its saved latent.
    assert results["teacher-replay"]["latent"] < 1e-2, results["teacher-replay"]["latent"]
    s, e = results["student-4"], results["euler-4"]
    results["pass"] = bool(s["lsd"] <= 0.8 * e["lsd"] and s["latent"] < e["latent"])
    results["adapter"] = str(args.adapter)
    (args.out / "gate.json").write_text(json.dumps(results, indent=1))
    for name in ("euler-4", "ab3-8nfe", "student-4"):
        r = results[name]
        print(f"{name:10s} nfe {r['nfe']:2d}  latent {r['latent']:.4f}  lsd {r['lsd']:.3f} dB  "
              f"(continuation {r['lsd_continuation']:.3f})  {r['seconds_768']} s / 768-frame window")
    print("GATE", "PASS" if results["pass"] else "FAILED")


if __name__ == "__main__":
    main()
