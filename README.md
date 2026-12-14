<div align="center">

# LvW-Music-f4

A 4-step DiT for ACE Music v1 Flash. It renders each 30.72 s window in 4 model passes instead of 16, trained on a MacBook Air M4.

[Model](https://huggingface.co/Lucasgitguy-co/LvW-Music-f4) · [Results](#results) · [Use it](#use-it) · [Train it yourself](#train-it-yourself)

![License](https://img.shields.io/badge/code-Apache--2.0-blue) ![Weights](https://img.shields.io/badge/weights-ACE%20Music%20v1%20Flash%20Community%20License-orange) ![Gate](https://img.shields.io/badge/release%20gate-passed-brightgreen) ![DiT](https://img.shields.io/badge/DiT%20passes-4%20instead%20of%2016-informational)

</div>

Based on [ACE Music v1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash) by [ACE Music](https://acemusic.ai). Flash writes a song as music tokens with a language model, then a 2B diffusion transformer (DiT) turns each window of tokens into an audio latent with 16 passes (AB3 solver). I trained a LoRA on that DiT so that 4 plain Euler steps follow the path the 16-pass solver takes. Everything stays in Python and runs through the upstream code unchanged; the result is a drop-in `dit/` folder.

Not affiliated with or endorsed by ACE Music or TimeDomain, Inc.

## Results

24 held-out windows from 8 songs whose prompts were not in training (first windows, continuation windows and short tails). Every config renders the same tokens, lyrics and noise. Distances are to the 17-pass teacher (AB3 with 16 intervals). Spectral distance is a multi-resolution log-spectral distance of the decoded audio, in dB. Times are the MLX DiT on a MacBook Air M4 (16 GB), one 768-frame window.

| DiT | Passes | Latent error | Spectral distance | Seconds per window |
| --- | ---: | ---: | ---: | ---: |
| Upstream AB3, 16 intervals (teacher) | 17 | 0 | 0 | 28.6 |
| Upstream AB3, 7 intervals | 8 | 0.079 | 2.48 dB | 14.5 |
| Upstream Euler, 4 steps | 4 | 0.220 | 4.49 dB | 7.1 |
| LvW-Music-f4, 4 steps | 4 | 0.134 | 3.13 dB | 7.2 |

The gate was set before training: the student must be at least 20% closer to the teacher than plain 4-step Euler in spectral distance, and closer in latent error. It is 30% closer, so it passed. It is not as close as 8 passes of the original. Continuation windows, which carry on from the audio before them, are worse than first windows (3.32 dB against 2.75 dB).

A whole 52 s song through the streaming pipeline (held-out prompt 006, same seed, so the same music tokens): 3.47 dB from the teacher's song, where two unrelated songs are 12.6 dB apart. The song took 1 min 42 s instead of about 3 min. Both versions are on the [model page](https://huggingface.co/Lucasgitguy-co/LvW-Music-f4/tree/main/samples).

<details>
<summary>PyTorch on Metal: torch.compile and float16</summary>

`bench.py`, PyTorch 2.15 on MPS, one held-out 768-frame window, median of 2 runs after a warm-up.

| DiT | Variant | Passes | Seconds | Latent change vs bfloat16 |
| --- | --- | ---: | ---: | ---: |
| Upstream AB3 | eager bfloat16 | 16 | 31.7 | |
| Upstream AB3 | eager float16 | 16 | 32.2 | 1.2% |
| LvW-Music-f4 | eager bfloat16 | 4 | 8.0 | |
| LvW-Music-f4 | eager float16 | 4 | 7.9 | 0.7% |

`torch.compile` does not run on MPS here: TorchInductor writes a Metal kernel that fails to compile (`InductorError: SyntaxError`), for both models. float16 is no faster than bfloat16 on this GPU. On Apple silicon the speed comes from fewer passes.

On NVIDIA, upstream already compiles the DiT with TorchInductor when `ACEMUSIC_COMPILE=1` (`acemusic/backend/pytorch/compiled.py`), and the fewer passes apply there too. I have no NVIDIA GPU, so neither that nor TensorRT or FP8 is tested.

</details>

<details>
<summary>Training</summary>

- Teacher data: 70 songs of 52 s from the built-in examples (none of the 8 held-out prompts), written by the 4-bit MLX language model and rendered by the upstream streaming pipeline. Each window was rendered twice with different noise: 418 windows. `hook/aft.py` saves the teacher's state at every 4th node of its 16-interval grid; those nodes are exactly the 4-step Euler grid.
- Target: at each of the 4 nodes the student sees the teacher's state and learns the teacher's mean velocity to the next node. Overlap rows of continuation windows are set the way upstream sets them and left out of the loss.
- Model: LoRA rank 32 on every linear layer of the 24-layer backbone (31M parameters), except the GDN input projection of layers 18 to 23, which the refiner reads directly. Text encoders, embeddings and heads are unchanged.
- 1000 steps, batch 1, AdamW, learning rate 1e-4 with warm-up and cosine decay, bfloat16 autocast with gradient checkpointing, PyTorch on MPS: 6.8 GB, about 8.5 s per step, 2.5 hours. Teacher data took 5.5 hours.

</details>

## Use it

Install ACE Music v1 Flash and its models as its [install guide](https://github.com/ACE-Music/ACE-Music-V1-Flash/blob/main/docs/INSTALL.md) says. Then fetch this DiT:

```sh
hf download Lucasgitguy-co/LvW-Music-f4 --include "dit/*" --local-dir lvw-music-f4
```

Use `lvw-music-f4/dit` in place of the `dit` folder in your models folder and ask for 4 Euler steps. Over the HTTP API that is `"sampler": "euler", "steps": 4` in the request. With the upstream Python command line, which always asks for AB3, the hook in this repository sets the solver:

```sh
PYTHONPATH=path/to/lvw-music-f4/hook AFT_STEPS=4 AFT_SAMPLER=euler \
  python -m acemusic.generate --dit lvw-music-f4/dit --caption "..." --lyrics "..." --out runs
```

The hook can also add the adapter at load time instead of using the merged folder: `AFT_LORA=adapter.safetensors` with the original `dit`. Only the MLX backend reads the hook; PyTorch needs the merged folder.

The DiT is only one part of the pipeline. On the M4 the audio decoder now takes longer than the DiT (15 to 19 s per window), so a whole song is about 1.8 times faster, not 4.

## Train it yourself

Needs an Apple silicon Mac with 16 GB, about 8 GB for models and 2 GB for data. The teacher here is AB3 with 16 intervals, one more than the upstream default, so its nodes contain the 4-step grid.

```sh
git clone https://github.com/ACE-Music/ACE-Music-V1-Flash upstream
hf download ACE-Music/ACE-Music-V1-Flash --local-dir models \
  --include "config.json" "LICENSE" "decoder/*" "dit/*" "lm-mlx-4bit/*"
uv venv -p 3.13 .venv && VIRTUAL_ENV=.venv uv pip install -e "upstream[mlx,pytorch]" peft
.venv/bin/python make_data.py heldout   # 8 songs, about 25 min
.venv/bin/python make_data.py train     # 70 songs, about 5 h
.venv/bin/python train.py --steps 1000  # about 2.5 h
.venv/bin/python gate.py ckpt/adapter-01000.safetensors
.venv/bin/python bench.py ckpt/adapter-01000.safetensors
.venv/bin/python merge.py ckpt/adapter-01000.safetensors merged
```

Every step resumes where it stopped. `python3 selftest.py` checks the adapter format and the grid without models.

| File | What it does |
| --- | --- |
| `hook/aft.py` | Patches the upstream MLX DiT worker: records teacher windows, sets steps and solver, adds an adapter at load |
| `make_data.py` | Runs the upstream pipeline on the built-in examples with the hook recording |
| `train.py` | Trains the LoRA in PyTorch on MPS |
| `gate.py` | Scores student and baselines against the teacher on held-out windows (MLX) |
| `bench.py` | Times PyTorch eager, `torch.compile` and float16 |
| `merge.py` | Writes the drop-in `dit/` folder |

## Licence

The code here is Apache-2.0 ([LICENSE](LICENSE)). The adapter and the merged DiT were trained on outputs of ACE Music v1 Flash, so they are Model Derivatives under the [ACE Music v1 Flash Community License Agreement](LICENSE-MODEL), with its use policy, attribution and commercial terms. See [NOTICE](NOTICE).

ACE Music: https://acemusic.ai
