import os

if any(os.environ.get(k) for k in ("AFT_RECORD", "AFT_LORA", "AFT_STEPS", "AFT_TIMES")):
    try:
        import aft

        aft.install()
    except ImportError:  # a process without MLX (e.g. a PyTorch worker) runs unpatched
        pass
