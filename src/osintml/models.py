"""Models: where they run (device), and later the registry, cache and embeddings.

Heavy imports (torch, transformers) stay inside functions so that
`osintml --help` and the non-ML modes start quickly.
"""

from __future__ import annotations

from .console import die

DEVICES = ("auto", "cpu", "cuda", "mps")

CUDA_HINT = """\
       The PyTorch installed here cannot use an NVIDIA GPU (it is the CPU-only build,
       or no GPU/driver was found). To use a GPU, install the CUDA build of PyTorch
       that matches your driver (see https://pytorch.org/get-started/locally/), e.g.
         pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128
       Or run on the CPU with  --device cpu"""


def resolve_device(requested: str = "auto", torch=None) -> str:
    """Turn the `device` setting into a PyTorch device name: cpu, cuda[:N] or mps.

    "auto" picks an NVIDIA GPU, then an Apple GPU, then the CPU. Asking for a GPU
    that PyTorch cannot use stops with instructions instead of a stack trace.
    """
    requested = (requested or "auto").strip().lower()
    if requested.split(":")[0] not in DEVICES:
        die(f"Unknown device '{requested}'. Use one of: {', '.join(DEVICES)} (or cuda:N).")
    if requested == "cpu":
        return "cpu"
    if torch is None:
        try:
            import torch
        except ImportError:
            die('This needs PyTorch. Install the CPU build with:\n'
                '       pip install torch --index-url https://download.pytorch.org/whl/cpu')
    cuda_ok = torch.cuda.is_available()
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    mps_ok = bool(mps and mps.is_available())
    if requested == "auto":
        return "cuda" if cuda_ok else "mps" if mps_ok else "cpu"
    if requested.startswith("cuda"):
        if not cuda_ok:
            die(f"Device '{requested}' was asked for, but no usable GPU was found.\n{CUDA_HINT}")
        if ":" in requested:
            index = requested.split(":", 1)[1]
            if not index.isdigit() or int(index) >= torch.cuda.device_count():
                die(f"There is no GPU '{requested}'. This computer has "
                    f"{torch.cuda.device_count()} (cuda:0 to cuda:{torch.cuda.device_count() - 1}).")
        return requested
    if not mps_ok:
        die("Device 'mps' (Apple GPU) is not available here. Use --device cpu.")
    return "mps"


def pipeline_device(device: str):
    """transformers.pipeline() wants -1 for the CPU, else a device name."""
    return -1 if device == "cpu" else device
