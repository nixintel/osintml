"""Models: where they run (device), and later the registry, cache and embeddings.

Heavy imports (torch, transformers) stay inside functions so that
`osintml --help` and the non-ML modes start quickly.
"""

from __future__ import annotations

import os
from pathlib import Path

from .console import die, note, require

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


# ----------------------------------------------------------------------------
# Hugging Face cache and offline use (ported from the lab tools)
# ----------------------------------------------------------------------------
def quiet_hf() -> None:
    """Hide progress noise and warnings that confuse students. Call before importing."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    import warnings
    warnings.filterwarnings("ignore")


def hf_home() -> str:
    return os.environ.get("HF_HOME", os.path.join(Path.home(), ".cache", "huggingface"))


def hub_cache() -> Path:
    return Path(os.environ.get("HF_HUB_CACHE") or os.path.join(hf_home(), "hub"))


def model_is_downloaded(name: str) -> bool:
    """True if a Hugging Face model is already on this computer (or is a local folder)."""
    if Path(name).expanduser().is_dir():
        return True
    folder = hub_cache() / ("models--" + name.replace("/", "--"))
    return any(folder.glob("snapshots/*/config.json"))


def dataset_is_downloaded(name: str) -> bool:
    cache = os.environ.get("HF_DATASETS_CACHE") or os.path.join(hf_home(), "datasets")
    return (Path(cache) / name.replace("/", "___")).exists()


def offline_setting(value) -> bool | None:
    """The `offline` setting as True (always), False (never) or None (auto)."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("auto", ""):
        return None
    if text in ("true", "yes", "1", "on"):
        return True
    if text in ("false", "no", "0", "off"):
        return False
    die(f"offline must be auto, true or false, not '{value}'.")


def go_offline_if_ready(setting, models=(), datasets=()) -> bool:
    """Set HF_HUB_OFFLINE when every model/dataset needed is downloaded.

    Skips the internet check that otherwise happens on every run. Must run
    BEFORE transformers / sentence_transformers / datasets are imported.
    offline = true stops early, with a clear message, if something is missing.
    """
    mode = offline_setting(setting)
    if mode is False:
        return False
    missing = [m for m in models if not model_is_downloaded(m)]
    missing += [d for d in datasets if not dataset_is_downloaded(d)]
    if missing:
        if mode is True:
            die("Working offline, but these are not downloaded yet:\n"
                + "".join(f"         {m}\n" for m in missing)
                + "       Run once while online (without --offline) to download them.")
        return False
    os.environ["HF_HUB_OFFLINE"] = "1"
    if datasets:
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    return True


def load_pipeline(task: str, model: str, device_setting: str = "auto", **kwargs):
    """A transformers pipeline on the chosen device, with friendly errors."""
    require("transformers", "nlp")
    quiet_hf()
    device = resolve_device(device_setting)
    from transformers import pipeline
    try:
        pipe = pipeline(task, model=model, device=pipeline_device(device), **kwargs)
    except Exception as e:  # noqa: BLE001
        if os.environ.get("HF_HUB_OFFLINE") == "1" and not model_is_downloaded(model):
            die(f"Model '{model}' is not downloaded and osintml is working offline.\n"
                f"       Run once while online to download it.")
        die(f"Could not load model '{model}'. The first run needs internet to "
            f"download it.\n       Details: {e}")
    if device != "cpu":
        note(f"running on {device}")
    return pipe


def load_spacy(name: str, disable=("parser", "lemmatizer")):
    """Load a spaCy pipeline, or stop with the command that installs it."""
    require("spacy", "ner")
    import spacy
    try:
        return spacy.load(name, disable=list(disable))
    except OSError:
        die(f"spaCy model '{name}' is not installed. Run:\n"
            f"       python -m spacy download {name}")
