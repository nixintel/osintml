"""Models: where they run (device), and later the registry, cache and embeddings.

Heavy imports (torch, transformers) stay inside functions so that
`osintml --help` and the non-ML modes start quickly.
"""

from __future__ import annotations

import os
from pathlib import Path

from .console import die, heading, note, require, say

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
                + "       While online, run:  osintml models download --all")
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
            f"       osintml models download {name}")


def show_ner_types(model: str, selected, option: str):
    """Print the entity types a spaCy model can tag, with * on the selected ones."""
    nlp = load_spacy(model)
    import spacy
    labels = sorted(nlp.get_pipe("ner").labels) if "ner" in nlp.pipe_names else []
    if not labels:
        die(f"The spaCy model '{model}' does not tag named entities.")
    heading(f"Entity types {model} can tag ({option}, * = currently selected):")
    for label in labels:
        mark = "*" if label in selected else " "
        say(f"  {mark} {label:<12} {spacy.explain(label) or ''}".rstrip())


# ----------------------------------------------------------------------------
# Which models each mode needs (the registry, built from each mode's MODELS)
# ----------------------------------------------------------------------------
KINDS = {"hf": "Hugging Face model", "st": "sentence-transformers model",
         "spacy": "spaCy package", "hf-dataset": "Hugging Face dataset"}


def has_gpu(device_setting: str = "auto") -> bool:
    """Will models run on a GPU with this `device` setting? Never stops the run.

    A GPU asked for by name counts as a GPU; resolve_device() complains later
    if it is not usable. Without PyTorch the answer is no.
    """
    requested = (device_setting or "auto").strip().lower()
    if requested.startswith("cuda") or requested == "mps":
        return True
    if requested != "auto":
        return False
    try:
        import torch
    except ImportError:
        return False
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    return bool(torch.cuda.is_available() or (mps and mps.is_available()))


def resolve_model(name: str, choices: tuple[str, str], device_setting: str = "auto") -> str:
    """Turn a model setting of "auto" into (cpu_model, gpu_model)[has a GPU]."""
    if (name or "").strip().lower() != "auto":
        return name
    cpu_model, gpu_model = choices
    return gpu_model if has_gpu(device_setting) else cpu_model


def models_needed(mod, settings) -> list[tuple[str, str]]:
    """(name, kind) of every model a mode will load with these settings.

    Each mode lists the settings that name a model: MODELS = [("model", "hf")].
    Reading the names from the settings means a model changed in osintml.toml
    is the one that gets downloaded and checked. A setting of "auto" becomes the
    mode's CPU or GPU choice (AUTO_MODELS), for the computer this runs on.
    """
    get = settings.get if isinstance(settings, dict) else lambda k, d=None: getattr(settings, k, d)
    auto = getattr(mod, "AUTO_MODELS", {})
    needed = []
    for key, kind in getattr(mod, "MODELS", []):
        name = get(key, "")
        if key in auto:
            name = resolve_model(name, auto[key], get("device", "auto"))
        if name and (name, kind) not in needed:
            needed.append((name, kind))
    return needed


# ----------------------------------------------------------------------------
# Sentence embeddings (ported from the lab tools), with an on-disk cache
# ----------------------------------------------------------------------------
_EMBEDDERS = {}


def embedding_cache_dir(cache_dir: str = "", enabled: bool = True) -> Path | None:
    """Where embeddings are saved: cache_dir/embeddings, or the user cache folder."""
    if not enabled:
        return None
    if cache_dir:
        return Path(cache_dir).expanduser() / "embeddings"
    from platformdirs import user_cache_dir
    return Path(user_cache_dir("osintml", appauthor=False)) / "embeddings"


def load_embedder(model_name: str, device_setting: str = "auto"):
    require("sentence_transformers", "nlp")
    key = (model_name, device_setting)
    if key not in _EMBEDDERS:
        quiet_hf()
        device = resolve_device(device_setting)
        from sentence_transformers import SentenceTransformer
        try:
            _EMBEDDERS[key] = SentenceTransformer(model_name, device=device)
        except Exception as e:  # noqa: BLE001
            if os.environ.get("HF_HUB_OFFLINE") == "1" and not model_is_downloaded(model_name):
                die(f"Embedding model '{model_name}' is not downloaded and osintml is "
                    f"working offline.\n       Run once while online to download it.")
            die(f"Could not load embedding model '{model_name}'. The first run needs "
                f"internet to download it.\n       Details: {e}")
    return _EMBEDDERS[key]


def embedding_cache_key(texts, model_name: str) -> str:
    import hashlib
    return hashlib.md5("\n".join([model_name, *texts]).encode("utf-8")).hexdigest()[:16]


def embed_texts(texts, model_name: str, cache_folder: Path | None = None,
                device_setting: str = "auto"):
    """Turn texts into meaning-vectors. Results are cached so re-runs are instant."""
    import time

    import numpy as np

    from .console import say
    texts = [str(t) for t in texts]
    cache = (Path(cache_folder) / f"{embedding_cache_key(texts, model_name)}.npy"
             if cache_folder else None)
    if cache and cache.exists():
        say(f"Re-using saved embeddings ({cache})")
        return np.load(cache)
    model = load_embedder(model_name, device_setting)
    start = time.time()
    vectors = model.encode(texts, batch_size=64, normalize_embeddings=True,
                           show_progress_bar=len(texts) > 2000, convert_to_numpy=True)
    say(f"Embedded {len(texts):,} texts in {time.time() - start:.1f} seconds")
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, vectors)
    return vectors


def embed_for(cfg, texts, model_name: str | None = None):
    """embed_texts() with the cache and device from the settings."""
    return embed_texts(texts, model_name or cfg.model,
                       embedding_cache_dir(cfg.cache_dir, cfg.embedding_cache), cfg.device)


def model_revision(name: str) -> str:
    """The exact version of a model on this computer, for reports.

    spaCy models are Python packages (their package version); Hugging Face models
    are a commit in the hub cache (its first 12 characters).
    """
    from importlib.metadata import PackageNotFoundError, version
    try:
        return f"package {version(name)}"
    except (PackageNotFoundError, ValueError):
        pass
    if Path(name).expanduser().is_dir():
        return f"local folder {Path(name).expanduser().resolve()}"
    folder = hub_cache() / ("models--" + name.replace("/", "--"))
    ref = folder / "refs" / "main"
    if ref.is_file():
        return f"commit {ref.read_text(encoding='utf-8').strip()[:12]}"
    snapshots = sorted(p.name for p in folder.glob("snapshots/*"))
    if snapshots:
        return f"commit {snapshots[-1][:12]}"
    if dataset_is_downloaded(name):
        return "downloaded dataset"
    return "not downloaded"


# ----------------------------------------------------------------------------
# Registry across modes, and install checks (used by models, doctor, triage)
# ----------------------------------------------------------------------------
def registry(builtin: dict, file_cfg: dict | None = None, mode_names=None) -> list[dict]:
    """Every model the modes need with the current settings.

    Returns [{"name", "kind", "modes": [...]}], one entry per model.
    """
    from .config import settings_for
    from .modes import load_modes
    entries: dict = {}
    for mod in load_modes():
        if mode_names and mod.NAME not in mode_names:
            continue
        for name, kind in models_needed(mod, settings_for(mod.NAME, builtin, file_cfg)):
            entry = entries.setdefault((name, kind), {"name": name, "kind": kind, "modes": []})
            entry["modes"].append(mod.NAME)
    return list(entries.values())


def spacy_package_dir(name: str) -> Path | None:
    import importlib.util
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations)))


def is_installed(name: str, kind: str) -> bool:
    if kind in ("hf", "st"):
        return model_is_downloaded(name)
    if kind == "spacy":
        return Path(name).expanduser().is_dir() or spacy_package_dir(name) is not None
    if kind == "hf-dataset":
        return dataset_is_downloaded(name)
    return False


def folder_size(path: Path) -> int:
    total = 0
    for p in Path(path).rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def model_folder(name: str, kind: str) -> Path | None:
    """Where a model lives on this computer (None if not downloaded)."""
    if not is_installed(name, kind):
        return None
    if Path(name).expanduser().is_dir():
        return Path(name).expanduser()
    if kind in ("hf", "st"):
        return hub_cache() / ("models--" + name.replace("/", "--"))
    if kind == "spacy":
        return spacy_package_dir(name)
    if kind == "hf-dataset":
        cache = os.environ.get("HF_DATASETS_CACHE") or os.path.join(hf_home(), "datasets")
        return Path(cache) / name.replace("/", "___")
    return None


def human_size(n: int | None) -> str:
    if n is None:
        return ""
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:,.0f} {unit}" if unit in ("B", "KB") else f"{n:,.1f} {unit}"
        n /= 1024
    return ""


def install_hint(name: str, kind: str) -> str:
    return f"osintml models download {name}" + ("" if kind != "hf-dataset" else " --kind hf-dataset")
