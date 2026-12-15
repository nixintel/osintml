"""doctor - check this computer can run osintml, and say exactly how to fix what can't."""

from __future__ import annotations

import os
import platform
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from rich.markup import escape

from ..config import output_path
from ..console import CPU_TORCH, console, install_commands
from ..models import (
    embedding_cache_dir,
    hub_cache,
    human_size,
    is_installed,
    model_revision,
    registry,
)

NAME = "doctor"
HELP = "Check this computer is ready: Python, packages, models, memory, disk, folders"
DESCRIPTION = """\
Runs a set of checks and prints a fix for each problem. Exit code 0 when
nothing failed (warnings are allowed), 1 otherwise, so it can be scripted.

EXAMPLES
  osintml doctor
  osintml doctor --mode selectors classify     # only what these modes need
"""
DATA = False
MIN_PYTHON = (3, 10)
MIN_RAM_GB = 4
MIN_FREE_DISK_GB = 5
CPU_INDEX = "https://download.pytorch.org/whl/cpu"
# package to import -> (name on PyPI, which osintml extra installs it, modes that need it)
OPTIONAL = {
    "torch": ("torch", None, "classify, sentiment, test-model, search, campaigns, topics, train"),
    "transformers": ("transformers", "nlp", "classify, sentiment, test-model"),
    "sentence_transformers": ("sentence-transformers", "nlp",
                              "search, campaigns, topics, train/apply (embeddings)"),
    "sklearn": ("scikit-learn", "nlp", "train, apply, topics, test-model"),
    "joblib": ("joblib", "nlp", "train, apply"),
    "datasets": ("datasets", "nlp", "test-model --dataset"),
    "spacy": ("spacy", "ner", "entities, selectors --ner"),
}
CORE = {"pandas": "pandas", "rich": "rich", "platformdirs": "platformdirs",
        "openpyxl": "openpyxl"}


@dataclass
class Check:
    status: str      # "ok", "warn" or "fail"
    title: str
    detail: str = ""
    fix: str = ""


def add_arguments(p):
    p.add_argument("--mode", nargs="+", metavar="MODE",
                   help="only check what these modes need (default: all)")
    p.add_argument("--output-dir", help="output folder to check (default: from your settings)")


# ----------------------------------------------------------------------------
def _version(package):
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _importable(module):
    import importlib.util
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def total_ram_bytes() -> int | None:
    """Physical memory, without needing psutil."""
    try:
        import psutil
        return int(psutil.virtual_memory().total)
    except ImportError:
        pass
    if sys.platform == "win32":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys)
        return None
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def existing_parent(path: Path) -> Path:
    path = Path(path).expanduser().resolve()
    while not path.exists() and path.parent != path:
        path = path.parent
    return path


# ----------------------------------------------------------------------------
def check_python():
    v = sys.version_info
    text = f"Python {platform.python_version()} ({sys.executable})"
    if v[:2] >= MIN_PYTHON:
        return [Check("ok", text)]
    return [Check("fail", text, f"osintml needs Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer",
                  "Install a newer Python from https://www.python.org and reinstall osintml")]


def check_packages(wanted_modes):
    checks = []
    for module, package in CORE.items():
        v = _version(package)
        checks.append(Check("ok", f"{package} {v}") if v and _importable(module) else
                      Check("fail", f"{package} is missing", "osintml cannot run without it",
                            "pip install --force-reinstall osintml"))
    for module, (package, extra, used_by) in OPTIONAL.items():
        if wanted_modes and not any(m in used_by for m in wanted_modes):
            continue
        v = _version(package)
        if v and _importable(module):
            checks.append(Check("ok", f"{package} {v}"))
        elif module == "torch":
            checks.append(Check("warn", "PyTorch is not installed", f"needed by: {used_by}",
                                CPU_TORCH))
        else:
            checks.append(Check("warn", f"{package} is not installed", f"needed by: {used_by}",
                                "\n".join(install_commands(extra))))
    return checks


def gpu_only_packages() -> list[str]:
    """Installed packages that only PyTorch's GPU build needs (nvidia-*, cuda-*, triton).

    Read from PyTorch's own requirements, because the list changes between versions.
    Uninstalling or replacing torch leaves them behind, and they are most of the download.
    """
    from importlib.metadata import PackageNotFoundError, requires
    found, queue, seen = [], ["torch"], set()
    while queue:
        package = queue.pop()
        if package in seen:
            continue
        seen.add(package)
        try:
            needs = requires(package) or []
        except PackageNotFoundError:
            continue
        if package != "torch":
            found.append(package)
        names = (re.match(r"[\w.-]+", n).group().lower().replace("_", "-") for n in needs)
        queue += [n for n in names if n == "triton" or n.startswith(("nvidia-", "cuda-"))]
    return sorted(found)


def cpu_switch_commands() -> list[str]:
    """Commands that replace the GPU build with the same version of the CPU build."""
    # torchvision and torchaudio must match torch's build, so they move with it
    torch_packages = {p: v.split("+")[0] for p in ("torch", "torchvision", "torchaudio")
                      if (v := _version(p))}
    pins = " ".join(f"{p}=={v}" for p, v in torch_packages.items())
    return [f"pip uninstall -y {' '.join([*torch_packages, *gpu_only_packages()])}",
            f"pip install {pins} --index-url {CPU_INDEX}"]


def check_torch():
    if not _importable("torch"):
        return []
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        return [Check("fail", "PyTorch is installed but does not load", str(e),
                      f"pip install --force-reinstall torch --index-url {CPU_INDEX}")]
    cuda_build = torch.version.cuda
    if cuda_build is None:
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return [Check("ok", "PyTorch can use the Apple GPU (mps)")]
        return [Check("ok", "PyTorch CPU build", "models run on the CPU")]
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        return [Check("ok", f"PyTorch CUDA {cuda_build} build, GPU found: {name}",
                      "models run on the GPU (device = auto)")]
    return [Check("warn", f"PyTorch CUDA {cuda_build} build, but no usable GPU",
                  "models run on the CPU; the GPU build is a much bigger download for nothing",
                  "If this computer has no NVIDIA GPU, switch to the CPU build:\n"
                  + "\n".join(cpu_switch_commands()))]


def check_models(cfg, wanted_modes):
    entries = registry(cfg._builtin, cfg._file_cfg, wanted_modes)
    checks = []
    for e in entries:
        used = ", ".join(e["modes"])
        if is_installed(e["name"], e["kind"]):
            checks.append(Check("ok", f"model {e['name']}",
                                f"{model_revision(e['name'])}; used by {used}"))
        else:
            fix = (f"osintml models download --mode {e['modes'][0]}" if len(e["modes"]) == 1
                   else f"osintml models download {e['name']}")
            checks.append(Check("fail", f"model {e['name']} is not downloaded",
                                f"needed by {used}; without it they need internet on first run",
                                f"While online:  {fix}   (or all:  osintml models download --all)"))
    return checks


def check_memory():
    ram = total_ram_bytes()
    if ram is None:
        return [Check("warn", "Could not measure memory")]
    gb = ram / 1024 ** 3
    if gb >= MIN_RAM_GB:
        return [Check("ok", f"Memory {gb:.1f} GB")]
    return [Check("warn", f"Memory {gb:.1f} GB (less than {MIN_RAM_GB} GB)",
                  "large models may run out of memory",
                  "Use smaller batches (--batch-size 4) and fewer posts (--max-posts), or the "
                  "faster models listed in osintml.toml")]


def check_disk():
    cache = hub_cache()
    free = shutil.disk_usage(existing_parent(cache)).free
    detail = f"{human_size(free)} free where models are saved ({cache})"
    if free >= MIN_FREE_DISK_GB * 1024 ** 3:
        return [Check("ok", "Disk space", detail)]
    return [Check("warn", "Low disk space", detail,
                  f"Free at least {MIN_FREE_DISK_GB} GB, or move the model cache by setting "
                  f"HF_HOME to a folder on a bigger disk")]


def check_writable(folder: Path, what: str):
    folder = Path(folder).expanduser()
    created = not folder.exists()
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=folder, prefix=".osintml-check-"):
            pass
        return [Check("ok", f"{what} is writable", str(folder.resolve()))]
    except OSError as e:
        return [Check("fail", f"{what} is not writable", f"{folder}: {e}",
                      f"Choose another folder with --output-dir, or fix the permissions of {folder}")]
    finally:
        if created:
            try:
                folder.rmdir()
            except OSError:
                pass


def check_settings(cfg):
    from ..config import check_unknown
    source = getattr(cfg, "_config_file", None)
    if not source:
        return [Check("ok", "Settings: built-in defaults", "run  osintml init  to customise")]
    problems = check_unknown(cfg._file_cfg, cfg._builtin, source) if cfg._file_cfg else []
    if problems:
        return [Check("warn", f"Settings: {source}", f"{len(problems)} unknown setting(s), "
                      f"see the warnings above", "Fix the typos, or compare with  osintml init "
                      "--force other.toml")]
    return [Check("ok", f"Settings: {source}")]


def check_offline():
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        return [Check("warn", "HF_HUB_OFFLINE=1 is set", "nothing can be downloaded",
                      "That is fine on an offline computer; unset it to download models")]
    return []


# ----------------------------------------------------------------------------
SYMBOL = {"ok": "[green]✔[/green]", "warn": "[yellow]![/yellow]", "fail": "[red]✖[/red]"}


def run(cfg):
    from . import load_modes
    names = {m.NAME for m in load_modes()}
    wanted = cfg.mode or []
    unknown = [m for m in wanted if m not in names]
    if unknown:
        from ..console import die
        die(f"Unknown mode(s): {', '.join(unknown)}")
    output_dir = output_path("x", cfg.output_dir).parent

    checks = [*check_python(), *check_packages(wanted), *check_torch(),
              *check_models(cfg, wanted), *check_memory(), *check_disk(),
              *check_writable(output_dir, "Output folder"),
              *check_settings(cfg), *check_offline()]
    cache = embedding_cache_dir(cfg.cache_dir, cfg.embedding_cache)
    if cache:
        checks += check_writable(cache.parent, "Embedding cache folder")

    console.print(f"[bold]osintml doctor[/bold]  ({platform.system()} {platform.release()}, "
                  f"{platform.machine()})\n")
    for c in checks:
        console.print(f" {SYMBOL[c.status]} {escape(c.title)}"
                      + (f"  [dim]{escape(c.detail)}[/dim]" if c.detail else ""))
        if c.fix and c.status != "ok":
            first, *rest = c.fix.split("\n")
            # soft_wrap: no line breaks added, so long commands can be copied whole
            console.print(f"     [cyan]fix:[/cyan] {escape(first)}", soft_wrap=True)
            for line in rest:
                console.print(f"          {escape(line)}", soft_wrap=True)
    fails = sum(c.status == "fail" for c in checks)
    warns = sum(c.status == "warn" for c in checks)
    console.print()
    if fails:
        console.print(f"[red]{fails} problem(s)[/red], {warns} warning(s). Fix the problems above.")
    elif warns:
        console.print(f"[green]Ready.[/green] {warns} warning(s) worth a look.")
    else:
        console.print("[green]Everything looks good.[/green]")
    from . import Result
    return Result(exit_code=1 if fails else 0)
