"""models - list, download, export and import the models osintml uses.

export/import move models to a computer without internet (an air-gapped
lab): Hugging Face models are copied from the hub cache; spaCy models are
Python packages and are copied from site-packages, so no network is needed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import sysconfig
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath

from rich.markup import escape

from .. import __version__
from ..console import console, die, heading, note, require, say, warn
from ..models import (
    KINDS,
    folder_size,
    hf_home,
    hub_cache,
    human_size,
    is_installed,
    model_folder,
    model_revision,
    registry,
)
from ..options import add_list_option

NAME = "models"
HELP = "List, download, export and import the models osintml uses (offline / air-gapped use)"
DESCRIPTION = """\
The models each mode uses come from your settings, so a model you change in
osintml.toml is the one listed and downloaded.

EXAMPLES
  osintml models --list
  osintml models download --all                 # everything, while online
  osintml models download --mode classify       # just what classify needs
  osintml models download en_core_web_md        # one model by name
  osintml models export models.zip              # copy downloaded models to a zip...
  osintml models import models.zip              # ...and install them on the offline computer

Only import bundles you made yourself or trust: a bundle can contain spaCy
packages, which are Python code.
"""
DATA = False
BUNDLE_FORMAT = 1
# Files a model repository may hold that osintml never loads (other frameworks).
IGNORE_PATTERNS = ["*.onnx", "onnx/*", "openvino/*", "*.h5", "*.msgpack", "*.ot", "tf_model*",
                   "flax_model*", "*.tflite", "coreml/*", "*.mlmodel", "*.gguf"]


def add_arguments(p):
    add_list_option(p, "show each model, whether it is downloaded and its size, then exit")
    p.add_argument("--mode", nargs="+", metavar="MODE",
                   help="with --list: only the models these modes use")
    actions = p.add_subparsers(dest="action", metavar="ACTION", title="actions")
    # "models list" is the older spelling of --list. No help text, so --help leaves it out.
    ls = actions.add_parser("list")
    ls.add_argument("--mode", nargs="+", metavar="MODE", default=argparse.SUPPRESS,
                    help="only the models these modes use")
    dl = actions.add_parser("download", help="download models (needs internet)")
    dl.add_argument("names", nargs="*", metavar="NAME", help="models to download by name")
    dl.add_argument("--all", action="store_true", help="every model any mode uses")
    dl.add_argument("--mode", nargs="+", metavar="MODE", help="the models these modes use")
    dl.add_argument("--kind", choices=list(KINDS),
                    help="what a NAME is, if it is not one osintml already knows")
    dl.add_argument("--dataset-config", default="", help="sub-set for a hf-dataset NAME")
    dl.add_argument("--update", action="store_true",
                    help="download again even if already there (gets the latest version)")
    ex = actions.add_parser("export", help="copy downloaded models into a .zip or a folder")
    ex.add_argument("path", help="a .zip file or a folder to create")
    ex.add_argument("--mode", nargs="+", metavar="MODE", help="only the models these modes use")
    ex.add_argument("--force", action="store_true", help="overwrite an existing file")
    im = actions.add_parser("import", help="install models from an exported .zip or folder")
    im.add_argument("path", help="the .zip file or folder made by  osintml models export")
    im.add_argument("--force", action="store_true", help="overwrite files that already exist")


def run(cfg):
    if cfg._list:
        return list_models(cfg)
    if not cfg.action:
        die("Say what to do: --list, download, export or import.\n"
            "       See the options with:  osintml models --help")
    {"list": list_models, "download": download, "export": export,
     "import": import_bundle}[cfg.action](cfg)


def entries_for(cfg, modes=None):
    known = {m: True for m in _mode_names()}
    unknown = [m for m in (modes or []) if m not in known]
    if unknown:
        die(f"Unknown mode(s): {', '.join(unknown)}. Modes with models: "
            f"{', '.join(m for m in known)}")
    return registry(cfg._builtin, cfg._file_cfg, modes)


def _mode_names():
    from . import load_modes
    return [m.NAME for m in load_modes() if getattr(m, "MODELS", None)]


# ----------------------------------------------------------------------------
def list_models(cfg):
    entries = entries_for(cfg, cfg.mode)
    console.print("[bold]Models used with your current settings[/bold]\n")
    missing = 0
    for e in entries:
        here = is_installed(e["name"], e["kind"])
        missing += not here
        folder = model_folder(e["name"], e["kind"]) if here else None
        mark = "[green]✔[/green]" if here else "[red]✖[/red]"
        details = [KINDS[e["kind"]], "used by " + ", ".join(e["modes"])]
        details += ([human_size(folder_size(folder)), model_revision(e["name"])] if folder
                    else ["not downloaded"])
        console.print(f" {mark} {escape(e['name'])}")
        console.print(f"     [dim]{escape(' · '.join(details))}[/dim]")
    say(f"\nHugging Face cache: {hub_cache()}")
    if missing:
        say(f"{missing} not downloaded. While online, run:  osintml models download --all")


# ----------------------------------------------------------------------------
def download_hf(name: str) -> None:
    require("huggingface_hub", "nlp")
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        die("HF_HUB_OFFLINE=1 is set in your environment, so nothing can be downloaded.\n"
            "       Unset it, then run this again.")
    from huggingface_hub import list_repo_files, snapshot_download
    from huggingface_hub.file_download import are_symlinks_supported
    cache = hub_cache()
    cache.mkdir(parents=True, exist_ok=True)
    # Windows without Developer Mode cannot make symlinks. Check once, before the
    # parallel downloads start, so they all copy files instead of racing the check.
    are_symlinks_supported(str(cache))
    try:
        files = list_repo_files(name)
    except Exception as e:  # noqa: BLE001
        die(f"Could not find '{name}' on Hugging Face. Check the name and your internet "
            f"connection.\n       Details: {e}")
    ignore = list(IGNORE_PATTERNS)
    if any(f.endswith(".safetensors") for f in files):   # same weights, older format
        ignore += ["*.bin", "*.pt", "*.pth"]
    for attempt in (1, 2):
        try:
            snapshot_download(name, ignore_patterns=ignore)
            return
        except OSError as e:
            if attempt == 1 and getattr(e, "winerror", None) == 1314:   # symlink privilege
                note("Windows refused a symlink; trying again with copies.")
                continue
            die(f"Could not save '{name}': {e}")
        except Exception as e:  # noqa: BLE001
            die(f"Could not download '{name}'. Check your internet connection.\n"
                f"       Details: {e}")


def download_spacy(name: str) -> None:
    import importlib
    import subprocess
    require("spacy", "ner")
    code = subprocess.call([sys.executable, "-m", "spacy", "download", name])
    importlib.invalidate_caches()
    if code != 0:
        die(f"Could not download spaCy model '{name}'. Check the name and your internet "
            f"connection.")


def download_dataset(name: str, config: str = "") -> None:
    require("datasets", "nlp")
    from datasets import load_dataset
    try:
        load_dataset(name, config or None)
    except Exception as e:  # noqa: BLE001
        die(f"Could not download dataset '{name}'.\n       Details: {e}")


def guess_kind(name: str) -> str:
    """spaCy package names look like en_core_web_sm; everything else is Hugging Face."""
    import re
    if re.fullmatch(r"[a-z]{2,3}_[a-z0-9_]+", name):
        return "spacy"
    return "hf"


def download(cfg):
    wanted = []
    if cfg.all or cfg.mode:
        wanted += [(e["name"], e["kind"]) for e in entries_for(cfg, cfg.mode)]
    if cfg.names:
        known = {e["name"]: e["kind"] for e in entries_for(cfg)}
        wanted += [(n, cfg.kind or known.get(n) or guess_kind(n)) for n in cfg.names]
    if not wanted:
        die("Say what to download: --all, --mode MODE, or a model NAME.\n"
            "       See what is needed with:  osintml models --list")
    done = 0
    for name, kind in dict.fromkeys(wanted):
        if is_installed(name, kind) and not cfg.update:
            say(f"✔ {name} is already downloaded")
            done += 1
            continue
        heading(f"Downloading {name} ({KINDS[kind]})")
        if kind in ("hf", "st"):
            download_hf(name)
        elif kind == "spacy":
            download_spacy(name)
        elif kind == "hf-dataset":
            download_dataset(name, cfg.dataset_config)
        if not is_installed(name, kind):
            die(f"{name} still does not look downloaded. Run  osintml doctor  for details.")
        say(f"✔ {name}")
        done += 1
    console.print(f"\n[green]{done} model(s) ready.[/green] They now work offline.")


# ----------------------------------------------------------------------------
# export / import
# ----------------------------------------------------------------------------
def hf_files(name: str):
    """(file on disk, path in bundle) for the current snapshot of a Hugging Face model."""
    folder = hub_cache() / ("models--" + name.replace("/", "--"))
    ref = folder / "refs" / "main"
    revision = ref.read_text(encoding="utf-8").strip() if ref.is_file() else None
    snapshots = folder / "snapshots"
    if not revision or not (snapshots / revision).is_dir():
        candidates = sorted(snapshots.iterdir()) if snapshots.is_dir() else []
        if not candidates:
            return []
        revision = candidates[-1].name
    base = f"hf/{folder.name}"
    files = [(ref, f"{base}/refs/main")] if ref.is_file() else []
    for f in sorted((snapshots / revision).rglob("*")):
        if f.is_file():
            files.append((f, f"{base}/snapshots/{revision}/{f.relative_to(snapshots / revision).as_posix()}"))
    if not ref.is_file():
        files.append((None, f"{base}/refs/main", revision))
    return files


def spacy_files(name: str):
    """(file on disk, path in bundle) for an installed spaCy package and its dist-info."""
    from importlib.metadata import PackageNotFoundError, distribution
    try:
        dist = distribution(name)
    except PackageNotFoundError:
        return []
    files = []
    for f in dist.files or []:
        if "__pycache__" in f.parts:
            continue
        src = Path(dist.locate_file(f))
        if src.is_file():
            files.append((src, f"spacy/{PurePosixPath(*f.parts)}"))
    return files


def dataset_files(name: str):
    folder = model_folder(name, "hf-dataset")
    if not folder:
        return []
    return [(f, f"datasets/{folder.name}/{f.relative_to(folder).as_posix()}")
            for f in sorted(folder.rglob("*")) if f.is_file()]


def export(cfg):
    dest = Path(cfg.path).expanduser()
    if dest.exists() and not cfg.force:
        die(f"{dest} already exists. Use --force to overwrite it.")
    entries = entries_for(cfg, cfg.mode)
    collected, manifest = [], {"format": BUNDLE_FORMAT, "osintml_version": __version__,
                               "created": datetime.now().isoformat(timespec="seconds"),
                               "spacy_version": _version("spacy"), "models": []}
    for e in entries:
        name, kind = e["name"], e["kind"]
        if not is_installed(name, kind):
            warn(f"{name} is not downloaded here, so it is left out. "
                 f"Run  osintml models download {name}  first.")
            continue
        files = {"hf": hf_files, "st": hf_files, "spacy": spacy_files,
                 "hf-dataset": dataset_files}[kind](name)
        if not files:
            warn(f"Could not find the files for {name}; left out.")
            continue
        collected += files
        manifest["models"].append({"name": name, "kind": kind, "modes": e["modes"],
                                   "version": model_revision(name)})
    if not manifest["models"]:
        die("Nothing to export: no model is downloaded. Run  osintml models download --all")

    total = 0
    if dest.suffix.lower() == ".zip":
        dest.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as z:
            z.writestr("manifest.json", json.dumps(manifest, indent=2))
            for item in collected:
                if item[0] is None:          # a refs/main file written from a revision name
                    z.writestr(item[1], item[2])
                else:
                    z.write(item[0], item[1])
                    total += item[0].stat().st_size
    else:
        if dest.exists() and cfg.force:
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        for item in collected:
            target = dest / item[1]
            target.parent.mkdir(parents=True, exist_ok=True)
            if item[0] is None:
                target.write_text(item[2], encoding="utf-8")
            else:
                shutil.copyfile(item[0], target)
                total += item[0].stat().st_size
    for m in manifest["models"]:
        say(f"  {m['name']}  ({m['kind']}, {m['version']})")
    console.print(f"[green]Exported {len(manifest['models'])} model(s), "
                  f"{human_size(total)}, to[/green] {dest.resolve()}")
    say(f"On the other computer:  osintml models import {dest.name}")


def _version(package):
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def site_packages_dir() -> Path:
    """Where spaCy model packages are installed: this Python's site-packages."""
    return Path(sysconfig.get_paths()["purelib"])


def datasets_cache() -> Path:
    return Path(os.environ.get("HF_DATASETS_CACHE") or os.path.join(hf_home(), "datasets"))


def safe_relative(name: str) -> PurePosixPath:
    """A bundle path, refusing anything that could write outside the target folder."""
    p = PurePosixPath(name.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts or (p.parts and ":" in p.parts[0]):
        die(f"Refusing a file with an unsafe path in the bundle: {name}")
    return p


def import_bundle(cfg):
    src = Path(cfg.path).expanduser()
    if not src.exists():
        die(f"Not found: {cfg.path}")
    is_zip = src.is_file()
    z = zipfile.ZipFile(src) if is_zip else None
    try:
        names = (z.namelist() if z else
                 [p.relative_to(src).as_posix() for p in src.rglob("*") if p.is_file()])
        if "manifest.json" not in names:
            die(f"{src.name} is not a bundle made by  osintml models export  (no manifest.json).")
        read = (lambda n: z.read(n)) if z else (lambda n: (src / n).read_bytes())
        manifest = json.loads(read("manifest.json"))
        if manifest.get("format") != BUNDLE_FORMAT:
            warn(f"This bundle uses format {manifest.get('format')}; this osintml expects "
                 f"{BUNDLE_FORMAT}. Upgrade osintml if the import fails.")
        bundled_spacy, local_spacy = manifest.get("spacy_version"), _version("spacy")
        if bundled_spacy and local_spacy and bundled_spacy.split(".")[:2] != local_spacy.split(".")[:2]:
            warn(f"The bundle was made with spaCy {bundled_spacy}; this computer has "
                 f"{local_spacy}. spaCy models may refuse to load across versions.")
        roots = {"hf": hub_cache(), "spacy": site_packages_dir(), "datasets": datasets_cache()}
        written = skipped = 0
        for name in names:
            if name == "manifest.json" or name.endswith("/"):
                continue
            rel = safe_relative(name)
            root = roots.get(rel.parts[0])
            if root is None:
                continue
            target = root.joinpath(*rel.parts[1:])
            if target.exists() and not cfg.force:
                skipped += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(read(name))
            written += 1
    finally:
        if z:
            z.close()
    import importlib
    importlib.invalidate_caches()
    for m in manifest.get("models", []):
        ok = is_installed(m["name"], m["kind"])
        say(f"  {'✔' if ok else '✖'} {m['name']}  ({m['kind']})")
    if skipped:
        note(f"{skipped} file(s) were already there and kept (use --force to replace them).")
    console.print(f"[green]Imported {written} file(s).[/green] Check with:  osintml doctor")
