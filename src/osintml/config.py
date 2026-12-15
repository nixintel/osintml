"""Settings: built-in defaults.toml, an optional osintml.toml, then the command line.

Precedence (later wins): built-in [common] < built-in [mode] < file [common]
< file [mode] < command-line options. A table-valued setting such as
[selectors.patterns] in the file replaces the built-in one as a whole.
"""

from __future__ import annotations

import sys
from importlib import resources
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

from .console import die, needs_utf8, warn

CONFIG_NAME = "osintml.toml"


def defaults_text() -> str:
    return resources.files("osintml").joinpath("defaults.toml").read_text(encoding="utf-8")


def builtin_defaults() -> dict:
    return tomllib.loads(defaults_text())


def user_config_path() -> Path:
    from platformdirs import user_config_dir
    return Path(user_config_dir("osintml", appauthor=False)) / CONFIG_NAME


def find_config_file(explicit: str | None = None) -> Path | None:
    """--config PATH, else ./osintml.toml, else the user config folder, else None."""
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_file():
            die(f"Config file not found: {explicit}")
        return p
    for p in (Path(CONFIG_NAME), user_config_path()):
        if p.is_file():
            return p
    return None


def load_file(path: Path) -> dict:
    try:
        with needs_utf8(path):
            return tomllib.loads(Path(path).read_text(encoding="utf-8-sig"))
    except tomllib.TOMLDecodeError as e:
        die(f"Could not read {path}: {e}\n"
            f"       Fix the line mentioned, or run  osintml init --force  for a fresh copy.")


def check_unknown(file_cfg: dict, builtin: dict, source: str = CONFIG_NAME) -> list[str]:
    """Warn about sections and keys the program does not know (usually typos)."""
    problems = []
    for section, values in file_cfg.items():
        if section not in builtin:
            problems.append(f"{source}: unknown section [{section}]")
            continue
        if not isinstance(values, dict):
            problems.append(f"{source}: '{section}' should be a [section]")
            continue
        known = set(builtin[section]) | set(builtin.get("common", {}))
        for key in values:
            if key not in known:
                problems.append(f"{source}: unknown setting '{key}' in [{section}]")
    for p in problems:
        warn(p)
    return problems


def settings_for(mode: str, builtin: dict, file_cfg: dict | None = None) -> dict:
    """Merge the layers for one mode (everything except the command line)."""
    file_cfg = file_cfg or {}
    merged: dict = {}
    for layer in (builtin.get("common", {}), builtin.get(mode, {}),
                  file_cfg.get("common", {}), file_cfg.get(mode, {})):
        if isinstance(layer, dict):
            merged.update(layer)
    return merged


# Settings that are a score, probability or similarity: they only make sense from 0 to 1.
FRACTION_SETTINGS = ("threshold", "min_score", "duplicate_similarity", "similarity")


def check_ranges(cfg):
    """Stop on a 0-1 setting outside 0-1, from the command line or a settings file."""
    for name in FRACTION_SETTINGS:
        value = getattr(cfg, name, None)
        if value is None:
            continue
        option = "--" + name.replace("_", "-")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            die(f"{option} must be a number between 0 and 1, not {value!r}")
        if not 0 <= value <= 1:
            die(f"{option} must be between 0 and 1, not {value}\n"
                f"       (check the command line, or {name} in osintml.toml)")


def output_path(name: str, output_dir: str) -> Path:
    """A bare file name goes in output_dir; a path with a folder is used as given."""
    if not name:
        return Path()
    if "/" in name or "\\" in name or Path(name).is_absolute():
        return Path(name).expanduser()
    return Path(output_dir or ".") / name
