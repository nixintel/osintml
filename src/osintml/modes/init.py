"""init - write a commented osintml.toml with every setting and its default."""

from __future__ import annotations

from pathlib import Path

from rich.markup import escape

from .. import config
from ..config import CONFIG_NAME, defaults_text
from ..console import console, die

NAME = "init"
HELP = "Write osintml.toml so you can change the default settings"
DESCRIPTION = """\
Writes every setting, with its default value and a comment, to osintml.toml.
Edit the file, and osintml uses your values from then on when run in this folder.
Command-line options still override the file for a single run.

EXAMPLES
  osintml init                 write ./osintml.toml
  osintml init --user          write it to your user config folder (used everywhere)
  osintml init my.toml         write it elsewhere; use it with --config my.toml
"""
DATA = False


def add_arguments(p):
    p.add_argument("path", nargs="?", default="", help=f"where to write (default: ./{CONFIG_NAME})")
    p.add_argument("--user", action="store_true",
                   help="write to your user config folder, used from any folder")
    p.add_argument("--force", action="store_true", help="overwrite an existing file")


def run(cfg):
    if cfg.path and cfg.user:
        die("Give a path or --user, not both.")
    target = config.user_config_path() if cfg.user else Path(cfg.path or CONFIG_NAME).expanduser()
    if target.exists() and not cfg.force:
        die(f"{target} already exists. Use --force to overwrite it.")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(defaults_text(), encoding="utf-8")
    console.print(f"[green]Wrote[/green] {escape(str(target.resolve()))}")
    if cfg.path and Path(cfg.path).name != CONFIG_NAME:
        console.print(f"Use it with:  osintml MODE --config {escape(cfg.path)}")
    else:
        console.print("Edit it to change the defaults. Options on the command line still win.")
