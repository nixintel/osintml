"""Command line: `osintml <mode> [options]`.

Settings are merged before parsing (built-in < osintml.toml < command line):
each mode's parser gets the merged file settings as its defaults, so the
parsed namespace IS the effective config, and --help shows the real defaults.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .config import (
    builtin_defaults,
    check_ranges,
    check_unknown,
    find_config_file,
    load_file,
    output_path,
    settings_for,
)
from .console import OsintmlError, error, say, use_utf8_output
from .modes import load_modes


class RootHelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Lists subcommands as one aligned table.

    argparse indents them under a redundant metavar line, but leaves that indent out of the
    column width, so the longest names push their descriptions onto the next line.
    """

    def _format_action(self, action):
        if isinstance(action, argparse._SubParsersAction):
            return "".join(self._format_action(a) for a in action._get_subactions())
        return super()._format_action(action)


class HelpFormatter(RootHelpFormatter, argparse.ArgumentDefaultsHelpFormatter):
    pass


AUTO_REPORT = "<mode>_report.html"

ROOT_DESCRIPTION = """\
Machine learning tools for OSINT. Run  osintml  on its own for a guided menu, or pick a mode:

  osintml MODE --help        options for one mode
  osintml init               write osintml.toml to change the defaults
"""


def add_common_arguments(p):
    """Options shared by every mode that reads a file of posts."""
    g = p.add_argument_group("input and output")
    g.add_argument("input", nargs="?", default="",
                   help="file of posts: CSV, TSV, Excel, JSON/JSONL (incl. Telegram), TXT")
    g.add_argument("--text-column", help="column holding the post text")
    g.add_argument("--account-column", help="column saying who posted ('' if none)")
    g.add_argument("--time-column", help="column saying when it was posted ('' if none)")
    g.add_argument("--max-posts", type=int, help="analyse at most this many rows (0 = all)")
    g.add_argument("--sample", action=argparse.BooleanOptionalAction,
                   help="with --max-posts: pick rows at random (--no-sample = the first ones)")
    g.add_argument("--output", help="main output file (.csv, .tsv, .xlsx, .json, .jsonl)")
    g.add_argument("--output-dir", help="folder for output file names without a folder")
    g.add_argument("--report", nargs="?", const=AUTO_REPORT, metavar="FILE.html",
                   help="also write an HTML report (no FILE = MODE_report.html)")
    g.add_argument("--offline", action="store_const", const=True,
                   help="never go online (models must be downloaded)")
    g.add_argument("--online", dest="offline", action="store_const", const=False,
                   help="check online for model updates even if downloaded")


def build_parser(builtin: dict, file_cfg: dict):
    root = argparse.ArgumentParser(prog="osintml", description=ROOT_DESCRIPTION,
                                   formatter_class=RootHelpFormatter)
    root.add_argument("--version", action="version", version=f"osintml {__version__}")
    sub = root.add_subparsers(dest="command", metavar="MODE", title="modes")
    for mod in load_modes():
        description = mod.HELP + ("\n\n" + mod.DESCRIPTION if getattr(mod, "DESCRIPTION", "")
                                  else "")
        p = sub.add_parser(mod.NAME, help=mod.HELP, description=description,
                           formatter_class=HelpFormatter)
        if getattr(mod, "DATA", False):
            add_common_arguments(p)
        mod.add_arguments(p)
        p.add_argument("--config", metavar="PATH", default=argparse.SUPPRESS,
                       help="settings file (default: ./osintml.toml, then your user config)")
        p.set_defaults(**settings_for(mod.NAME, builtin, file_cfg))
        p.set_defaults(_module=mod)
    return root


def pre_parse_config(argv) -> str | None:
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--config")
    known, _ = pre.parse_known_args(argv)
    return known.config


def file_sha256(path) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def public_settings(cfg) -> dict:
    return {k: v for k, v in vars(cfg).items() if not k.startswith("_")}


def write_outputs(mod, cfg, result) -> list[Path]:
    """Write each frame of the Result to the file named by its output setting."""
    written = []
    for name, df in result.frames.items():
        key = getattr(mod, "OUTPUTS", {}).get(name)
        filename = getattr(cfg, key, "") if key else f"{name}.csv"
        if df is None or not filename:
            continue
        from .io import write_table
        written.append(write_table(df, output_path(filename, cfg.output_dir)))
    return written


def check_output_names(mod, cfg):
    """Refuse an output file name before the run, not after minutes of work."""
    from .io import check_table_name
    for key in getattr(mod, "OUTPUTS", {}).values():
        if getattr(cfg, key, ""):
            check_table_name(getattr(cfg, key))


def command_line(argv) -> str:
    import shlex
    return "osintml " + shlex.join(argv)


def input_info(cfg, result) -> dict:
    path = str(getattr(cfg, "input", "") or "")
    return {"path": path, "sha256": file_sha256(path) if path else None,
            "rows_analysed": result.rows_in}


def report_path(mod, cfg) -> Path | None:
    name = getattr(cfg, "report", "") or ""
    if not name:
        return None
    if name == AUTO_REPORT:
        name = f"{mod.NAME}_report.html"
    path = output_path(name, cfg.output_dir)
    if path.suffix.lower() not in (".html", ".htm"):
        path = path.with_suffix(path.suffix + ".html")
    return path


def write_report(mod, cfg, result, path: Path, outputs, argv) -> Path:
    from .report import build_report
    page = build_report(
        mode=mod.NAME, title=f"osintml {mod.NAME}: {Path(str(cfg.input)).name or 'report'}",
        command=command_line(argv), version=__version__, input_info=input_info(cfg, result),
        sections=result.summary, models=result.models_used, settings=public_settings(cfg),
        outputs=[str(p) for p in outputs], config_file=getattr(cfg, "_config_file", None),
        folder=path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    say(f"Saved report to {path.resolve()}")
    return path


def write_run_config(mod, cfg, result, written, argv) -> Path | None:
    """Save the effective settings next to the outputs, so a result can be reproduced."""
    if not written:
        return None
    main_output = written[0]
    path = main_output.with_name(main_output.stem + "_run_config.json")
    record = {
        "osintml_version": __version__,
        "mode": mod.NAME,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": command_line(argv),
        "config_file": getattr(cfg, "_config_file", None),
        "input": input_info(cfg, result),
        "models_used": result.models_used,
        "outputs": [str(p) for p in written],
        "settings": public_settings(cfg),
    }
    path.write_text(json.dumps(record, indent=2, default=str, ensure_ascii=False),
                    encoding="utf-8")
    say(f"Saved run settings to {path.resolve()}")
    return path


def run_cli(argv) -> int:
    builtin = builtin_defaults()
    config_file = find_config_file(pre_parse_config(argv))
    file_cfg = load_file(config_file) if config_file else {}
    if file_cfg:
        check_unknown(file_cfg, builtin, str(config_file))

    if not argv and sys.stdin.isatty() and sys.stdout.isatty():
        from .menu import run_menu
        return run_menu()
    parser = build_parser(builtin, file_cfg)
    cfg = parser.parse_args(argv)
    if not cfg.command:
        parser.print_help()
        return 0

    mod = cfg._module
    cfg._config_file = str(config_file) if config_file else None
    cfg._builtin, cfg._file_cfg = builtin, file_cfg      # for modes that use other modes
    check_ranges(cfg)
    check_output_names(mod, cfg)
    result = mod.run(cfg)
    if result is None:
        return 0
    if getattr(mod, "DATA", False):
        written = write_outputs(mod, cfg, result) + [Path(f) for f in result.files]
        report = report_path(mod, cfg)
        run_config = write_run_config(mod, cfg, result,
                                      written + ([report] if report else []), argv)
        if report:
            write_report(mod, cfg, result, report,
                         written + ([run_config] if run_config else []), argv)
    return result.exit_code


def main(argv=None) -> int:
    use_utf8_output()
    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        return run_cli(argv)
    except OsintmlError as e:
        error(str(e))
        return 1
    except KeyboardInterrupt:
        error("Stopped.")
        return 130
