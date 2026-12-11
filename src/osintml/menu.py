"""The guided menu: `osintml` with no arguments.

Asks which job to do, which file, which columns and a few key questions, then
runs exactly the command those answers make (through the normal command-line
code) and prints it, so next time it can be typed directly.
"""

from __future__ import annotations

import argparse
import re

from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Confirm, FloatPrompt, IntPrompt, Prompt
from rich.table import Table
from rich.text import Text

from .config import builtin_defaults, check_unknown, find_config_file, load_file, settings_for
from .console import OsintmlError, console, error, short
from .io import (
    ACCOUNT_COLUMN_GUESSES,
    TEXT_COLUMN_GUESSES,
    TIME_COLUMN_GUESSES,
    data_files,
    guess_column,
    guess_text_column_by_content,
    load_table,
)

# Modes that use the account / time columns, so the menu asks about them.
USES_ACCOUNTS = {"selectors", "campaigns", "triage"}
USES_TIME = {"selectors", "campaigns", "triage"}
NOT_IN_MENU = {"models"}           # offered as "Download all models" instead


# ----------------------------------------------------------------------------
def quote(arg: str) -> str:
    """Quote an argument so the printed command works in bash, PowerShell and cmd."""
    if arg and re.fullmatch(r"[\w@%+=:,./\\-]+", arg):
        return arg
    if '"' in arg:
        return "'" + arg.replace("'", "''") + "'"
    return f'"{arg}"'


def command_text(argv) -> str:
    return "osintml " + " ".join(quote(a) for a in argv)


def actions_for(parser, mode: str) -> dict:
    """dest -> argparse action, for one mode's options."""
    sub = next(a for a in parser._actions if a.dest == "command").choices[mode]
    return {a.dest: a for a in sub._actions if a.option_strings}


def option_args(action, value) -> list[str]:
    """The command-line words that set `action` to `value`."""
    if isinstance(action, argparse.BooleanOptionalAction):
        positive = next(o for o in action.option_strings if not o.startswith("--no-"))
        negative = next(o for o in action.option_strings if o.startswith("--no-"))
        return [positive if value else negative]
    option = action.option_strings[-1]
    if isinstance(value, dict):
        value = [f"{k}={v}" for k, v in value.items()]
    if isinstance(value, (list, tuple)):
        return [option, *map(str, value)]
    return [option, str(value)]


def same(a, b) -> bool:
    if isinstance(a, dict):
        a = [f"{k}={v}" for k, v in a.items()]
    if isinstance(b, dict):
        b = [f"{k}={v}" for k, v in b.items()]
    return a == b


# ----------------------------------------------------------------------------
def pick_job(modes):
    jobs = [m for m in modes if m.NAME not in NOT_IN_MENU]
    table = Table(show_header=False, box=None, padding=(0, 2))
    for i, m in enumerate(jobs, start=1):
        table.add_row(f"[bold]{i}[/bold]", f"[cyan]{m.NAME}[/cyan]", escape(m.HELP))
    download = len(jobs) + 1
    table.add_row(f"[bold]{download}[/bold]", "[cyan]models[/cyan]",
                  "Download every model now, so the jobs above work offline")
    console.print(table)
    n = IntPrompt.ask("\nWhich job", choices=[str(i) for i in range(1, download + 1)],
                      show_choices=False)
    return None if n == download else jobs[n - 1]


def pick_file(question="Which file") -> str:
    files = data_files(".")
    if files:
        console.print("\nData files in this folder:")
        for i, f in enumerate(files, start=1):
            console.print(f"  [bold]{i}[/bold]  {escape(f.name)}")
        console.print("  or type the path to another file")
    while True:
        answer = Prompt.ask(question).strip().strip('"').strip("'")
        if answer.isdigit() and files and 1 <= int(answer) <= len(files):
            return files[int(answer) - 1].name
        try:
            load_table(answer)
            return answer
        except OsintmlError as e:
            error(str(e))


def show_columns(df):
    table = Table(title=f"{len(df):,} rows. Columns:", title_justify="left")
    table.add_column("column")
    table.add_column("example", overflow="fold")
    for c in df.columns:
        values = df[c].dropna()
        example = short(values.iloc[0], 70) if len(values) else ""
        table.add_row(Text(str(c)), Text(example))
    console.print(table)


def ask_column(question, df, default, allow_none=False) -> str:
    columns = [str(c) for c in df.columns]
    hint = " ('' = none)" if allow_none else ""
    while True:
        answer = Prompt.ask(f"{question}{hint}", default=default or "")
        if answer in columns or (allow_none and answer in ("", "''")):
            return "" if answer == "''" else answer
        console.print(f"[red]No column called {escape(answer)!r}.[/red] "
                      f"Columns: {escape(', '.join(columns))}")


def ask_list(question, current) -> list:
    current = [f"{k}={v}" for k, v in current.items()] if isinstance(current, dict) \
        else list(current or [])
    console.print(f"\n{escape(question)}:")
    for item in current:
        console.print(f"   - {escape(str(item))}")
    if not current:
        console.print("   (none)")
    if Confirm.ask("Keep these?", default=True):
        return current
    console.print("Type one per line. Press Enter on an empty line to finish.")
    items = []
    while True:
        line = Prompt.ask("  ", default="", show_default=False).strip()
        if not line:
            return items
        items.append(line)


def ask_setting(prompt, value, df):
    _key, question, kind = prompt[:3]
    if kind == "int":
        return IntPrompt.ask(question, default=int(value))
    if kind == "float":
        return FloatPrompt.ask(question, default=float(value))
    if kind == "bool":
        return Confirm.ask(question, default=bool(value))
    if kind == "choice":
        return Prompt.ask(question, choices=prompt[3], default=value)
    if kind == "list":
        return ask_list(question, value)
    if kind == "column":
        return ask_column(question, df, value, allow_none=True) if df is not None else value
    if kind == "file":
        while True:
            answer = Prompt.ask(question, default=str(value or "")).strip().strip('"')
            if not answer or answer == "''":
                return ""
            from pathlib import Path
            if Path(answer).expanduser().exists():
                return answer
            console.print(f"[red]Not found:[/red] {escape(answer)}")
    return Prompt.ask(question, default=str(value or ""))


# ----------------------------------------------------------------------------
def build_command(mod, parser, settings) -> list[str]:
    """Ask the questions for one mode and return its argv (mode first)."""
    argv = [mod.NAME]
    actions = actions_for(parser, mod.NAME)
    df = None
    if getattr(mod, "DATA", False):
        path = pick_file("\nWhich file (number or path)")
        argv.append(path)
        df = load_table(path)
        show_columns(df)
        text = guess_column(df.columns, settings["text_column"], TEXT_COLUMN_GUESSES) \
            or guess_text_column_by_content(df)
        answer = ask_column("Which column holds the text", df, text)
        if answer != settings["text_column"]:
            argv += ["--text-column", answer]
        for kind, guesses, needed in (("account", ACCOUNT_COLUMN_GUESSES, USES_ACCOUNTS),
                                      ("time", TIME_COLUMN_GUESSES, USES_TIME)):
            if mod.NAME not in needed:
                continue
            key = f"{kind}_column"
            guess = guess_column(df.columns, settings[key], guesses) or ""
            what = "who posted" if kind == "account" else "when it was posted"
            answer = ask_column(f"Which column says {what}", df, guess, allow_none=True)
            if answer != settings[key]:
                argv += [f"--{kind}-column", answer]

    for prompt in getattr(mod, "PROMPTS", []):
        key = prompt[0]
        default = getattr(parser.parse_args([mod.NAME]), key, None) if key not in settings \
            else settings[key]
        value = ask_setting(prompt, default, df)
        if not same(value, default) and key in actions:
            argv += option_args(actions[key], value)

    if (getattr(mod, "DATA", False) and not settings.get("report")
            and Confirm.ask("Also write an HTML report?", default=False)):
        argv.append("--report")
    return argv


def run_menu() -> int:
    from .cli import build_parser, run_cli
    from .modes import load_modes

    builtin = builtin_defaults()
    config_file = find_config_file()
    file_cfg = load_file(config_file) if config_file else {}
    if file_cfg:
        check_unknown(file_cfg, builtin, str(config_file))
    parser = build_parser(builtin, file_cfg)

    console.print(Panel.fit("[bold]osintml[/bold]  machine learning for OSINT\n"
                            "Answer a few questions; press Enter to accept the \\[default]. "
                            "Ctrl+C to stop.", border_style="cyan"))
    if config_file:
        console.print(f"Using settings from {escape(str(config_file))}\n")
    try:
        mod = pick_job(load_modes())
        if mod is None:
            argv = ["models", "download", "--all"]
        else:
            argv = build_command(mod, parser, settings_for(mod.NAME, builtin, file_cfg))
    except EOFError:
        console.print("\nStopped.")
        return 1

    console.print(f"\nRunning:  [bold]{escape(command_text(argv))}[/bold]\n")
    console.rule()
    code = run_cli(argv)
    console.rule()
    console.print(Panel(f"Next time you can run:\n[bold green]{escape(command_text(argv))}"
                        f"[/bold green]", border_style="green", expand=False))
    return code
