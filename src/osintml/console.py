"""Console output shared by every mode.

Post text is untrusted and often contains square brackets (e.g. defanged
"evil[.]com"), which rich would read as markup. So `say()` prints plain text,
and anything styled goes through `escape()` first.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager

from rich.console import Console
from rich.markup import escape

console = Console(highlight=False, soft_wrap=True)
err_console = Console(stderr=True, highlight=False, soft_wrap=True)


class OsintmlError(Exception):
    """A problem the user can fix. cli.main() prints it without a traceback."""


def die(message: str):
    """Stop the current mode with a friendly error message."""
    raise OsintmlError(message)


@contextmanager
def needs_utf8(path):
    """Wrap reading a text file: explain the fix if it is in another encoding."""
    try:
        yield
    except UnicodeDecodeError:
        with open(path, "rb") as f:
            utf16 = f.read(2) in (b"\xff\xfe", b"\xfe\xff")
        if not utf16:
            die(f"Could not read {path}: it is not saved as UTF-8, which osintml needs.\n"
                f"       Open it in the program that made it (or a text editor) and save it "
                f"again as UTF-8.")
        die(f"Could not read {path}: it is saved as UTF-16, and osintml needs UTF-8.\n"
            f"       Windows PowerShell does this when a file is made with  echo ... > file\n"
            f"       To convert it, run this in PowerShell:\n"
            f'         (Get-Content "{path}") | Set-Content -Encoding utf8 "{path}"\n'
            f"       or open it in a text editor and save it again as UTF-8.")


def say(text: str = "") -> None:
    """Print plain text (no markup)."""
    console.print(text, markup=False)


def note(text: str) -> None:
    console.print(f"[dim]Note:[/dim] {escape(text)}")


def warn(text: str) -> None:
    console.print(f"[yellow]Warning:[/yellow] {escape(text)}")


def heading(text: str) -> None:
    console.print(f"\n[bold]{escape(text)}[/bold]")


def error(text: str) -> None:
    err_console.print(f"\n[bold red]ERROR:[/bold red] {escape(text)}\n")


def short(text, length: int = 90) -> str:
    text = str(text).replace("\n", " ")
    return text if len(text) <= length else text[:length - 3] + "..."


CPU_TORCH = "pip install torch --index-url https://download.pytorch.org/whl/cpu"


def install_commands(extra: str) -> list[str]:
    """The pip commands that install one of osintml's extras, in order.

    The nlp packages depend on PyTorch. If it is missing, pip would fetch PyPI's build,
    which on Linux is the GPU one (several GB), so the CPU build has to go in first.
    """
    import importlib.util
    commands = [f'pip install "osintml[{extra}]"']
    if extra == "nlp" and importlib.util.find_spec("torch") is None:
        commands.insert(0, CPU_TORCH)
    return commands


def require(module: str, extra: str) -> None:
    """Exit with an install hint if an optional package is missing."""
    import importlib.util
    if importlib.util.find_spec(module) is None:
        commands = "\n".join(f"       {c}" for c in install_commands(extra))
        die(f"This needs the '{module}' package, which is not installed. Run:\n{commands}")


def use_utf8_output() -> None:
    """Windows consoles default to a legacy code page; posts contain emoji."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass
