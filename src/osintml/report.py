"""HTML report: one self-contained file (inline CSS, no JavaScript, no external
assets), so it works offline and can be emailed.

Modes describe what to show with Section objects (text, facts, tables); this
module turns them into HTML. Post text is untrusted input: every value goes
through html.escape(), and long text is truncated.
"""

from __future__ import annotations

import html
import os
import platform
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

MAX_CELL = 300          # characters of text shown per table cell
MAX_ROWS = 50           # rows shown per table (the output file has them all)
CAVEAT = ("ML output is a lead, not evidence. Every score, label, group and match in this "
          "report was produced by a statistical model or a pattern, and some are wrong. "
          "Read the underlying posts, confirm findings from other sources, and do not act "
          "on, or report, a result as fact because a model produced it.")
LIBRARIES = ["pandas", "torch", "transformers", "sentence-transformers", "scikit-learn",
             "spacy", "datasets"]
LINKED_FILES = (".csv", ".tsv", ".xlsx", ".json", ".jsonl")     # outputs people can open


@dataclass
class Section:
    """A titled part of the report. Build it with text(), facts() and table()."""
    title: str
    blocks: list = field(default_factory=list)

    def text(self, text: str) -> Section:
        self.blocks.append(("text", text))
        return self

    def facts(self, pairs: dict) -> Section:
        self.blocks.append(("facts", dict(pairs)))
        return self

    def table(self, rows, caption: str = "", max_rows: int = MAX_ROWS) -> Section:
        """rows: a DataFrame, or a list of dicts (one per row)."""
        self.blocks.append(("table", (rows, caption, max_rows)))
        return self


# ----------------------------------------------------------------------------
def esc(value) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def cell(value) -> str:
    """One table cell: formatted, truncated and escaped."""
    try:
        import pandas as pd
        if value is None or (not isinstance(value, (list, dict, str)) and pd.isna(value)):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, bool):
        text = "yes" if value else ""
    elif isinstance(value, float):
        text = f"{value:.4g}" if abs(value) < 1e6 else f"{value:,.0f}"
    else:
        text = str(value).replace("\n", " ")
    if len(text) > MAX_CELL:
        text = text[:MAX_CELL - 1] + "…"
    return esc(text)


def render_table(rows, caption: str, max_rows: int) -> str:
    import pandas as pd
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    if df.empty:
        return f"<p class=muted>{esc(caption)}: nothing to show.</p>" if caption else ""
    shown = df.head(max_rows)
    numeric = {c for c in shown.columns if pd.api.types.is_numeric_dtype(shown[c])
               and not pd.api.types.is_bool_dtype(shown[c])}
    head = "".join(f"<th{' class=num' if c in numeric else ''}>{esc(c)}</th>"
                   for c in shown.columns)
    body = "".join(
        "<tr>" + "".join(f"<td{' class=num' if c in numeric else ''}>{cell(v)}</td>"
                         for c, v in zip(shown.columns, row)) + "</tr>"
        for row in shown.itertuples(index=False, name=None))
    more = (f"<p class=muted>Showing {len(shown):,} of {len(df):,} rows; the output file has "
            f"them all.</p>" if len(df) > len(shown) else "")
    cap = f"<caption>{esc(caption)}</caption>" if caption else ""
    return (f"<div class=scroll><table>{cap}<thead><tr>{head}</tr></thead>"
            f"<tbody>{body}</tbody></table></div>{more}")


def render_facts(pairs: dict) -> str:
    rows = "".join(f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in pairs.items())
    return f"<table class=facts><tbody>{rows}</tbody></table>"


def render_section(section: Section) -> str:
    parts = [f"<section><h2>{esc(section.title)}</h2>"]
    for kind, content in section.blocks:
        if kind == "text":
            parts.append(f"<p>{esc(content)}</p>")
        elif kind == "facts":
            parts.append(render_facts(content))
        elif kind == "table":
            parts.append(render_table(*content))
    parts.append("</section>")
    return "\n".join(parts)


# ----------------------------------------------------------------------------
def library_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    found = {"python": platform.python_version()}
    for name in LIBRARIES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            pass
    return found


def model_versions(names) -> dict:
    """Model name -> the exact version on this computer, where it can be told."""
    from .models import model_revision
    return {name: model_revision(name) for name in names}


def settings_rows(settings: dict) -> list[dict]:
    rows = []
    for key in sorted(settings):
        value = settings[key]
        if isinstance(value, dict):
            value = "; ".join(f"{k} = {v}" for k, v in value.items())
        elif isinstance(value, (list, tuple)):
            value = ", ".join(map(str, value))
        rows.append({"setting": key, "value": value})
    return rows


def file_link(path, folder) -> str:
    """Link to an output file, relative to the report's folder so both can be moved together."""
    path = Path(path)
    if path.suffix.lower() not in LINKED_FILES:
        return esc(path)
    try:
        href = quote(Path(os.path.relpath(path, folder)).as_posix())
    except ValueError:                        # Windows: the report is on another drive
        href = path.resolve().as_uri()
    return f'<a href="{esc(href)}">{esc(path)}</a>'


def render_outputs(outputs, folder) -> str:
    if not outputs:
        return "<section><h2>Output files</h2><p>none</p></section>"
    items = "".join(f"<li class=mono>{file_link(p, folder)}</li>" for p in outputs)
    return (f"<section><h2>Output files</h2><ul>{items}</ul><p class=muted>The links work while "
            f"these files stay in the same place relative to this report.</p></section>")


CSS = """
:root { --ink:#1d2330; --muted:#5d6675; --line:#d9dde4; --bg:#ffffff; --soft:#f4f6f9;
        --accent:#2b5fab; --warn-bg:#fff6e0; --warn-line:#e0a100; }
* { box-sizing: border-box; }
body { font: 15px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color: var(--ink);
       background: var(--bg); margin: 0; }
main { max-width: 1100px; margin: 0 auto; padding: 28px 24px 60px; }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 19px; margin: 34px 0 10px; padding-bottom: 6px; border-bottom: 1px solid var(--line); }
.sub { color: var(--muted); margin: 0 0 18px; }
.caveat { background: var(--warn-bg); border-left: 4px solid var(--warn-line); padding: 12px 16px;
          border-radius: 4px; margin: 18px 0; }
.caveat strong { display: block; margin-bottom: 2px; }
.muted { color: var(--muted); font-size: 13px; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; margin: 8px 0 4px; font-size: 13.5px; }
caption { text-align: left; font-weight: 600; padding: 4px 0 6px; }
th, td { text-align: left; vertical-align: top; padding: 5px 9px; border-bottom: 1px solid var(--line); }
thead th { background: var(--soft); position: sticky; top: 0; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
table.facts { width: auto; }
table.facts th { background: none; font-weight: 600; padding-right: 24px; white-space: nowrap; }
code, .mono { font-family: ui-monospace, Consolas, monospace; font-size: 13px; word-break: break-all; }
a { color: var(--accent); }
details { margin-top: 10px; } summary { cursor: pointer; color: var(--accent); }
footer { margin-top: 40px; color: var(--muted); font-size: 12.5px; }
@media print { thead th { position: static; } details { display: block; } }
"""


def build_report(*, mode: str, title: str, command: str, version: str, input_info: dict,
                 sections: list, models: list, settings: dict, outputs: list,
                 config_file: str | None, folder=".") -> str:
    """The whole report as an HTML string. folder: where the report will be saved."""
    now = datetime.now().astimezone()
    offset = now.strftime("%z")
    run = {"Date": now.strftime("%Y-%m-%d %H:%M") + f" (UTC{offset[:3]}:{offset[3:]})",
           "Command": command,
           "osintml version": version,
           "Settings file": config_file or "none (built-in defaults)"}
    data = {"Input file": input_info.get("path") or "(none)",
            "SHA-256": input_info.get("sha256") or "",
            "Rows analysed": f"{input_info['rows_analysed']:,}"
            if input_info.get("rows_analysed") is not None else ""}
    meta = [Section("About this run").facts(run).facts(data)]
    if models:
        meta.append(Section("Models").table(
            [{"model": m, "version on this computer": v}
             for m, v in model_versions(models).items()]))
    body = "\n".join([*map(render_section, meta), render_outputs(outputs, folder),
                      *map(render_section, sections)])
    libs = ", ".join(f"{k} {v}" for k, v in library_versions().items())
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<style>{CSS}</style>
</head>
<body>
<main>
<h1>{esc(title)}</h1>
<p class=sub>osintml {esc(mode)} report</p>
<div class=caveat role=note><strong>A lead, not evidence</strong>{esc(CAVEAT)}</div>
{body}
<section><h2>Settings used</h2>
<p>Everything needed to repeat this run. Options given on the command line are included.</p>
<details><summary>Show all settings</summary>{render_table(settings_rows(settings), "", 10_000)}</details>
</section>
<footer>Made by osintml {esc(version)}. Software: {esc(libs)}.</footer>
</main>
</body>
</html>
"""


CONTEXT_COLUMNS = ("post_id", "id", "account", "from", "timestamp", "date")


def posts_table(df, text_column: str, first=(), context=CONTEXT_COLUMNS):
    """Columns for a table of posts: `first` (scores...), context columns, then the text."""
    cols = [c for c in first if c in df.columns]
    cols += [c for c in context if c in df.columns and c not in cols and c != text_column]
    return df[[*cols, text_column]]


def report_table(report: dict):
    """sklearn classification_report(output_dict=True) as a list of rows."""
    rows = []
    for label, values in report.items():
        if isinstance(values, dict):
            rows.append({"label": label, **{k: round(v, 3) if isinstance(v, float) else v
                                            for k, v in values.items()}})
    return rows
