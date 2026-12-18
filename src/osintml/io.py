"""Reading and writing tables of posts."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .console import die, needs_utf8, note, say

TEXT_COLUMN_GUESSES = ["text", "message", "content", "body", "tweet", "post", "caption"]
ACCOUNT_COLUMN_GUESSES = ["account", "from", "author", "user", "username", "screen_name",
                          "user.screen_name", "user.username", "author.username", "handle",
                          "sender", "from_id"]
TIME_COLUMN_GUESSES = ["timestamp", "date", "time", "datetime", "created_at", "posted_at",
                       "published", "published_at"]
MIN_TEXT_LENGTH = 15   # content guess: a text column's typical value is at least this long
DATA_SUFFIXES = {".csv", ".tsv", ".xlsx", ".xls", ".json", ".jsonl", ".txt"}
# The built-in column names (as in defaults.toml [common]). A missing column with
# one of these names is guessed; a name the user chose must exist.
DEFAULT_COLUMNS = {"text": "text", "account": "account", "time": "timestamp"}


def resolve_path(path) -> Path:
    """Expand ~ in a path. Relative paths are relative to the current folder."""
    return Path(path).expanduser()


def flatten_text(value) -> str:
    """Telegram exports store formatted text as a list of pieces - join them."""
    if isinstance(value, list):
        return "".join(v if isinstance(v, str) else str(v.get("text", "")) for v in value)
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def load_table(path):
    """Read CSV/TSV/Excel/JSON/JSONL/TXT into a DataFrame, without choosing columns."""
    import pandas as pd
    p = resolve_path(path)
    if not str(path):
        die("No input file given. Name one, e.g.  osintml selectors my_posts.csv")
    if not p.exists():
        die(f"Input file not found: {path}\n"
            f"       Name your own file, e.g.  osintml selectors my_posts.csv")
    if p.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(p)
    with needs_utf8(p):
        return _load_text_table(p)


def _load_text_table(p: Path):
    import pandas as pd
    ext = p.suffix.lower()
    if ext == ".tsv":
        return pd.read_csv(p, sep="\t")
    if ext == ".jsonl":
        return pd.read_json(p, lines=True, encoding="utf-8-sig")
    if ext == ".json":
        # utf-8-sig everywhere: Windows tools often start UTF-8 files with a hidden BOM
        data = json.loads(p.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict) and "messages" in data:   # Telegram Desktop export
            data = data["messages"]
        return pd.json_normalize(data)
    if ext == ".txt":
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8-sig").splitlines()]
        return pd.DataFrame({"text": [ln for ln in lines if ln]})
    return pd.read_csv(p)


def guess_column(columns, wanted: str, guesses) -> str | None:
    """Return `wanted` if present, else the first guess that is, else None."""
    if wanted and wanted in columns:
        return wanted
    return next((c for c in guesses if c in columns), None)


def guess_text_column_by_content(df) -> str | None:
    """The column of strings with the longest typical value (used when no name matches)."""
    best, best_len = None, MIN_TEXT_LENGTH - 1
    for c in df.columns:
        values = df[c].dropna()
        if values.empty or not values.map(lambda v: isinstance(v, (str, list))).mean() > 0.9:
            continue
        typical = values.map(lambda v: len(flatten_text(v))).median()
        if typical > best_len:
            best, best_len = c, typical
    return best


def find_text_column(df, wanted: str, source: str = "the file") -> str:
    """`wanted` if present, else a common name (message, content...), else the
    column of longest strings. Stops with a list of columns if nothing fits."""
    if wanted in df.columns:
        return wanted
    if wanted != DEFAULT_COLUMNS["text"]:      # the user named it: don't guess
        die(f"No column called '{wanted}' in {source}. Columns are: {list(df.columns)}\n"
            f"       Check --text-column (or text_column in osintml.toml).")
    guess = guess_column(df.columns, "", TEXT_COLUMN_GUESSES)
    how = "its name"
    if guess is None:
        guess, how = guess_text_column_by_content(df), "its content"
    if guess is None:
        die(f"No column called '{wanted}' in {source}. Columns are: {list(df.columns)}\n"
            f"       Use --text-column to pick the one holding the text.")
    note(f"no '{wanted}' column, using '{guess}' as the text (guessed from {how}). "
         f"Use --text-column to choose another.")
    return guess


EARLIEST_TIME, LATEST_TIME = "1900-01-01", "2100-01-01"   # outside this, a "time" is a mistake
UNIX_SECONDS = (1e8, 4.2e9)      # 1973 to 2103 as Unix time in seconds
UNIX_MILLISECONDS = (1e11, 4.2e12)
MIN_TIME_SHARE = 0.8             # content guess: share of values that must read as times


def parse_times(values):
    """Read a column as times: naive UTC, NaT where a value is not a plausible time.

    Text dates in any common format are read, and times with a time zone are converted
    to UTC. A column of numbers is read as Unix time (seconds or milliseconds) only when
    the numbers are in a plausible range, so ids and counts do not become dates in 1970.
    """
    import pandas as pd
    values = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(values):
        when = pd.to_datetime(values, utc=True)
    else:
        numbers = pd.to_numeric(values, errors="coerce")
        if values.notna().any() and numbers.notna().sum() == values.notna().sum():
            when = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns, UTC]")
            for unit, (low, high) in (("s", UNIX_SECONDS), ("ms", UNIX_MILLISECONDS)):
                ok = numbers.between(low, high)
                when[ok] = pd.to_datetime(numbers[ok], unit=unit, utc=True)
        else:
            text = values.where(numbers.isna())        # a lone number in a text column is not a time
            when = pd.to_datetime(text, errors="coerce", utc=True, format="mixed")
    when = when.dt.tz_convert(None)
    return when.where(when.between(EARLIEST_TIME, LATEST_TIME))


def guess_time_column_by_content(df, skip=()) -> str | None:
    """The first column whose values mostly read as times, or None."""
    for c in df.columns:
        if c in skip:
            continue
        values = df[c].dropna().head(200)
        if len(values) and parse_times(values).notna().mean() >= MIN_TIME_SHARE:
            return c
    return None


def read_table(path, text_column: str):
    """Read a file of posts. Returns (df, text_column).

    If there is no `text_column`, a common name (message, content, ...) or else the
    column of longest text is used instead. Text is flattened (Telegram exports)
    and empty rows are dropped.
    """
    df = load_table(path)
    text_column = find_text_column(df, text_column, resolve_path(path).name)
    df[text_column] = df[text_column].map(flatten_text)
    df = df[df[text_column].str.strip() != ""].reset_index(drop=True)
    say(f"Read {len(df):,} rows from {resolve_path(path)}")
    return df, text_column


GUESSES = {"account": ACCOUNT_COLUMN_GUESSES, "time": TIME_COLUMN_GUESSES}
OPTIONS = {"account": "--account-column", "time": "--time-column"}


def load_posts(cfg):
    """The posts for a mode: read from cfg.input, or the table triage already loaded.

    Returns (df, text_column) like read_table().
    """
    shared = getattr(cfg, "_df", None)
    if shared is not None:
        return shared.copy(), cfg.text_column
    return read_table(cfg.input, cfg.text_column)


def optional_column(df, wanted: str, kind: str, needed_for: str = "") -> str | None:
    """Find the account or time column (kind = "account" / "time").

    "" means the user said there is none. Otherwise use `wanted` if present. If
    `wanted` is the built-in name, guess from common names (from, author, date...)
    and say so; a name the user chose must exist.
    """
    if not wanted:
        return None
    if wanted in df.columns:
        return wanted
    option = OPTIONS[kind]
    if wanted != DEFAULT_COLUMNS[kind]:
        die(f"No column called '{wanted}'. Columns are: {list(df.columns)}\n"
            f"       Check {option} (or {kind}_column in osintml.toml), or use {option} '' for none.")
    guess = guess_column(df.columns, "", GUESSES[kind])
    if guess:
        note(f"no '{wanted}' column, using '{guess}' as the {kind} column. "
             f"Use {option} to choose another, or {option} '' for none.")
        return guess
    if needed_for:
        note(f"no {kind} column found, so {needed_for} is skipped. Use {option} to name it.")
    return None


def limit_rows(df, max_rows: int, sample: bool, seed: int = 0):
    """Keep at most max_rows rows (0 = all), picked at random or from the top."""
    if not max_rows or len(df) <= max_rows:
        return df
    if sample:
        df = df.sample(n=max_rows, random_state=seed).sort_index().reset_index(drop=True)
        say(f"Using a random sample of {max_rows:,} rows (max_posts).")
    else:
        df = df.head(max_rows).reset_index(drop=True)
        say(f"Using the first {max_rows:,} rows (max_posts).")
    return df


EXCEL_MAX_CELL = 32_767


def excel_safe(df):
    """A copy Excel can store: no control characters, no time zones, no huge cells.

    Scraped posts often contain control characters, which openpyxl refuses to write.
    """
    import pandas as pd
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    out = df.copy()
    out.columns = [ILLEGAL_CHARACTERS_RE.sub("", str(c)) for c in out.columns]
    for c in out.columns:
        s = out[c]
        if isinstance(s.dtype, pd.DatetimeTZDtype):
            out[c] = s.dt.tz_convert("UTC").dt.tz_localize(None)
        elif s.dtype == object or pd.api.types.is_string_dtype(s):
            out[c] = s.map(lambda v: ILLEGAL_CHARACTERS_RE.sub("", v)[:EXCEL_MAX_CELL]
                           if isinstance(v, str) else v)
    return out


def check_table_name(path):
    """Stop early for an output file name write_table() would refuse."""
    if Path(str(path)).suffix.lower() == ".xls":
        die(f"Cannot write the old .xls format; use .xlsx instead: {path}")


def check_workbook_name(path):
    suffix = Path(str(path)).suffix.lower()
    if suffix != ".xlsx":
        die(f"A workbook must be saved as .xlsx, not {suffix or 'no extension'}: {path}")


def write_workbook(frames: dict, path) -> Path:
    """Several tables in one .xlsx file, one sheet each (sheet names max 31 characters)."""
    import pandas as pd
    p = resolve_path(path)
    check_workbook_name(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(p) as writer:
        for name, df in frames.items():
            excel_safe(df).to_excel(writer, sheet_name=str(name)[:31], index=False)
    say(f"Saved {len(frames)} sheets to {p.resolve()}")
    return p


def write_table(df, path) -> Path:
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower()
    check_table_name(path)
    if ext == ".xlsx":
        excel_safe(df).to_excel(p, index=False)
    elif ext == ".json":
        df.to_json(p, orient="records", indent=2, force_ascii=False, date_format="iso")
    elif ext == ".jsonl":
        df.to_json(p, orient="records", lines=True, force_ascii=False, date_format="iso")
    elif ext == ".tsv":
        df.to_csv(p, index=False, sep="\t")
    else:
        df.to_csv(p, index=False)
    say(f"Saved {len(df):,} rows to {p.resolve()}")
    return p


def data_files(folder=".") -> list[Path]:
    """Data files in a folder, for the guided menu."""
    return sorted(p for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() in DATA_SUFFIXES)
