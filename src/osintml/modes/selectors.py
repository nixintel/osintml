"""selectors - pull OSINT selectors out of text and find shared ones."""

from __future__ import annotations

import argparse
import re
import time

from ..config import settings_for
from ..console import die, heading, needs_utf8, say, short
from ..io import limit_rows, load_posts, optional_column, resolve_path
from ..models import load_spacy, show_ner_types
from ..options import add_list_option
from ..report import Section
from . import Result

NAME = "selectors"
HELP = "Find wallets, emails, IPs, phones, handles and links, and which accounts share them"
DESCRIPTION = """\
Finds crypto wallets, emails, IP addresses, phone numbers, @handles, Telegram
links, URLs and any watchlist terms you supply. Then reports selectors used
by SEVERAL DIFFERENT ACCOUNTS - a strong hint that one actor is behind them.

Uses regular expressions (patterns), which are fast, reliable and explainable
for things with a fixed shape. Add --ner to also tag people/organisations/
places with a spaCy ML model. Add your own patterns in osintml.toml.

EXAMPLES
  osintml selectors posts.csv
  osintml selectors chat_export.json --account-column from
  osintml selectors posts.csv --types EMAIL BTC_WALLET ETH_WALLET
  osintml selectors posts.csv --watchlist watchlist.txt --ner
  osintml selectors --list                      # the types for --types and --ner-types

WATCHLIST FILE  one term per line. Optionally give a label: "ORG: Contoso Bank".
                Lines starting with # are ignored.
REFANGING       defanged indicators like "evil[.]com" or "hxxp://" are turned
                back into normal form before matching (switch off with --no-refang).

OUTPUT  selectors file (one row per selector found) + shared-selector pivot file
"""
DATA = True
OUTPUTS = {"selectors": "output", "shared_selectors": "pivot_output"}
MODELS = []          # spacy_model is only used with --ner
PROMPTS = [("min_accounts", "Report selectors shared by at least how many accounts", "int"),
           ("watchlist", "Watchlist file of names/terms to tag ('' = none)", "file")]

# Selector types whose value is compared case-insensitively.
CASE_INSENSITIVE = ("EMAIL", "HANDLE", "TELEGRAM", "URL")


class NerTypes(argparse.Action):
    """--ner-types also turns on --ner: naming the types means you want them tagged."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace.ner = True


def add_arguments(p):
    g = p.add_argument_group("selectors")
    g.add_argument("--types", nargs="+", metavar="TYPE",
                   help="selector types to look for ([] = all patterns)")
    g.add_argument("--pattern", dest="add_patterns", action="append", default=[],
                   metavar="NAME=REGEX",
                   help="add a selector type, or replace one, for this run "
                        "(repeatable), e.g. --pattern 'IBAN=\\b[A-Z]{2}\\d{2}[A-Z0-9]{11,30}\\b'")
    g.add_argument("--watchlist", metavar="FILE", help="file of terms to always tag")
    g.add_argument("--watch", nargs="*", metavar="TERM", help="extra watchlist terms")
    g.add_argument("--refang", action=argparse.BooleanOptionalAction,
                   help="turn evil[.]com / hxxp:// back into normal form first")
    g.add_argument("--ner", action=argparse.BooleanOptionalAction,
                   help="also tag names (see --ner-types) with spaCy")
    g.add_argument("--ner-types", nargs="*", metavar="TYPE", action=NerTypes,
                   help="spaCy entity types to tag; turns on --ner (--list shows them)")
    add_list_option(g, "list the selector and NER types you can use, then stop")
    g.add_argument("--spacy-model", help="spaCy model for --ner")
    g.add_argument("--min-accounts", type=int,
                   help="report selectors seen with at least this many accounts")
    g.add_argument("--keep-columns", nargs="*", metavar="COLUMN",
                   help="columns copied into the output if present")
    g.add_argument("--pivot-output", help="shared-selector file ('' = don't save)")


def refang(text):
    """Undo common 'defanging' so indicators can be matched."""
    text = re.sub(r"\[\.\]|\(\.\)|\{\.\}|\[dot\]|\(dot\)", ".", text, flags=re.IGNORECASE)
    text = re.sub(r"\[@\]|\(@\)|\[at\]|\(at\)", "@", text, flags=re.IGNORECASE)
    return re.sub(r"\bhxxp(s?)://", r"http\1://", text, flags=re.IGNORECASE)


def load_watchlist(path, extra_terms):
    """Return a list of (label, term). Lines may be 'LABEL: term' or just 'term'."""
    lines = list(extra_terms or [])
    if path:
        p = resolve_path(path)
        if not p.exists():
            die(f"Watchlist file not found: {path}")
        with needs_utf8(p):
            lines += p.read_text(encoding="utf-8-sig").splitlines()
    terms = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        labelled = re.match(r"^([A-Za-z_]{2,20}):\s*(.+)$", line)   # e.g. "ORG: Contoso Bank"
        if labelled and not line.lower().startswith(("http:", "https:")):
            terms.append(("WATCHLIST_" + labelled.group(1).upper(), labelled.group(2).strip()))
        else:
            terms.append(("WATCHLIST", line))
    return terms


def merge_patterns(patterns: dict, additions) -> dict:
    """Apply --pattern NAME=REGEX additions on top of the configured patterns."""
    merged = dict(patterns or {})
    for item in additions or []:
        name, sep, regex = item.partition("=")
        name = name.strip()
        if not sep or not name or not regex:
            die(f"--pattern needs NAME=REGEX, got: {item}")
        merged[name.upper()] = regex
    return merged


def compile_patterns(all_patterns: dict, types) -> dict:
    """Compile the chosen patterns, with a clear error for unknown types or bad regexes."""
    if not all_patterns:
        die("No selector patterns are configured. Check [selectors.patterns] in osintml.toml.")
    types = list(types) if types else list(all_patterns)
    unknown = [t for t in types if t not in all_patterns]
    if unknown:
        die(f"Unknown selector type(s): {', '.join(unknown)}\n"
            f"       Choose from: {' '.join(all_patterns)}")
    compiled = {}
    for t in types:
        try:
            compiled[t] = re.compile(all_patterns[t])
        except re.error as e:
            die(f"The pattern for {t} is not a valid regular expression: {e}")
    return compiled


def find_selectors(texts, patterns, watch, docs=None, ner_types=("PERSON", "ORG", "GPE")):
    """Yield (row, label, value, value_normalised) for every selector in every text."""
    docs = docs if docs is not None else [None] * len(texts)
    for i, (text, doc) in enumerate(zip(texts, docs)):
        found = [(label, m.group(0)) for label, rx in patterns.items() for m in rx.finditer(text)]
        found += [(label, m.group(0)) for label, rx in watch for m in rx.finditer(text)]
        if doc is not None:
            found += [(e.label_, e.text) for e in doc.ents if e.label_ in ner_types]
        for label, value in found:
            value = value.rstrip(".,;:!?)")
            if label in CASE_INSENSITIVE or label.startswith("WATCH"):
                key = value.lower()
            else:
                key = value
            yield i, label, value, key


def shared_selectors(found, pattern_types, min_accounts, time_col=None):
    """Selectors used by at least `min_accounts` different accounts.

    Only contact-style selectors (wallets, emails, handles...) count as links between
    accounts. Watchlist terms and NER names are mentions, so they are left out here.
    """
    selectors = found[found["type"].isin(pattern_types)]
    if selectors.empty:
        return None
    pivot = (selectors.groupby(["type", "value_normalised"])
             .agg(accounts=("account", "nunique"), mentions=("row", "size"),
                  account_list=("account", lambda s: ", ".join(sorted(set(map(str, s)))[:20])))
             .reset_index())
    if time_col and time_col in selectors.columns:
        times = selectors.groupby(["type", "value_normalised"])[time_col].agg(["min", "max"])
        pivot = pivot.merge(times.rename(columns={"min": "first_seen", "max": "last_seen"}),
                            on=["type", "value_normalised"])
    return pivot[pivot["accounts"] >= min_accounts].sort_values(
        ["accounts", "mentions"], ascending=False).reset_index(drop=True)


def run(cfg) -> Result | None:
    import pandas as pd

    all_patterns = merge_patterns(getattr(cfg, "patterns", {}), cfg.add_patterns)
    types = cfg.types
    if types and cfg.add_patterns:   # a pattern added on the command line is always used
        types = list(dict.fromkeys([*types, *(a.partition("=")[0].strip().upper()
                                               for a in cfg.add_patterns)]))
    patterns = compile_patterns(all_patterns, types)
    watch = [(label, re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.IGNORECASE))
             for label, term in load_watchlist(cfg.watchlist, cfg.watch)]
    if getattr(cfg, "_list", False):     # triage runs this mode without it
        heading("Selector types (--types, * = currently selected):")
        for name in all_patterns:
            say(f"  {'*' if name in patterns else ' '} {name}")
        # A bare --ner-types is empty here, so show the ones from the settings.
        selected = cfg.ner_types or settings_for(NAME, cfg._builtin, cfg._file_cfg)["ner_types"]
        show_ner_types(cfg.spacy_model, selected, "--ner-types")
        say("\nNER types are only tagged when you add --ner or --ner-types.")
        return None
    if cfg.ner and not cfg.ner_types:
        die("--ner-types needs at least one type. Run  osintml selectors --list  to see them.")
    nlp = None
    if cfg.ner:
        nlp = load_spacy(cfg.spacy_model)

    df, col = load_posts(cfg)
    df = limit_rows(df, cfg.max_posts, cfg.sample)
    account_col = optional_column(df, cfg.account_column, "account",
                                  needed_for="the shared-selector pivot")
    time_col = optional_column(df, cfg.time_column, "time")
    keep = [c for c in (cfg.keep_columns or []) if c in df.columns]
    if time_col and time_col not in keep:
        keep.append(time_col)

    start = time.time()
    texts = [refang(t) if cfg.refang else t for t in df[col]]
    docs = list(nlp.pipe(texts, batch_size=256)) if nlp else None
    rows = []
    for i, label, value, key in find_selectors(texts, patterns, watch, docs,
                                               cfg.ner_types):
        base = {"row": i, **{c: df.at[i, c] for c in keep}}
        if account_col:
            base["account"] = df.at[i, account_col]
        rows.append({**base, "type": label, "value": value, "value_normalised": key})
    say(f"Found {len(rows):,} selectors in {time.time() - start:.1f} seconds")
    if not rows:
        die("No selectors found. Check --text-column and --types.")

    found = pd.DataFrame(rows)
    heading("Selectors by type:")
    for label, n in found["type"].value_counts().items():
        unique = found.loc[found["type"] == label, "value_normalised"].nunique()
        say(f"  {label:<22} {n:>6} found, {unique:>5} unique")

    by_type = (found.groupby("type").agg(found=("value", "size"),
                                         unique=("value_normalised", "nunique"))
               .sort_values("found", ascending=False).reset_index())
    sections = [Section("Selectors found").text(
        f"{len(found):,} selectors in {len(df):,} posts. Defanged indicators were "
        f"{'refanged' if cfg.refang else 'NOT refanged'} first.").table(by_type, "By type")]

    frames = {"selectors": found}
    if account_col:
        pivot = shared_selectors(found, list(patterns), cfg.min_accounts, time_col)
        if pivot is not None:
            if pivot.empty:
                heading(f"No selectors are shared by {cfg.min_accounts}+ different accounts.")
            else:
                heading(f"{len(pivot):,} selectors are shared by {cfg.min_accounts}+ "
                        f"different accounts (top 15):")
            for _, r in pivot.head(15).iterrows():
                say(f"  {r['accounts']:>4} accounts  {r['type']:<14} "
                    f"{short(r['value_normalised'], 50)}")
            frames["shared_selectors"] = pivot
            shared = Section("Shared selectors").text(
                f"Selectors used by {cfg.min_accounts} or more different accounts (from the "
                f"'{account_col}' column). A shared wallet, email or phone number is a strong "
                f"hint that one actor is behind several accounts - and a lead to check, "
                f"not proof: some selectors are shared innocently.")
            sections.append(shared.table(pivot, f"{len(pivot):,} shared selectors"))
    else:
        sections.append(Section("Shared selectors").text(
            "Skipped: the data has no account column, so selectors cannot be linked to accounts."))

    models = [cfg.spacy_model] if nlp else []
    return Result(frames=frames, summary=sections, models_used=models, rows_in=len(df))
