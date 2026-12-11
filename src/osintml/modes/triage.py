"""triage - run several modes on one file and collect everything in one workbook.

The file is read once and the same table is given to every step. Each step
runs with its own settings (from osintml.toml), and its per-post results are
joined back onto the posts by row, so one sheet shows everything about a post.
"""

from __future__ import annotations

import argparse
import os

from ..config import check_ranges, output_path
from ..console import OsintmlError, console, heading, say, warn
from ..io import check_workbook_name, limit_rows, read_table, write_workbook
from ..models import is_installed, models_needed, offline_setting
from ..report import Section
from . import Result

NAME = "triage"
HELP = "Run selectors, entities, classify and campaigns on one file: one workbook + report"
DESCRIPTION = """\
A first pass over a new dataset. Runs the steps you choose (default:
selectors, entities, classify, campaigns) on the same posts and saves:

  triage.xlsx   posts            your posts + what every step found about each one
                shared_selectors selectors used by several accounts
                entity_counts    most mentioned people, organisations, places...
                campaigns        groups of near-identical posts, flagged if coordinated
                steps            what ran, what was skipped and why
  triage.html   the report (switch off with --report '')

Each step uses its own settings from osintml.toml, e.g. [classify] labels and
max_posts (classify is slow, so by default it scores a sample of 300 posts).
A step whose model or package is missing is skipped with a warning.

EXAMPLES
  osintml triage posts.csv
  osintml triage chat.json --steps selectors campaigns
  osintml triage posts.csv --output case42.xlsx --report case42.html
"""
DATA = True
OUTPUTS = {}
MODELS = []          # the steps' models; see step_models()
STEPS = ["selectors", "entities", "classify", "campaigns"]
ROW = "_row"         # stable row id used to join step results back onto the posts
PROMPTS = [("steps", "Steps to run", "list")]


def add_arguments(p):
    g = p.add_argument_group("triage")
    g.add_argument("--steps", nargs="+", metavar="STEP", choices=STEPS,
                   help=f"steps to run, in order (from: {', '.join(STEPS)})")
    g.add_argument("--device", metavar="DEVICE",
                   help="where models run: auto, cpu, cuda, cuda:N or mps")
    g.add_argument("--cache", dest="embedding_cache", action=argparse.BooleanOptionalAction,
                   help="save embeddings so a re-run on the same posts is instant")
    g.add_argument("--cache-dir", metavar="FOLDER",
                   help="where to save them ('' = your user cache folder)")


# ----------------------------------------------------------------------------
def step_config(cfg, step, df, text_column):
    """The settings a step would get on its own command line, plus triage's shared ones."""
    from ..cli import build_parser
    parser = build_parser(cfg._builtin, cfg._file_cfg)
    step_cfg = parser.parse_args([step, str(cfg.input)])
    check_ranges(step_cfg)
    for key in ("account_column", "time_column", "offline", "output_dir", "device",
                "embedding_cache", "cache_dir"):
        if hasattr(cfg, key) and hasattr(step_cfg, key):
            setattr(step_cfg, key, getattr(cfg, key))
    step_cfg.text_column = text_column
    step_cfg._df = df
    step_cfg._builtin, step_cfg._file_cfg = cfg._builtin, cfg._file_cfg
    if step != "classify":
        step_cfg.max_posts = 0         # classify samples; the others see every post
    if hasattr(step_cfg, "keep_columns"):
        step_cfg.keep_columns = [*(step_cfg.keep_columns or []), ROW]
    return step_cfg


def missing_for(mod, step_cfg) -> list[str]:
    """Models a step needs that are not on this computer."""
    return [name for name, kind in models_needed(mod, step_cfg) if not is_installed(name, kind)]


def joined(values, limit=30):
    values = list(dict.fromkeys(values))
    text = "; ".join(values[:limit])
    return text + (f"; (+{len(values) - limit} more)" if len(values) > limit else "")


def merge_step(posts, step, frames):
    """Add one step's per-post findings to the posts table."""
    if step in ("selectors", "entities"):
        found = frames[step]
        value = "value" if step == "selectors" else "entity"
        items = found["type"] + ": " + found[value].astype(str)
        per_row = items.groupby(found[ROW]).agg(joined)
        posts[step] = posts[ROW].map(per_row).fillna("")
    elif step == "classify":
        scored = frames["results"].set_index(ROW)
        posts["classified"] = posts[ROW].isin(scored.index)
        for c in ("best_label", "best_score", "flagged_labels"):
            posts[c] = posts[ROW].map(scored[c])
    elif step == "campaigns":
        grouped = frames["posts"].set_index(ROW)["group"]
        posts["campaign_group"] = posts[ROW].map(grouped)
        summary = frames["summary"]
        if "coordination_flag" in summary.columns:
            flagged = set(summary.loc[summary["coordination_flag"], "group"])
            posts["campaign_flagged"] = posts["campaign_group"].isin(flagged)
    return posts


def run(cfg) -> Result:
    from . import load_modes
    modes = {m.NAME: m for m in load_modes()}
    steps = list(dict.fromkeys(cfg.steps or []))
    if not steps:
        from ..console import die
        die(f"No steps to run. Choose from: {', '.join(STEPS)}")

    check_workbook_name(cfg.output)          # before the slow steps, not after
    df, col = read_table(cfg.input, cfg.text_column)
    df = limit_rows(df, cfg.max_posts, cfg.sample)
    df[ROW] = range(len(df))

    # Check every step first, so a missing model skips its step instead of
    # failing halfway; then go offline once, before any model library loads.
    plans, status = [], []
    for step in steps:
        step_cfg = step_config(cfg, step, df, col)
        missing = missing_for(modes[step], step_cfg)
        if missing:
            reason = (f"model not downloaded: {', '.join(missing)} "
                      f"(fix: osintml models download --mode {step})")
            warn(f"Skipping {step}: {reason}")
            status.append({"step": step, "status": "skipped", "detail": reason})
        else:
            plans.append((step, step_cfg))
    if offline_setting(cfg.offline) is not False:
        os.environ["HF_HUB_OFFLINE"] = "1"     # everything still planned is downloaded

    posts = df.copy()
    sheets, sections, models_used = {}, [], []
    for step, step_cfg in plans:
        console.rule(f"[bold]{step}[/bold]")
        try:
            result = modes[step].run(step_cfg)
        except OsintmlError as e:
            warn(f"{step} did not finish: {e}")
            status.append({"step": step, "status": "not finished", "detail": str(e)})
            continue
        posts = merge_step(posts, step, result.frames)
        if step == "selectors" and "shared_selectors" in result.frames:
            sheets["shared_selectors"] = result.frames["shared_selectors"]
        elif step == "entities":
            sheets["entity_counts"] = result.frames["counts"]
        elif step == "campaigns":
            sheets["campaigns"] = result.frames["summary"]
        for s in result.summary:
            s.title = f"{step}: {s.title}"
        sections += result.summary
        models_used += [m for m in result.models_used if m not in models_used]
        status.append({"step": step, "status": "done",
                       "detail": f"{result.rows_in:,} posts" if result.rows_in else ""})

    import pandas as pd
    steps_table = pd.DataFrame(status).set_index("step").loc[steps].reset_index()
    posts = posts.rename(columns={ROW: "row"})
    workbook = {"posts": posts, **sheets, "steps": steps_table}
    heading("Triage steps:")
    for _, r in steps_table.iterrows():
        say(f"  {r['step']:<10} {r['status']:<13} {r['detail']}")
    path = write_workbook(workbook, output_path(cfg.output, cfg.output_dir))

    overview = Section("Triage").text(
        f"{len(posts):,} posts from one file, run through: {', '.join(steps)}. The workbook's "
        f"'posts' sheet joins what every step found about each post.").table(steps_table, "Steps")
    return Result(summary=[overview, *sections], models_used=models_used, rows_in=len(posts),
                  files=[path])
