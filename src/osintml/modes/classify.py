"""classify - sort posts into YOUR OWN categories, with no training (zero-shot).

Ported from level3_customise/zero_shot_classify.py.
"""

from __future__ import annotations

import argparse
import time

from ..console import die, heading, require, say, short
from ..io import limit_rows, load_posts
from ..models import go_offline_if_ready, load_pipeline, resolve_model
from ..options import add_batch_size_option, add_device_option
from ..report import Section, posts_table
from . import Result

NAME = "classify"
HELP = "Sort posts into your own categories, with no training (zero-shot)"
DESCRIPTION = """\
You give it a file of posts and a list of labels written in plain English
(e.g. "recruitment", "selling weapons", "travel plans"). A zero-shot model
scores how well each post fits each label.

EXAMPLES
  osintml classify posts.csv
  osintml classify posts.csv --labels "recruitment" "travel plans" "other"
  osintml classify chat.json --multi-label --threshold 0.7
  osintml classify posts.csv --max-posts 0          # all posts (slow on a CPU)

OUTPUT  your data plus one score column per label, best_label and flagged_labels
"""
DATA = True
OUTPUTS = {"results": "output"}
MODELS = [("model", "hf")]
# model = "auto": a smaller, faster model on a CPU, the more accurate one on a GPU.
AUTO_MODELS = {"model": ("MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
                         "MoritzLaurer/deberta-v3-base-zeroshot-v2.0")}
PROMPTS = [("labels", "Your labels, in plain English", "list"),
           ("threshold", "Score needed to flag a label (0-1)", "float"),
           ("max_posts", "How many posts to classify (0 = all; slow on a CPU)", "int"),
           ("multi_label", "Can a post match several labels?", "bool")]


def add_arguments(p):
    g = p.add_argument_group("classify")
    g.add_argument("--labels", nargs="+", metavar="LABEL", help="your labels, in quotes")
    g.add_argument("--hypothesis", help="sentence template; {} = label")
    g.add_argument("--multi-label", action=argparse.BooleanOptionalAction,
                   help="score each label independently (a post can match several)")
    g.add_argument("--threshold", type=float, help="score needed to flag a label")
    g.add_argument("--model", help="Hugging Face zero-shot model "
                   "('auto' = a smaller, faster one on a CPU, a more accurate one on a GPU)")
    add_batch_size_option(g)
    add_device_option(g)
    g.add_argument("--show-top", type=int, help="example posts to print for each label")


def threshold_table(df, labels, score_cols, threshold):
    """Lines of 'posts flagged at different thresholds' (yours is marked *)."""
    thresholds = sorted({0.3, 0.5, 0.7, 0.9, threshold})
    width = max(len(label) for label in ["label", *labels])
    lines = ["  " + "label".ljust(width) + "".join(
        f"{('*' if t == threshold else '') + str(t):>8}" for t in thresholds)]
    for label, c in zip(labels, score_cols):
        lines.append("  " + label.ljust(width)
                     + "".join(f"{(df[c] >= t).sum():>8}" for t in thresholds))
    return lines


def run(cfg) -> Result:
    require("transformers", "nlp")
    labels = list(dict.fromkeys(cfg.labels or []))
    if not labels:
        die("Give at least one label, e.g.  --labels \"a scam\" \"something else\"")
    if "{}" not in cfg.hypothesis:
        die("--hypothesis must contain {} where the label goes, e.g. 'This post is about {}.'")

    df, col = load_posts(cfg)
    df = limit_rows(df, cfg.max_posts, cfg.sample)
    say(f"Labels: {labels}")
    say(f"That is {len(df) * len(labels):,} model passes - this can take a while on a CPU.")

    if cfg.model.strip().lower() == "auto":
        cfg.model = resolve_model(cfg.model, AUTO_MODELS["model"], cfg.device)
        say(f"Model: {cfg.model} (model = auto)")
    go_offline_if_ready(cfg.offline, [cfg.model])
    classifier = load_pipeline("zero-shot-classification", cfg.model, cfg.device)

    start = time.time()
    results = classifier(df[col].tolist(), labels, hypothesis_template=cfg.hypothesis,
                         multi_label=cfg.multi_label, batch_size=cfg.batch_size)
    if isinstance(results, dict):
        results = [results]
    say(f"Done in {time.time() - start:.1f} seconds")

    for label in labels:
        df[f"score_{label}"] = [round(r["scores"][r["labels"].index(label)], 4) for r in results]
    df["best_label"] = [r["labels"][0] for r in results]
    df["best_score"] = [round(r["scores"][0], 4) for r in results]
    score_cols = [f"score_{label}" for label in labels]
    df["flagged_labels"] = df[score_cols].apply(
        lambda row: "; ".join(lbl for lbl, c in zip(labels, score_cols)
                              if row[c] >= cfg.threshold), axis=1)

    heading("Posts flagged at different thresholds (yours is marked *):")
    for line in threshold_table(df, labels, score_cols, cfg.threshold):
        say(line)

    for label, c in zip(labels, score_cols):
        heading(f"Top {cfg.show_top} for '{label}':")
        for _, row in df.nlargest(cfg.show_top, c).iterrows():
            say(f"  {row[c]:.2f}  {short(row[col])}")

    unflagged = (df["flagged_labels"] == "").sum()
    say(f"\n{unflagged:,} of {len(df):,} posts reached no label at threshold "
        f"{cfg.threshold} - these need a human to read.")

    thresholds = sorted({0.3, 0.5, 0.7, 0.9, cfg.threshold})
    counts = [{"label": label, **{(f"{t} (yours)" if t == cfg.threshold else str(t)):
                                  int((df[c] >= t).sum()) for t in thresholds}}
              for label, c in zip(labels, score_cols)]
    overview = Section("Zero-shot classification").facts({
        "Labels": "; ".join(labels), "Hypothesis": cfg.hypothesis,
        "Threshold": cfg.threshold, "Multi-label": "yes" if cfg.multi_label else "no",
        "Posts classified": f"{len(df):,}",
        "Posts reaching no label": f"{unflagged:,} - these need a human to read"})
    overview.text("Scores say how well a post fits each label as worded here. Change the "
                  "wording of a label and the scores change too.")
    overview.table(counts, "Posts flagged at different thresholds")
    sections = [overview]
    for label, c in zip(labels, score_cols):
        top = posts_table(df.nlargest(cfg.show_top, c), col, first=[c])
        sections.append(Section(f"Top posts for '{label}'").table(top))
    return Result(frames={"results": df}, summary=sections, models_used=[cfg.model],
                  rows_in=len(df))
