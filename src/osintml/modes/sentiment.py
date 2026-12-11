"""sentiment - score each post as positive or negative.

Ported from level2_pretrained/score_sentiment.py.
"""

from __future__ import annotations

import time

from ..console import heading, note, require, say, short
from ..io import limit_rows, read_table
from ..models import go_offline_if_ready, load_pipeline
from ..options import add_batch_size_option, add_device_option
from ..report import Section, posts_table
from . import Result

NAME = "sentiment"
HELP = "Score each post as positive or negative, and average by group"
DESCRIPTION = """\
Runs a ready-made sentiment model over every post and adds a score per label,
the winning label and its confidence. With positive and negative labels it
also adds sentiment_score (-1 = very negative, +1 = very positive) and
averages it by a column of your choice (e.g. account).

EXAMPLES
  osintml sentiment posts.csv
  osintml sentiment posts.csv --group-by account
  osintml sentiment posts.csv --model cardiffnlp/twitter-roberta-base-sentiment-latest

OUTPUT  your data plus score_<label>, label, confidence and sentiment_score
"""
DATA = True
OUTPUTS = {"results": "output"}
MODELS = [("model", "hf")]
PROMPTS = [("group_by", "Average the sentiment by which column? ('' = none)", "column"),
           ("max_posts", "How many posts (0 = all)", "int")]


def add_arguments(p):
    g = p.add_argument_group("sentiment")
    g.add_argument("--model", help="Hugging Face sentiment model")
    g.add_argument("--group-by", metavar="COLUMN", help="column to average by ('' = none)")
    add_batch_size_option(g)
    add_device_option(g)
    g.add_argument("--show-top", type=int, help="most negative / positive posts to print")


def run(cfg) -> Result:
    require("transformers", "nlp")
    df, col = read_table(cfg.input, cfg.text_column)
    df = limit_rows(df, cfg.max_posts, cfg.sample)

    go_offline_if_ready(cfg.offline, [cfg.model])
    model = load_pipeline("text-classification", cfg.model, cfg.device, top_k=None)

    start = time.time()
    results = model(df[col].tolist(), batch_size=cfg.batch_size, truncation=True)
    seconds = time.time() - start
    say(f"Scored {len(df):,} posts in {seconds:.1f} seconds "
        f"({len(df) / max(seconds, 1e-6):,.0f} per second)")

    labels = sorted({r["label"] for scores in results for r in scores})
    for label in labels:
        df[f"score_{label.lower()}"] = [
            round(next(r["score"] for r in scores if r["label"] == label), 4) for scores in results]
    df["label"] = [max(scores, key=lambda r: r["score"])["label"] for scores in results]
    df["confidence"] = [round(max(r["score"] for r in scores), 4) for scores in results]

    lower = {label.lower(): label for label in labels}
    pos = next((lower[k] for k in lower if k.startswith("pos")), None)
    neg = next((lower[k] for k in lower if k.startswith("neg")), None)

    label_counts = df["label"].value_counts()
    overview = Section("Sentiment").facts({"Posts scored": f"{len(df):,}"}).table(
        [{"label": k, "posts": int(n), "share": f"{n / len(df):.0%}"}
         for k, n in label_counts.items()], "Labels")
    sections = [overview]
    heading("Labels:")
    for label, n in df["label"].value_counts().items():
        say(f"  {label:<12} {n:>6}  ({n / len(df):.0%})")

    if pos and neg:
        df["sentiment_score"] = (df[f"score_{pos.lower()}"] - df[f"score_{neg.lower()}"]).round(4)
        unique = df.drop_duplicates(col)
        for title, rows in (("most NEGATIVE", unique.nsmallest(cfg.show_top, "sentiment_score")),
                            ("most POSITIVE", unique.nlargest(cfg.show_top, "sentiment_score"))):
            heading(f"The {cfg.show_top} {title} posts:")
            for _, row in rows.iterrows():
                say(f"  {row['sentiment_score']:+.2f}  {short(row[col])}")
            sections.append(Section(f"The {cfg.show_top} {title} posts").table(
                posts_table(rows, col, first=["sentiment_score"])))
        if cfg.group_by and cfg.group_by in df.columns:
            heading(f"Average sentiment_score by '{cfg.group_by}' (-1 negative, +1 positive):")
            summary = df.groupby(cfg.group_by)["sentiment_score"].agg(["mean", "count"])
            for name, row in summary.sort_values("mean").iterrows():
                say(f"  {name!s:<30} {row['mean']:+.2f}   ({int(row['count'])} posts)")
            sections.append(Section(f"Average sentiment by '{cfg.group_by}'").text(
                "-1 = very negative, +1 = very positive.").table(
                summary.sort_values("mean").reset_index().rename(
                    columns={"mean": "average", "count": "posts"}).round({"average": 2})))
        elif cfg.group_by:
            note(f"no '{cfg.group_by}' column to group by - use --group-by to choose one.")
    else:
        say(f"\nThis model's labels are {labels}, so no single sentiment_score was made.")

    return Result(frames={"results": df}, summary=sections, models_used=[cfg.model],
                  rows_in=len(df))
