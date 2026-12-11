"""topics - group posts into topics to see what a large dataset is about.

Ported from level4_speed_scale/cluster_posts.py --mode topics.
"""

from __future__ import annotations

from ..console import die
from ..options import add_embedding_options
from . import Result
from ._cluster import find_topics, prepare

NAME = "topics"
HELP = "Group posts into topics to see what a large dataset is about"
DESCRIPTION = """\
Splits all posts into a fixed number of topics by meaning (k-means on
embeddings) and names each topic by its most typical words. Useful as a
first look at thousands of posts you have not read.

EXAMPLES
  osintml topics posts.csv
  osintml topics posts.csv --topics 15

OUTPUT  your posts with a 'topic' column + a summary with one row per topic
"""
DATA = True
OUTPUTS = {"posts": "output", "summary": "summary_output"}
MODELS = [("model", "st")]


def add_arguments(p):
    g = p.add_argument_group("topics")
    g.add_argument("--topics", type=int, help="how many topics to find")
    g.add_argument("--show-top", type=int, help="topics to print")
    g.add_argument("--summary-output", help="topic summary file ('' = don't save)")
    add_embedding_options(g)


def run(cfg) -> Result:
    if cfg.topics < 2:
        die("--topics must be at least 2.")
    df, col, vectors, _account_col, _time_col = prepare(cfg, needs_sklearn=True)
    if len(df) < cfg.topics:
        die(f"Only {len(df)} posts - too few for {cfg.topics} topics. Use a lower --topics.")
    summary = find_topics(df, col, vectors, cfg)
    return Result(frames={"posts": df, "summary": summary}, models_used=[cfg.model],
                  rows_in=len(df))
