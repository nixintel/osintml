"""campaigns - find coordinated campaigns: many accounts posting near-identical text.

Ported from level4_speed_scale/cluster_posts.py --mode campaigns.
"""

from __future__ import annotations

from ..console import die
from ..options import add_embedding_options
from . import Result
from ._cluster import find_campaigns, prepare

NAME = "campaigns"
HELP = "Find coordinated campaigns: many accounts posting near-identical text in a burst"
DESCRIPTION = """\
Groups posts that say the same thing in slightly different words (by meaning,
using embeddings), then measures each group: how many posts, how many
different accounts, and how fast they were posted. Groups posted quickly by
many accounts are FLAGGED - a classic sign of inauthentic, coordinated activity.
Busy groups spread over weeks are usually organic (popular phrases, spam).

EXAMPLES
  osintml campaigns posts.csv
  osintml campaigns posts.csv --similarity 0.8 --min-group-size 5
  osintml campaigns chat.json --burst 10 --min-accounts 3

OUTPUT  your posts with a 'group' column + a summary with one row per group
"""
DATA = True
OUTPUTS = {"posts": "output", "summary": "summary_output"}
MODELS = [("model", "st")]


def add_arguments(p):
    g = p.add_argument_group("campaigns")
    g.add_argument("--similarity", type=float,
                   help="how alike posts must be to group them (0-1). Lower = looser groups")
    g.add_argument("--min-group-size", type=int, help="ignore smaller groups")
    g.add_argument("--burst", type=float, help="posts per hour needed to flag a group")
    g.add_argument("--min-accounts", type=int, help="different accounts needed to flag a group")
    g.add_argument("--show-top", type=int, help="groups to print")
    g.add_argument("--summary-output", help="group summary file ('' = don't save)")
    add_embedding_options(g)


def run(cfg) -> Result:
    df, col, vectors, account_col, time_col = prepare(cfg)
    summary = find_campaigns(df, col, vectors, cfg, account_col, time_col)
    if summary.empty:
        die("No groups found. Try a lower --similarity or --min-group-size.")
    return Result(frames={"posts": df, "summary": summary}, models_used=[cfg.model],
                  rows_in=len(df))
