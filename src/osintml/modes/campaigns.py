"""campaigns - find coordinated campaigns: many accounts posting near-identical text.

Ported from level4_speed_scale/cluster_posts.py --mode campaigns.
"""

from __future__ import annotations

from ..console import die
from ..options import add_embedding_options
from ..report import Section
from . import Result
from ._cluster import campaign_accounts, find_campaigns, prepare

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

OUTPUT  your posts with a 'group' column, a summary with one row per group,
        and the accounts that posted in flagged groups (most groups first)
"""
DATA = True
OUTPUTS = {"posts": "output", "summary": "summary_output", "accounts": "accounts_output"}
MODELS = [("model", "st")]
PROMPTS = [("similarity", "How alike must posts be to group them (0-1)", "float"),
           ("min_group_size", "Smallest group to report", "int"),
           ("burst", "Posts per hour needed to flag a group", "float")]


def add_arguments(p):
    g = p.add_argument_group("campaigns")
    g.add_argument("--similarity", type=float,
                   help="how alike posts must be to group them (0-1). Lower = looser groups")
    g.add_argument("--min-group-size", type=int, help="ignore smaller groups")
    g.add_argument("--burst", type=float, help="posts per hour needed to flag a group")
    g.add_argument("--min-accounts", type=int, help="different accounts needed to flag a group")
    g.add_argument("--show-top", type=int, help="groups to print")
    g.add_argument("--summary-output", help="group summary file ('' = don't save)")
    g.add_argument("--accounts-output",
                   help="accounts in flagged groups file ('' = don't save)")
    add_embedding_options(g)


def run(cfg) -> Result:
    df, col, vectors, account_col, time_col = prepare(cfg)
    summary = find_campaigns(df, col, vectors, cfg, account_col, time_col)
    if summary.empty:
        die("No groups found. Try a lower --similarity or --min-group-size.")
    overview = Section("Coordinated campaigns").facts({
        "Groups found": f"{len(summary):,} groups of {cfg.min_group_size}+ posts at "
                        f"similarity {cfg.similarity}",
        "Flag rule": f"{cfg.burst}+ posts per hour from {cfg.min_accounts}+ different accounts"})
    if "coordination_flag" in summary.columns:
        overview.facts({"Groups flagged": f"{int(summary['coordination_flag'].sum()):,}"})
        overview.text("A flagged group is many accounts posting near-identical text in a "
                      "short burst - a common sign of coordinated, inauthentic activity, "
                      "but also of news events, contests and copy-paste memes. Read the posts.")
    else:
        overview.text("Coordination is not scored: the data needs both an account column "
                      "and a time column.")
    overview.table(summary.head(cfg.show_top), f"Top {cfg.show_top} groups")
    sections = [overview]

    accounts = campaign_accounts(df, summary, account_col, time_col, cfg.show_top)
    if accounts is not None and not accounts.empty:
        repeat = int((accounts["flagged_groups"] >= 2).sum())
        sections.append(
            Section("Accounts in flagged groups")
            .facts({"Accounts": f"{len(accounts):,}",
                    "In 2+ flagged groups": f"{repeat:,}"})
            .text("Accounts that turn up in several different flagged groups are the "
                  "strongest leads: they pushed more than one campaign. Also look for "
                  "names that share a stem with different suffixes (e.g. name_real, "
                  "nameofficial, namex), a sign of accounts created as a batch.")
            .table(accounts.head(cfg.show_top), f"Top {cfg.show_top} accounts"))
    return Result(frames={"posts": df, "summary": summary, "accounts": accounts},
                  summary=sections, models_used=[cfg.model], rows_in=len(df))
