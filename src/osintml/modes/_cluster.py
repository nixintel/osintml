"""Shared by the campaigns and topics modes.

Ported from level4_speed_scale/cluster_posts.py, which did both with --mode.
find_campaigns and find_topics are unchanged apart from printing.
"""

from __future__ import annotations

import time

from ..console import heading, note, require, say, short
from ..io import limit_rows, load_posts, optional_column
from ..models import embed_for, go_offline_if_ready


def prepare(cfg, needs_sklearn=False):
    """Read the posts, find the account/time columns and embed the text.

    Returns (df, text_column, vectors, account_column, time_column).
    """
    require("sentence_transformers", "nlp")
    if needs_sklearn:
        require("sklearn", "nlp")
    import pandas as pd

    df, col = load_posts(cfg)
    df = limit_rows(df, cfg.max_posts, cfg.sample)
    account_col = optional_column(df, cfg.account_column, "account",
                                  needed_for="account information")
    time_col = optional_column(df, cfg.time_column, "time", needed_for="time information")
    if time_col:
        df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
        if df[time_col].isna().all():
            note(f"could not read any dates in '{time_col}', so time information is skipped.")
            time_col = None

    go_offline_if_ready(cfg.offline, [cfg.model])
    vectors = embed_for(cfg, df[col])
    return df, col, vectors, account_col, time_col


def find_campaigns(df, col, vectors, args, account_col, time_col):
    import pandas as pd
    from sentence_transformers.util import community_detection
    start = time.time()
    groups = community_detection(vectors, threshold=args.similarity,
                                 min_community_size=args.min_group_size)
    say(f"Found {len(groups)} groups of {args.min_group_size}+ similar posts "
        f"in {time.time() - start:.1f} seconds")
    df["group"] = pd.NA
    rows = []
    for number, members in enumerate(groups, start=1):
        g = df.iloc[members]
        df.loc[df.index[members], "group"] = number
        row = {"group": number, "posts": len(g),
               "accounts": g[account_col].nunique() if account_col else None}
        if time_col:
            first, last = g[time_col].min(), g[time_col].max()
            hours = max((last - first).total_seconds() / 3600, 0.1) if pd.notna(first) else None
            row.update(first_seen=first, last_seen=last,
                       time_span_hours=round(hours, 1) if hours else None,
                       posts_per_hour=round(len(g) / hours, 1) if hours else None)
        row["example"] = g[col].iloc[0]
        rows.append(row)
    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary
    if time_col and account_col:
        summary["coordination_flag"] = ((summary["posts_per_hour"] >= args.burst) &
                                        (summary["accounts"] >= args.min_accounts))
        summary = summary.sort_values(["coordination_flag", "posts_per_hour"], ascending=False)
    elif account_col:
        summary = summary.sort_values("accounts", ascending=False)
    else:
        summary = summary.sort_values("posts", ascending=False)

    heading(f"Top {args.show_top} groups (FLAG = {args.burst}+ posts/hour from "
            f"{args.min_accounts}+ accounts):")
    for _, r in summary.head(args.show_top).iterrows():
        flag = "FLAG " if r.get("coordination_flag") else "     "
        detail = f"{r['posts']:>4} posts"
        if account_col:
            detail += f" {r['accounts']:>4} accounts"
        if time_col and r.get("time_span_hours") is not None:
            detail += f" {r['time_span_hours']:>7}h {r['posts_per_hour']:>6}/h"
        say(f"  {flag}#{r['group']:<4}{detail}  {short(r['example'], 50)}")
    if not (time_col and account_col):
        say("  (Add --account-column and --time-column to score coordination.)")
    return summary


def campaign_accounts(df, summary, account_col, time_col, show_top=15):
    """One row per account that posted in a flagged group, busiest first.

    Ranked by how many different flagged groups the account appears in:
    an account that turns up in several campaigns is a stronger lead than one
    that posted a lot in a single group. Returns None when coordination was not
    scored (no account or time column).
    """
    import pandas as pd
    if not (account_col and time_col) or "coordination_flag" not in summary.columns:
        return None
    flagged = summary.loc[summary["coordination_flag"], "group"]
    f = df[df["group"].isin(flagged)]
    columns = ["account", "flagged_groups", "flagged_posts", "total_posts",
               "first_flagged", "last_flagged", "groups"]
    if f.empty:
        return pd.DataFrame(columns=columns)
    accounts = (f.groupby(account_col)
                 .agg(flagged_groups=("group", "nunique"),
                      flagged_posts=("group", "size"),
                      first_flagged=(time_col, "min"),
                      last_flagged=(time_col, "max"),
                      groups=("group", lambda g: " ".join(
                          f"#{int(n)}" for n in sorted(g.unique())))))
    accounts["total_posts"] = df[account_col].value_counts().reindex(accounts.index)
    accounts = (accounts.rename_axis("account").reset_index()
                        .sort_values(["flagged_groups", "flagged_posts", "account"],
                                     ascending=[False, False, True])[columns])

    repeat = accounts[accounts["flagged_groups"] >= 2]
    heading(f"Accounts in flagged groups: {len(accounts):,}, "
            f"of which {len(repeat):,} appear in 2+ flagged groups")
    for _, r in repeat.head(show_top).iterrows():
        say(f"  {short(str(r['account']), 30):<30} {r['flagged_groups']:>3} groups "
            f"{r['flagged_posts']:>4} posts   {short(r['groups'], 40)}")
    return accounts


def find_topics(df, col, vectors, args):
    import numpy as np
    import pandas as pd
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer
    df["topic"] = KMeans(n_clusters=args.topics, n_init=5, random_state=0).fit_predict(vectors)
    # Name each topic by the words that are most typical of it.
    tfidf = TfidfVectorizer(stop_words="english", max_features=5000,
                            token_pattern=r"(?u)\b[a-zA-Z]{3,}\b")
    matrix = tfidf.fit_transform(df[col])
    words = np.array(tfidf.get_feature_names_out())
    rows = []
    for topic in range(args.topics):
        mask = (df["topic"] == topic).to_numpy()
        mean = np.asarray(matrix[mask].mean(axis=0)).ravel()
        rows.append({"topic": topic, "posts": int(mask.sum()),
                     "top_words": ", ".join(words[mean.argsort()[::-1][:6]]),
                     "example": df.loc[mask, col].iloc[0]})
    summary = pd.DataFrame(rows).sort_values("posts", ascending=False)
    heading(f"{args.topics} topics (named by their most typical words):")
    for _, r in summary.head(args.show_top).iterrows():
        say(f"  topic {r['topic']:<3} {r['posts']:>5} posts   {r['top_words']}")
    return summary
