"""sentiment - score each post as negative, neutral or positive."""

from __future__ import annotations

import re
import time

from ..console import die, heading, note, require, say, short, warn
from ..io import (
    TIME_COLUMN_GUESSES,
    guess_time_column_by_content,
    limit_rows,
    optional_column,
    parse_times,
    read_table,
)
from ..models import go_offline_if_ready, load_pipeline
from ..options import add_batch_size_option, add_device_option
from ..report import Section, posts_table
from . import Result

NAME = "sentiment"
HELP = "Score each post as negative, neutral or positive, and average by group"
DESCRIPTION = """\
Runs a ready-made sentiment model over every post and adds a score per label,
the winning label and its confidence. With positive and negative labels it
also adds sentiment_score (-1 = very negative, +1 = very positive) and
averages it by a column of your choice (e.g. account).

--filter scores only the posts that mention a company, brand or keyword. Matching
ignores case and takes whole words: "contoso" finds Contoso, #contoso and
@contoso, but not ContosoBank; end a term with * to match the start of words
("contoso*" also finds ContosoBank). A phrase in quotes matches those words in
order. Give several terms to keep posts that mention any of them.

--timeline hourly|daily|weekly|monthly counts the posts and averages their
sentiment per period, using the time column. Periods with no posts are kept, so
gaps show.

EXAMPLES
  osintml sentiment posts.csv
  osintml sentiment posts.csv --group-by account
  osintml sentiment posts.csv --filter contoso --timeline daily --report contoso.html
  osintml sentiment posts.csv --filter "contoso bank" "contoso*" --timeline weekly
  osintml sentiment posts.csv --model distilbert/distilbert-base-uncased-finetuned-sst-2-english

OUTPUT  your data plus score_<label>, label, confidence and sentiment_score
        (and filter_match with --filter); with --timeline also one row per period
"""
DATA = True
OUTPUTS = {"results": "output", "timeline": "timeline_output"}
MODELS = [("model", "hf")]
TIMELINES = ["none", "hourly", "daily", "weekly", "monthly"]
PROMPTS = [("filter", "Only score posts mentioning these words or phrases (none = all posts)",
            "list"),
           ("group_by", "Average the sentiment by which column? ('' = none)", "column"),
           ("timeline", "Show sentiment over time", "choice", TIMELINES),
           ("max_posts", "How many posts (0 = all)", "int")]


def add_arguments(p):
    g = p.add_argument_group("sentiment")
    g.add_argument("--model", help="Hugging Face sentiment model")
    g.add_argument("--filter", nargs="*", metavar="TERM",
                   help="only score posts mentioning any of these words or phrases "
                        "(whole words, any case; end with * for word starts)")
    g.add_argument("--group-by", metavar="COLUMN", help="column to average by ('' = none)")
    g.add_argument("--timeline", choices=TIMELINES,
                   help="average sentiment per hour, day, week or month (needs a time column)")
    g.add_argument("--timeline-output", metavar="FILE",
                   help="file for the timeline ('' = don't save it)")
    add_batch_size_option(g)
    add_device_option(g)
    g.add_argument("--show-top", type=int, help="most negative / positive posts to print")


def term_pattern(term: str) -> str:
    """A regex for one --filter term: whole words, any whitespace between them, * = more letters."""
    words = [re.escape(w).replace(r"\*", r"\w*") for w in term.split()]
    return r"(?<!\w)" + r"\s+".join(words) + r"(?!\w)"


def filter_posts(df, col, terms):
    """Keep the rows whose text mentions any term, and say which terms in filter_match."""
    import pandas as pd
    texts = df[col].fillna("").astype(str)
    hits = pd.DataFrame({t: texts.str.contains(term_pattern(t), flags=re.IGNORECASE, regex=True)
                         for t in terms}, index=df.index)
    keep = hits.any(axis=1)
    kept = df[keep].copy()
    kept["filter_match"] = ["; ".join(t for t, hit in zip(terms, row) if hit)
                            for row in hits[keep].itertuples(index=False, name=None)]
    return kept.reset_index(drop=True)


MAX_PERIODS = 100_000       # more than this, and the timeline is too fine for the time span
PERIOD_LENGTH = {"hourly": "1h", "daily": "1D", "weekly": "7D", "monthly": "28D"}
LEAVE_OUT = "or leave out --timeline to score the posts without one."


def examples(values, n: int = 3) -> str:
    shown = [repr(short(str(v), 40)) for v in values.dropna().drop_duplicates().head(n)]
    return ", ".join(shown) if shown else "the column is empty"


def find_time_column(df, cfg, text_col) -> str:
    """The column --timeline reads: by setting, by name, then by content. Stops if none."""
    if not cfg.time_column:
        die(f"--timeline needs to know when each post was made, but --time-column is '' "
            f"(no time column).\n       Columns are: {list(df.columns)}\n"
            f"       Name the column with --time-column COLUMN, {LEAVE_OUT}")
    found = optional_column(df, cfg.time_column, "time")   # stops if a named column is missing
    if found:
        return found
    found = guess_time_column_by_content(df, skip={text_col})
    if found:
        note(f"no '{cfg.time_column}' column, using '{found}' as the time column (its values "
             f"read as dates and times, e.g. {examples(df[found])}). "
             f"Use --time-column to choose another.")
        return found
    die(f"--timeline needs to know when each post was made, but no time column was found.\n"
        f"       No column has a usual name ({', '.join(TIME_COLUMN_GUESSES)}) and none "
        f"holds values that read as dates.\n"
        f"       Columns are: {list(df.columns)}\n"
        f"       Name the column with --time-column COLUMN, {LEAVE_OUT}")


def read_post_times(df, time_col, text_col):
    """Parse the time column, stopping if nothing in it reads as a time."""
    when = parse_times(df[time_col])
    unread = df[time_col][when.isna()]
    if len(unread) == len(df):
        other = guess_time_column_by_content(df, skip={text_col, time_col})
        hint = f" The '{other}' column looks like times: try --time-column {other}." \
            if other else ""
        die(f"--timeline can't read any of the values in the '{time_col}' column as a date "
            f"and time (e.g. {examples(df[time_col])}).{hint}\n"
            f"       Columns are: {list(df.columns)}\n"
            f"       Name the right column with --time-column COLUMN, {LEAVE_OUT}")
    if len(unread):
        share = len(unread) / len(df)
        warn(f"{len(unread):,} of {len(df):,} posts ({share:.0%}) have a time in '{time_col}' "
             f"that can't be read (e.g. {examples(unread)}); they are left out of the timeline."
             + (" Check that this is the right column (--time-column)." if share > 0.5 else ""))
    return when


def check_span(when, every: str):
    """Stop before building a timeline with millions of empty periods."""
    import pandas as pd
    first, last = when.min(), when.max()
    periods = (last - first) / pd.Timedelta(PERIOD_LENGTH[every]) + 1
    if periods > MAX_PERIODS:
        die(f"The posts run from {first:%Y-%m-%d} to {last:%Y-%m-%d}: that is about "
            f"{periods:,.0f} {every} periods, too many to show.\n"
            f"       Use a longer period (e.g. --timeline monthly), or check the time column "
            f"for wrong dates.")


def timeline_table(df, when, every: str, labels, has_score: bool):
    """One row per period from the first post to the last, empty periods included."""
    import pandas as pd
    if every == "hourly":
        keys = when.dt.floor("60min")
        periods = pd.date_range(keys.min(), keys.max(), freq="60min")
        fmt = "%Y-%m-%d %H:00"
    else:
        freq = {"daily": "D", "weekly": "W", "monthly": "M"}[every]
        p = when.dt.to_period(freq)
        keys = p.dt.start_time
        periods = pd.period_range(p.min(), p.max(), freq=freq).start_time
        fmt = {"daily": "%Y-%m-%d", "weekly": "week of %Y-%m-%d", "monthly": "%Y-%m"}[every]
    groups = df.groupby(keys)
    out = pd.DataFrame({"period": [t.strftime(fmt) for t in periods]})
    out["posts"] = groups.size().reindex(periods, fill_value=0).to_numpy()
    if has_score:
        out["average_sentiment"] = (groups["sentiment_score"].mean().reindex(periods)
                                    .round(2) + 0.0).to_numpy()      # + 0.0 turns -0.0 into 0.0
    counts = pd.crosstab(keys, df["label"]).reindex(index=periods, columns=labels, fill_value=0)
    for label in labels:
        out[label.lower()] = counts[label].to_numpy()
    return out


def run(cfg) -> Result:
    require("transformers", "nlp")
    df, col = read_table(cfg.input, cfg.text_column)
    terms = [t.strip() for t in (cfg.filter or []) if t and t.strip()]
    timeline = bool(cfg.timeline) and cfg.timeline != "none"
    if timeline:      # check the times before the filter and before loading the model
        time_col = find_time_column(df, cfg, col)
        df[WHEN] = read_post_times(df, time_col, col)
    rows_read = len(df)
    if terms:
        df = filter_posts(df, col, terms)
        say(f"{len(df):,} of {rows_read:,} posts mention {' or '.join(repr(t) for t in terms)}")
        if df.empty:
            die("No posts match --filter. Check the spelling, or end a term with * "
                "to match the start of words (e.g. contoso*).")
    df = limit_rows(df, cfg.max_posts, cfg.sample)
    when = df.pop(WHEN) if timeline else None
    if timeline:
        if when.isna().all():
            die(f"None of the posts left after --filter has a readable time in '{time_col}', "
                f"so there is no timeline. {LEAVE_OUT[0].upper()}{LEAVE_OUT[1:]}")
        check_span(when.dropna(), cfg.timeline)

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
    facts = {"Posts scored": f"{len(df):,}"}
    if terms:
        facts["Filter"] = (f"{' or '.join(terms)} (whole words, any case): "
                           f"{rows_read:,} posts read, {len(df):,} mention it")
    overview = Section("Sentiment").facts(facts).table(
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

    table = None
    if timeline:
        table, section = make_timeline(df, when, cfg, time_col, labels, bool(pos and neg))
        sections.append(section)

    return Result(frames={"results": df, "timeline": table}, summary=sections,
                  models_used=[cfg.model], rows_in=len(df))


SHOWN_PERIODS = 60          # periods printed on screen; the timeline file has them all
MAX_REPORT_PERIODS = 400    # periods in the report table (a year of days fits)


WHEN = "_osintml_when"      # parsed times, carried through --filter and --max-posts


def make_timeline(df, when, cfg, time_col, labels, has_score):
    unread = int(when.isna().sum())
    table = timeline_table(df[when.notna()], when[when.notna()], cfg.timeline, labels, has_score)
    title = f"Sentiment {cfg.timeline}"
    heading(title + (" (average -1 negative, +1 positive):" if has_score else ":"))
    for row in table.head(SHOWN_PERIODS).itertuples(index=False):
        average = f"  {row.average_sentiment:+.2f}" if has_score and row.posts else ""
        say(f"  {row.period:<20} {row.posts:>6} post{'' if row.posts == 1 else 's'}{average}")
    if len(table) > SHOWN_PERIODS:
        say(f"  ... and {len(table) - SHOWN_PERIODS:,} more periods in the timeline file")
    text = (f"Times from the '{time_col}' column. One row per period, from the first post to "
            f"the last; periods with no posts are kept so gaps show. Times with a time zone "
            f"are converted to UTC.")
    if has_score:
        text += " average_sentiment: -1 = very negative, +1 = very positive."
    if unread:
        text += f" {unread:,} posts with no readable time are left out."
    section = Section(title).text(text).table(table, max_rows=MAX_REPORT_PERIODS)
    return table, section
