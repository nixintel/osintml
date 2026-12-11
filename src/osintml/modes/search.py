"""search - find posts by MEANING, not exact words (semantic search).

Ported from level4_speed_scale/semantic_search.py.
"""

from __future__ import annotations

import argparse

from ..console import die, heading, require, say, short
from ..io import limit_rows, read_table, resolve_path
from ..models import embed_for, go_offline_if_ready, load_embedder
from ..options import add_embedding_options
from ..report import Section, posts_table
from . import Result

NAME = "search"
HELP = "Find posts by meaning, not exact words (semantic search)"
DESCRIPTION = """\
Each post is turned into a meaning-vector (an embedding) once; each question
is compared with all of them in one step. Finds "send me crypto and I'll pay
you back double" from the question "someone offering to make me rich quickly",
which shares no keywords with it. Near-identical results are folded into one
line that says how many copies there were.

EXAMPLES
  osintml search posts.csv --query "selling stolen passwords"
  osintml search posts.csv --query "where is the protest" "who is recruiting" --top-k 20
  osintml search posts.csv --query-file questions.txt
  osintml search posts.csv --interactive

OUTPUT  one row per result: query, rank, score, similar_copies + the post's columns
"""
DATA = True
OUTPUTS = {"results": "output"}
MODELS = [("model", "st")]
PROMPTS = [("query", "Questions to search for", "list"),
           ("top_k", "Results per question", "int")]


def add_arguments(p):
    g = p.add_argument_group("search")
    g.add_argument("--query", nargs="+", metavar="QUESTION",
                   help="one or more questions in quotes (default: the queries in the settings)")
    g.add_argument("--query-file", metavar="FILE",
                   help="file with one question per line (lines starting with # are ignored)")
    g.add_argument("--interactive", action=argparse.BooleanOptionalAction,
                   help="type questions one by one")
    g.add_argument("--top-k", type=int, help="results per query")
    g.add_argument("--min-score", type=float, help="drop results below this similarity")
    g.add_argument("--collapse-duplicates", action=argparse.BooleanOptionalAction,
                   help="fold near-identical results into one line")
    g.add_argument("--duplicate-similarity", type=float,
                   help="how alike two results must be to count as copies")
    add_embedding_options(g)


def search(query, df, col, vectors, model, args):
    """Return a list of result dicts for one query, best first."""
    import numpy as np
    q = model.encode(query, normalize_embeddings=True)
    scores = vectors @ q                 # similarity to every post in one step
    results, shown = [], []              # shown = row numbers of the results kept so far
    for i in np.argsort(-scores):
        score = float(scores[i])
        if score < args.min_score:
            break
        if args.collapse_duplicates and shown:
            # Is this post a near-copy of a result we already have?
            closeness = vectors[shown] @ vectors[i]
            best = int(closeness.argmax())
            if closeness[best] >= args.duplicate_similarity:
                results[best]["similar_copies"] += 1
                continue
        if len(results) >= args.top_k:
            # Keep counting copies a little further down the list, then stop.
            if not args.collapse_duplicates or score < results[-1]["score"] - 0.1:
                break
            continue
        results.append({"query": query, "rank": len(results) + 1, "score": round(score, 4),
                        "similar_copies": 1, **df.iloc[i].to_dict()})
        shown.append(i)
    return results


def gather_queries(cfg) -> list[str]:
    """--query, plus --query-file; the queries in the settings if neither is given."""
    queries = list(getattr(cfg, "query", None) or [])
    if cfg.query_file:
        p = resolve_path(cfg.query_file)
        if not p.exists():
            die(f"Query file not found: {cfg.query_file}")
        lines = (ln.strip() for ln in p.read_text(encoding="utf-8").splitlines())
        queries += [ln for ln in lines if ln and not ln.startswith("#")]   # skip comments
    if not queries and not cfg.interactive:
        queries = list(cfg.queries or [])
    return queries


def run(cfg) -> Result:
    require("sentence_transformers", "nlp")
    import pandas as pd

    queries = gather_queries(cfg)
    df, col = read_table(cfg.input, cfg.text_column)
    df = limit_rows(df, cfg.max_posts, cfg.sample)
    go_offline_if_ready(cfg.offline, [cfg.model])
    vectors = embed_for(cfg, df[col])
    model = load_embedder(cfg.model, cfg.device)

    all_results = []
    sections = []

    def ask(query):
        results = search(query, df, col, vectors, model, cfg)
        words = [w for w in query.lower().split() if len(w) > 2]
        keyword_hits = df[col].str.lower().apply(lambda t: all(w in t for w in words)).sum()
        heading(f"QUERY: {query}")
        for r in results:
            copies = f" (x{r['similar_copies']})" if r["similar_copies"] > 1 else ""
            say(f"  {r['rank']:>2}. {r['score']:.2f}  {short(r[col], 80)}{copies}")
        say(f"  (a keyword search needing all those words finds {keyword_hits} posts)")
        all_results.extend(results)
        sec = Section(f"Search: {query}").text(
            f"{len(results)} results. similar_copies = near-identical posts folded into this "
            f"one. For comparison, a keyword search needing all the words finds "
            f"{keyword_hits} posts.")
        if results:
            sec.table(posts_table(pd.DataFrame(results), col,
                                  first=["rank", "score", "similar_copies"]))
        sections.append(sec)

    for q in queries:
        ask(q)
    if cfg.interactive:
        say("\nType a question and press Enter (blank line to finish).")
        while True:
            try:
                q = input("\nSearch: ").strip()
            except EOFError:
                break
            if not q:
                break
            ask(q)

    frames = {"results": pd.DataFrame(all_results)} if all_results else {}
    return Result(frames=frames, summary=sections, models_used=[cfg.model], rows_in=len(df))
