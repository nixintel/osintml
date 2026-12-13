"""train - train your own classifier from labelled examples.

Ported from level5_train_your_own/train_classifier.py. The saved bundle keeps
the same keys, so models from the lab tool load in `osintml apply` and vice
versa; "osintml_version" and "format" are added.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from .. import __version__
from ..config import output_path
from ..console import die, heading, require, say, short, warn
from ..io import limit_rows, read_table, resolve_path
from ..models import embed_for, go_offline_if_ready
from ..options import add_device_option
from ..report import Section, report_table
from . import Result

NAME = "train"
HELP = "Train your own classifier from labelled examples"
DESCRIPTION = """\
Learns from a file of posts you have labelled yourself (e.g. scam / not_scam),
tests itself on a held-back part of the data, and saves a model that
`osintml apply` can run on new posts.

Two methods: 'tfidf' learns from the words used (fast, explainable: it shows
the words it relies on); 'embeddings' learns from meaning (copes better with
new wording). 'both' trains each and keeps the better one.

The honest test is data from a DIFFERENT source than the training data:
give some with --extra-test.

EXAMPLES
  osintml train labelled.csv
  osintml train labelled.csv --label-column category --method tfidf
  osintml train labelled.csv --extra-test other_source.csv --output scam_model.joblib

OUTPUT  a .joblib model + a .json model card describing how it was made
"""
DATA = True
OUTPUTS = {}
MODELS = [("embedding_model", "st")]
PROMPTS = [("label_column", "Which column holds your labels", "column"),
           ("method", "Method", "choice", ["tfidf", "embeddings", "both"]),
           ("extra_test", ("Labelled file from a DIFFERENT source, for an honest test "
                           "('' = none)"), "file")]
BUNDLE_FORMAT = 1


def add_arguments(p):
    g = p.add_argument_group("train")
    g.add_argument("--label-column", help="column holding your labels")
    g.add_argument("--method", choices=["tfidf", "embeddings", "both"], help="how to learn")
    g.add_argument("--embedding-model", help="sentence-transformers model (embeddings method)")
    g.add_argument("--test-fraction", type=float, help="share of the data held back as the exam")
    g.add_argument("--extra-test", metavar="FILE",
                   help="labelled file from a different source, for an honest second test")
    g.add_argument("--balance-classes", action=argparse.BooleanOptionalAction,
                   help="give rare labels extra weight")
    g.add_argument("--c", type=float, dest="c",
                   help="regularisation strength C (higher = less regularisation)")
    g.add_argument("--ngram-max", type=int, help="tfidf: 1 = single words, 2 = also word pairs")
    g.add_argument("--fit-on-all", dest="fit_on_all_data", action=argparse.BooleanOptionalAction,
                   help="retrain on all rows before saving")
    g.add_argument("--show-mistakes", type=int, help="test mistakes to print")
    g.add_argument("--seed", type=int, help="random seed for the train/test split")
    add_device_option(g)
    g.add_argument("--cache", dest="embedding_cache", action=argparse.BooleanOptionalAction,
                   help="save embeddings so a re-run on the same posts is instant")
    g.add_argument("--cache-dir", metavar="FOLDER",
                   help="where to save them ('' = your user cache folder)")


def make_classifier(args):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(max_iter=2000, C=args.c,
                              class_weight="balanced" if args.balance_classes else None)


def build(method, args):
    """Return an object with fit(texts, labels) / predict_proba(texts)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline
    if method == "tfidf":
        return make_pipeline(
            TfidfVectorizer(ngram_range=(1, args.ngram_max), sublinear_tf=True, min_df=2),
            make_classifier(args))
    return make_classifier(args)       # embeddings: features are computed separately


def features(method, texts, args):
    return list(texts) if method == "tfidf" else embed_for(args, texts, args.embedding_model)


def evaluate(title, truth, predicted, section=None):
    """Print precision/recall per label and a confusion matrix. Returns macro F1.
    With a report Section, the same tables are added to it."""
    import pandas as pd
    from sklearn.metrics import classification_report, f1_score
    heading(f"--- {title} ---")
    say(classification_report(truth, predicted, digits=3, zero_division=0))
    matrix = pd.crosstab(pd.Series(list(truth), name="actual"),
                         pd.Series(list(predicted), name="predicted"))
    say("Confusion matrix (rows = the real answer, columns = what the model said):")
    say(matrix.to_string())
    if section is not None:
        section.table(report_table(classification_report(
            truth, predicted, zero_division=0, output_dict=True)), title)
        section.table(matrix.reset_index(), "Confusion matrix (rows = the real answer)")
    return f1_score(truth, predicted, average="macro", zero_division=0)


def top_words(model, how_many=12):
    """For TF-IDF models: the words that push hardest towards each label.
    Prints them and returns {label: [words]}."""
    vectoriser, clf = model.steps[0][1], model.steps[-1][1]
    words = vectoriser.get_feature_names_out()
    classes = list(clf.classes_)
    rows = [(classes[1], clf.coef_[0])] if len(classes) == 2 else list(zip(classes, clf.coef_))
    found = {}
    for label, weights in rows:
        best = weights.argsort()[::-1][:how_many]
        found[label] = [words[i] for i in best]
        say(f"  Words pointing to '{label}': " + ", ".join(found[label]))
    if len(classes) == 2:
        best = clf.coef_[0].argsort()[:how_many]
        found[classes[0]] = [words[i] for i in best]
        say(f"  Words pointing to '{classes[0]}': " + ", ".join(found[classes[0]]))
    return found


def check_extra_labels(trained, extra_labels):
    """Stop on --extra-test labels the model can't know; warn on ones it lacks.

    A label spelled differently ("fraud" for "scam") is never predicted, so every
    row with it counts as wrong and the score is meaningless, not just low.
    """
    found = set(extra_labels)
    unknown = sorted(found - trained)
    if unknown:
        counts = extra_labels.value_counts()
        detail = ", ".join(f"'{lbl}' ({counts[lbl]:,} rows)" for lbl in unknown)
        die(f"--extra-test has labels that are not in the training data: {detail}.\n"
            f"       Training labels: {', '.join(sorted(trained))}.\n"
            f"       Rename them to match (labels must match exactly, case included).")
    missing = sorted(trained - found)
    if missing:
        warn(f"--extra-test has no rows labelled {', '.join(missing)}, so the score "
             f"there does not measure {'that label' if len(missing) == 1 else 'those labels'}.")


def run(cfg) -> Result:
    require("sklearn", "nlp")
    require("joblib", "nlp")
    if cfg.method in ("embeddings", "both"):
        require("sentence_transformers", "nlp")
    if not 0 < cfg.test_fraction < 1:
        die("--test-fraction must be between 0 and 1, e.g. 0.2")
    import joblib
    from sklearn.model_selection import train_test_split

    df, col = read_table(cfg.input, cfg.text_column)
    if cfg.label_column not in df.columns:
        die(f"No label column '{cfg.label_column}'. Columns are: {list(df.columns)}\n"
            f"       Use --label-column to pick the one holding your labels.")
    df = limit_rows(df, cfg.max_posts, cfg.sample)
    df = df.dropna(subset=[cfg.label_column])
    df[cfg.label_column] = df[cfg.label_column].astype(str).str.strip()

    counts = df[cfg.label_column].value_counts()
    heading("Labels in the training data:")
    for label, n in counts.items():
        say(f"  {label:<25} {n:>6}  ({n / len(df):.0%})")
    if len(counts) < 2:
        die("You need at least two different labels to train a classifier.")
    if counts.min() < 10:
        warn("some labels have fewer than 10 examples - results will be unreliable.")
    target = counts.index[-1]          # the rarest label - usually the thing you hunt for
    overview = Section("Training data").table(
        [{"label": k, "rows": int(n), "share": f"{n / len(df):.0%}"} for k, n in counts.items()])
    sections = [overview]

    stratify = df[cfg.label_column] if counts.min() >= 2 else None
    train, test = train_test_split(df, test_size=cfg.test_fraction, random_state=cfg.seed,
                                   stratify=stratify)
    say(f"\nSplit: {len(train):,} rows to learn from, {len(test):,} held back for testing.")
    overview.facts({"Rows to learn from": f"{len(train):,}",
                    "Rows held back for testing": f"{len(test):,}",
                    "Target label": f"{target} (the rarest)"})

    extra = None
    if cfg.extra_test:
        extra, extra_col = read_table(cfg.extra_test, cfg.text_column)
        if cfg.label_column not in extra.columns:
            die(f"--extra-test file has no '{cfg.label_column}' column. Its columns are: "
                f"{', '.join(map(str, extra.columns))}.\n"
                f"       It needs a '{cfg.label_column}' column with the same labels as the "
                f"training data ({', '.join(sorted(counts.index))}).\n"
                f"       If it has its own categories, map them onto those labels first.")
        extra = extra.rename(columns={extra_col: col}).dropna(subset=[cfg.label_column])
        extra[cfg.label_column] = extra[cfg.label_column].astype(str).str.strip()
        check_extra_labels(set(counts.index), extra[cfg.label_column])

    methods = ["tfidf", "embeddings"] if cfg.method == "both" else [cfg.method]
    if "embeddings" in methods:
        go_offline_if_ready(cfg.offline, [cfg.embedding_model])
    scores, models = {}, {}
    for method in methods:
        heading(f"==================== {method.upper()} ====================")
        model = build(method, cfg)
        method_section = Section(f"Method: {method}")
        sections.append(method_section)
        start = time.time()
        model.fit(features(method, train[col], cfg), train[cfg.label_column])
        say(f"Trained in {time.time() - start:.2f} seconds")
        predicted = model.predict(features(method, test[col], cfg))
        scores[method] = evaluate(f"{method}: held-back test set", test[cfg.label_column],
                                  predicted, method_section)
        if extra is not None:
            extra_pred = model.predict(features(method, extra[col], cfg))
            scores[method] = evaluate(f"{method}: EXTRA test file (different source)",
                                      extra[cfg.label_column], extra_pred, method_section)
        models[method] = (model, predicted)

    best = max(scores, key=scores.get)
    if len(methods) > 1:
        basis = "extra test file" if extra is not None else "held-back test set"
        if abs(scores["tfidf"] - scores["embeddings"]) < 0.005:
            best = "embeddings"
            say(f"\nBoth methods scored the same on the {basis}. Keeping 'embeddings', which "
                "usually copes better with new wording.\nTo decide properly, add "
                "--extra-test with labelled data from a different source.")
        else:
            say(f"\nBest method: {best} (macro F1 {scores[best]:.3f} on the {basis})")
    model, predicted = models[best]
    basis = "extra test file" if extra is not None else "held-back test set"
    result_section = Section("Result").facts({
        "Kept": best, "Macro F1": f"{scores[best]:.3f} on the {basis}",
        **({f"Macro F1 ({m})": f"{s:.3f}" for m, s in scores.items()} if len(scores) > 1 else {})})
    if extra is None:
        result_section.text("Tested only on held-back rows from the SAME source as the "
                            "training data. Expect lower accuracy on posts from elsewhere; "
                            "--extra-test gives an honest measure.")
    sections.append(result_section)

    wrong = test.assign(predicted=predicted)
    wrong = wrong[wrong[cfg.label_column] != wrong["predicted"]]
    heading(f"{len(wrong)} test rows the {best} model got wrong "
            f"(check: is the MODEL wrong, or the LABEL?):")
    for _, row in wrong.head(cfg.show_mistakes).iterrows():
        say(f"  said {row['predicted']!r:<14} label {row[cfg.label_column]!r:<14} "
            f"{short(row[col], 70)}")
    sections.append(Section("Mistakes on the test set").text(
        f"{len(wrong)} rows. Check each one: is the MODEL wrong, or the LABEL?").table(
        wrong[["predicted", cfg.label_column, col]].head(cfg.show_mistakes)))

    if best == "tfidf":
        heading("What the model learned:")
        learned = top_words(model)
        sections.append(Section("What the model learned").text(
            "The words that push hardest towards each label. Odd words here (names, "
            "places, formatting) mean the model learned a shortcut from your data.").table(
            [{"label": k, "words": ", ".join(v)} for k, v in learned.items()]))

    if cfg.fit_on_all_data:
        say("\nRetraining on ALL labelled rows for the saved model...")
        model = build(best, cfg)
        model.fit(features(best, df[col], cfg), df[cfg.label_column])

    out = output_path(cfg.output, cfg.output_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "method": best, "model": model, "labels": list(model.classes_), "target_label": target,
        "embedding_model": cfg.embedding_model if best == "embeddings" else None,
        "osintml_version": __version__, "format": BUNDLE_FORMAT,
    }
    joblib.dump(bundle, out)
    settings = {k: v for k, v in vars(cfg).items() if not k.startswith("_") and k != "input"}
    card = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "training_file": str(resolve_path(cfg.input).resolve()), "rows": len(df),
        "label_counts": counts.to_dict(), "method": best,
        "embedding_model": bundle["embedding_model"], "macro_f1": round(scores[best], 4),
        "evaluated_on": "extra test file" if extra is not None else "held-back test set",
        "osintml_version": __version__, "settings": settings,
    }
    card_path = out.with_suffix(".json")
    card_path.write_text(json.dumps(card, indent=2, default=str), encoding="utf-8")
    say(f"\nSaved model to {out.resolve()}")
    say(f"Saved model card to {card_path.resolve()}")
    say(f"Use it with:  osintml apply new_posts.csv --model {out}")
    used = [bundle["embedding_model"]] if bundle["embedding_model"] else []
    result_section.facts({"Model file": str(out), "Model card": str(card_path)})
    return Result(summary=sections, models_used=used, rows_in=len(df),
                  files=[Path(out), card_path])
