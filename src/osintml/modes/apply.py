"""apply - run a classifier made with `osintml train` on new posts.

Ported from level5_train_your_own/apply_classifier.py. Also loads models
saved by the lab's train_classifier.py (no osintml_version/format keys).
"""

from __future__ import annotations

import argparse

from ..console import die, heading, require, say, short, warn
from ..io import limit_rows, read_table, resolve_path
from ..models import embed_for, go_offline_if_ready
from ..options import add_device_option
from ..report import Section, posts_table
from . import Result

NAME = "apply"
HELP = "Run a classifier you trained (osintml train) on new posts"
DESCRIPTION = """\
Loads a model saved by `osintml train` (or the lab's train_classifier.py),
scores every post, and flags those likely to be the target label (the
rarest label in the training data, unless you choose another).

EXAMPLES
  osintml apply new_posts.csv
  osintml apply new_posts.csv --model results/scam_model.joblib --threshold 0.8
  osintml apply new_posts.csv --only-flagged --output flagged.xlsx

OUTPUT  your data plus prob_<label>, predicted_label, confidence and flagged,
        sorted with the most likely target first
"""
DATA = True
OUTPUTS = {"results": "output"}
MODELS = []          # the embedding model (if any) is named inside the saved model
KNOWN_FORMATS = (1,)
PROMPTS = [("model", "Model file made by train", "file"),
           ("threshold", "Probability needed to flag a post (0-1)", "float")]


def add_arguments(p):
    g = p.add_argument_group("apply")
    g.add_argument("--model", metavar="FILE", help="model saved by osintml train")
    g.add_argument("--target-label", help="label to flag and rank by ('' = the one saved)")
    g.add_argument("--threshold", type=float, help="probability needed to flag a row")
    g.add_argument("--only-flagged", action=argparse.BooleanOptionalAction,
                   help="save only the flagged rows")
    g.add_argument("--show-top", type=int, help="highest-scoring rows to print")
    add_device_option(g)
    g.add_argument("--cache", dest="embedding_cache", action=argparse.BooleanOptionalAction,
                   help="save embeddings so a re-run on the same posts is instant")
    g.add_argument("--cache-dir", metavar="FOLDER",
                   help="where to save them ('' = your user cache folder)")


def load_bundle(path):
    """Load and check a saved model. Returns the bundle dict."""
    require("joblib", "nlp")
    require("sklearn", "nlp")
    import joblib
    model_path = resolve_path(path)
    if not model_path.exists():
        die(f"Model file not found: {path}\n       Train one first with  osintml train")
    try:
        bundle = joblib.load(model_path)
    except Exception as e:  # noqa: BLE001
        die(f"Could not load {model_path.name}: {e}")
    if not isinstance(bundle, dict) or "model" not in bundle:
        die(f"{model_path.name} was not made by osintml train or train_classifier.py")
    fmt = bundle.get("format", 1)          # lab-tool models have no format key
    if fmt not in KNOWN_FORMATS:
        warn(f"{model_path.name} uses model format {fmt}, made by osintml "
             f"{bundle.get('osintml_version', '?')}. Upgrade osintml if this fails.")
    return bundle


def run(cfg) -> Result:
    bundle = load_bundle(cfg.model)
    model, labels = bundle["model"], [str(c) for c in bundle["model"].classes_]
    say(f"Loaded a {bundle['method']} model with labels {labels}")

    target = cfg.target_label or bundle.get("target_label", "")
    if target and target not in labels:
        die(f"--target-label '{target}' is not one of the model's labels: {labels}")

    df, col = read_table(cfg.input, cfg.text_column)
    df = limit_rows(df, cfg.max_posts, cfg.sample)
    used = []
    if bundle["method"] == "embeddings":
        go_offline_if_ready(cfg.offline, [bundle["embedding_model"]])
        features = embed_for(cfg, df[col], bundle["embedding_model"])
        used = [bundle["embedding_model"]]
    else:
        features = df[col].tolist()

    probabilities = model.predict_proba(features)
    for i, label in enumerate(labels):
        df[f"prob_{label}"] = probabilities[:, i].round(4)
    df["predicted_label"] = [labels[i] for i in probabilities.argmax(axis=1)]
    df["confidence"] = probabilities.max(axis=1).round(4)

    predicted_counts = df["predicted_label"].value_counts()
    overview = Section("Classifier").facts({
        "Model file": str(cfg.model), "Method": bundle["method"],
        "Labels": ", ".join(labels), "Target label": target or "(none)",
        "Threshold": cfg.threshold}).table(
        [{"predicted label": k, "posts": int(n), "share": f"{n / len(df):.0%}"}
         for k, n in predicted_counts.items()], "Predicted labels")
    sections = [overview]
    heading("Predicted labels:")
    for label, n in df["predicted_label"].value_counts().items():
        say(f"  {label:<25} {n:>6}  ({n / len(df):.0%})")

    if target:
        prob = f"prob_{target}"
        df["flagged"] = df[prob] >= cfg.threshold
        borderline = df[(df[prob] > 0.4) & (df[prob] < 0.6)]
        say(f"\n{df['flagged'].sum():,} rows flagged as '{target}' at threshold {cfg.threshold}")
        say(f"{len(borderline):,} rows are borderline (0.4 - 0.6) - worth a human look, "
            f"and good candidates to label for retraining.")
        heading(f"Top {cfg.show_top} most likely '{target}':")
        top = df.drop_duplicates(col).nlargest(cfg.show_top, prob)
        for _, row in top.iterrows():
            say(f"  {row[prob]:.2f}  {short(row[col])}")
        overview.facts({"Flagged": f"{int(df['flagged'].sum()):,} posts",
                        "Borderline (0.4 - 0.6)": f"{len(borderline):,} posts - worth a human "
                                                  f"look, and good to label for retraining"})
        sections.append(Section(f"Most likely '{target}'").table(
            posts_table(top, col, first=[prob])))
        df = df.sort_values(prob, ascending=False)
        if cfg.only_flagged:
            df = df[df["flagged"]]
    else:
        say("\nNo --target-label set: saving predictions for every label.")

    return Result(frames={"results": df}, summary=sections, models_used=used, rows_in=len(df))
