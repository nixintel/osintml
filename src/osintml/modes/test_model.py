"""test-model - measure how well a ready-made model does on labelled data.

Ported from level2_pretrained/test_model.py.
"""

from __future__ import annotations

from pathlib import Path

from ..console import die, heading, require, say, short
from ..io import limit_rows, read_table
from ..models import go_offline_if_ready, load_pipeline
from ..options import add_batch_size_option, add_device_option
from ..report import Section, report_table
from . import Result

NAME = "test-model"
HELP = "Measure how accurate a ready-made model is on labelled data"
DESCRIPTION = """\
Runs a text-classification model over data where you already know the answer,
then prints accuracy, precision/recall per label, a confusion matrix and some
of the mistakes. Use your own labelled file, or a Hugging Face dataset.

The model's labels (e.g. POSITIVE) and your data's labels (e.g. positive, or 1)
are matched with --label-map DATA=MODEL pairs, or by name with --no-label-map.

EXAMPLES
  osintml test-model my_labelled.csv
  osintml test-model my_labelled.csv --label-column label --label-map neg=NEGATIVE pos=POSITIVE
  osintml test-model --dataset imdb --label-map neg=NEGATIVE pos=POSITIVE

OUTPUT  one row per example: text, truth, expected, predicted, confidence, correct
"""
DATA = True
OUTPUTS = {"results": "output"}
MODELS = [("model", "hf"), ("dataset", "hf-dataset")]
PROMPTS = [("label_column", "Which column holds the right answers", "column"),
           ("model", "Hugging Face model to test", "str"),
           ("label_map", "Translate your labels to the model's (data=MODEL; none = by name)",
            "list")]


def add_arguments(p):
    g = p.add_argument_group("test-model")
    g.add_argument("--dataset", help="a Hugging Face dataset to test on instead of a file")
    g.add_argument("--dataset-config", help="the dataset's sub-set ('' if it has none)")
    g.add_argument("--dataset-split", help="which split to test on")
    g.add_argument("--label-column", help="column holding the right answer")
    g.add_argument("--model", help="Hugging Face text-classification model")
    g.add_argument("--label-map", nargs="*", metavar="DATA=MODEL",
                   help="translate data labels to model labels (none = match by name)")
    g.add_argument("--no-label-map", dest="label_map", action="store_const", const={},
                   help="compare labels directly (ignoring upper/lower case)")
    add_batch_size_option(g)
    add_device_option(g)
    g.add_argument("--show-mistakes", type=int, help="mistakes to print")
    g.add_argument("--hide-words", nargs="*", metavar="WORD",
                   help="don't PRINT examples containing these (they are still tested)")


def parse_label_map(value) -> dict:
    """The label map from the config (a table) or the command line (DATA=MODEL pairs)."""
    if isinstance(value, dict):
        return {str(k): str(v) for k, v in value.items()}
    mapping = {}
    for pair in value or []:
        if "=" not in pair:
            die(f"--label-map entries must look like data=model, got '{pair}'")
        k, v = pair.split("=", 1)
        mapping[k.strip()] = v.strip()
    return mapping


def load_data(cfg):
    """Return (DataFrame with 'text' and 'truth' columns, description)."""
    import pandas as pd
    if cfg.input:
        df, col = read_table(cfg.input, cfg.text_column)
        if cfg.label_column not in df.columns:
            die(f"No label column '{cfg.label_column}'. Columns are: {list(df.columns)}\n"
                f"       Use --label-column to pick the one holding the right answers.")
        return pd.DataFrame({"text": df[col], "truth": df[cfg.label_column].astype(str)}), \
            Path(cfg.input).name
    require("datasets", "nlp")
    from datasets import load_dataset
    try:
        ds = load_dataset(cfg.dataset, cfg.dataset_config or None, split=cfg.dataset_split)
    except Exception as e:  # noqa: BLE001
        die(f"Could not load dataset '{cfg.dataset}'. The first run needs internet.\n"
            f"       Details: {e}")
    for column in (cfg.text_column, cfg.label_column):
        if column not in ds.column_names:
            die(f"The dataset has no '{column}' column. Columns are: {ds.column_names}")
    labels = ds[cfg.label_column]
    feature = ds.features.get(cfg.label_column)
    if hasattr(feature, "names"):                     # numbers -> names, e.g. 0 -> negative
        labels = [feature.names[i] for i in labels]
    return pd.DataFrame({"text": ds[cfg.text_column], "truth": [str(x) for x in labels]}), \
        f"{cfg.dataset} ({cfg.dataset_config}, {cfg.dataset_split})"


def run(cfg) -> Result:
    if not cfg.input and not cfg.dataset:
        die("Give a labelled file to test on, e.g.  osintml test-model my_labelled.csv\n"
            "       (or a Hugging Face dataset with --dataset NAME).")
    if cfg.input and cfg.dataset:
        die("Give a labelled file or --dataset, not both.")
    require("transformers", "nlp")
    require("sklearn", "nlp")
    import pandas as pd
    from sklearn.metrics import classification_report

    # Work offline if everything needed is already downloaded. This must happen
    # before `datasets` is imported, but a local file is checked first.
    if not cfg.input:
        go_offline_if_ready(cfg.offline, [cfg.model], [cfg.dataset])
    data, source = load_data(cfg)
    if cfg.input:
        go_offline_if_ready(cfg.offline, [cfg.model])
    say(f"Testing on {source}: {len(data):,} labelled rows")
    say("Labels in the data: " + ", ".join(f"{k} ({v})" for k, v in
                                           data["truth"].value_counts().items()))

    mapping = parse_label_map(cfg.label_map)
    if not mapping:
        data["expected"] = data["truth"].str.lower()
    else:
        skipped = (~data["truth"].isin(mapping)).sum()
        if skipped:
            say(f"Skipping {skipped:,} rows whose label is not in the label map "
                f"({sorted(set(data['truth']) - set(mapping))})")
        data = data[data["truth"].isin(mapping)].copy()
        data["expected"] = data["truth"].map(mapping).str.lower()
    if data.empty:
        die("No rows left to test. Check --label-map against the labels listed above.")
    data = limit_rows(data, cfg.max_posts, cfg.sample)

    model = load_pipeline("text-classification", cfg.model, cfg.device)
    say(f"Model labels: {list(model.model.config.id2label.values())}")

    import time
    start = time.time()
    preds = model(data["text"].tolist(), batch_size=cfg.batch_size, truncation=True)
    say(f"Classified {len(data):,} rows in {time.time() - start:.1f} seconds")
    data["predicted"] = [p["label"].lower() for p in preds]
    data["confidence"] = [round(p["score"], 4) for p in preds]
    data["correct"] = data["predicted"] == data["expected"]

    say(f"\nACCURACY: {data['correct'].mean():.1%}  ({data['correct'].sum()} of {len(data)})\n")
    say(classification_report(data["expected"], data["predicted"], digits=3, zero_division=0))
    say("Confusion matrix (rows = the real answer, columns = what the model said):")
    say(pd.crosstab(data["expected"].rename("actual"), data["predicted"]).to_string())

    overview = Section("Model test").facts({
        "Tested on": source, "Rows": f"{len(data):,}",
        "Accuracy": f"{data['correct'].mean():.1%} ({data['correct'].sum()} of {len(data)})"})
    overview.table(report_table(classification_report(
        data["expected"], data["predicted"], zero_division=0, output_dict=True)),
        "Per label")
    overview.table(pd.crosstab(data["expected"].rename("actual"), data["predicted"])
                   .reset_index(), "Confusion matrix (rows = the real answer)")
    hide = [w.lower() for w in (cfg.hide_words or [])]
    wrong = data[~data["correct"]]
    hidden = wrong["text"].str.lower().map(lambda t: any(w in t for w in hide)).astype(bool)
    wrong = wrong[~hidden]
    heading(f"Some mistakes (of {(~data['correct']).sum()}):")
    for _, row in wrong.head(cfg.show_mistakes).iterrows():
        say(f"  said {row['predicted']:<10} truth {row['expected']:<10} {short(row['text'], 70)}")

    mistakes = Section("Some mistakes").text(
        f"{(~data['correct']).sum()} mistakes in total. Examples containing hide_words are "
        f"left out here (they are still in the output file).").table(
        wrong[["predicted", "expected", "text"]].head(cfg.show_mistakes))
    return Result(frames={"results": data}, summary=[overview, mistakes],
                  models_used=[cfg.model], rows_in=len(data))
