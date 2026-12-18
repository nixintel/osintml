# Plan: `osintml` — one take-away tool with many modes

## Context
The ML for OSINT labs ship nine standalone take-away scripts (~2,600 lines):
`train_classifier`, `apply_classifier`, `test_model`, `score_sentiment`,
`extract_entities`, `extract_selectors`, `zero_shot_classify`, `semantic_search`
and `cluster_posts` (in the `level*/` folders of the `mlclassifiers` repo). Each one copies the same ~100
lines of helpers, has its own SETTINGS block and its own argparse. Students
have to find the right file in the right folder, and fixes have to be made nine times.

**Goal:** a single pip-installable package, built in a **new repo**, that students
install once and run as `osintml <mode>`. It has a guided menu for beginners, a
TOML config in place of SETTINGS blocks, offline and air-gap support, and four new
capabilities: `models`, `doctor`, `triage` and HTML reports. The lab scripts stay as they are;
the course docs later point at `osintml` instead of the loose tools (that part is out of scope here).

"osintml" is a working name; rename freely.

## Status (2026-12-18)
- **Built:** every build step below is done. The package lives at the root of this repo and is
  pushed to `github.com/nixintel/osintml` (MIT licence). **v0.1.0** is tagged.
- **On `main` but not released:** about 20 commits after v0.1.0 (listed under "Since v0.1.0").
  `pyproject.toml` still says `0.1.0` and the wheel in `dist/` is stale. **Next release: 0.1.1.**
- **Working on another machine:** clone the repo, make a venv, install PyTorch first
  (`pip install torch --index-url https://download.pytorch.org/whl/cpu` for CPU only, as in the
  README), then `pip install -e ".[all]"` from the repo root for an editable install.
  Run `osintml doctor` to check, and `osintml models download --all` to fetch the models.
  `data/` (the fictional lab datasets) is in git. `tests/`, `results/` and `dist/` are **not**
  (see `.gitignore`): the tests and `tests/MANUAL_TESTS.md` stay on the original machine, and CI
  only smoke-tests the built wheel. Copy `tests/` across by hand if you need them.

## Decisions (already made)
- **Packaging:** a pip package with a `pyproject.toml` console script `osintml`. Install with
  `pip install git+https://github.com/<you>/osintml` (or a wheel for air-gapped boxes).
- **Settings:** `osintml init` writes a commented `osintml.toml`. Command-line options override the file for one run.
- **Interactive:** running `osintml` with no arguments opens a guided menu, and the menu then prints the equivalent command.
- **Extras:** `models`, `doctor`, `triage`, and `--report report.html` on every analysis mode.
- **Repo:** built at the root of this `text_analysis` repo; source to port is `github.com/nixintel/mlclassifiers`.
- **Clustering:** split into `osintml campaigns` and `osintml topics` (no single `cluster` command).
- **Test data:** fictional data from `tests/make_dataset.py` (`osint_posts_20k.csv`), plus `osint_posts.csv` / `labelled_scam.csv`.
- **Review checkpoint:** stop after build steps 1–2 for review before porting the ML modes.
- **Every setting is a command-line option** (a test enforces it). Things only editable in code
  before (selector patterns, NER types) are settings now: `--pattern NAME=REGEX`, `--ner-types`.
- **GPU:** torch stays out of the dependencies, so users install the CPU or CUDA build of PyTorch
  themselves. A `device` setting (`auto`/`cpu`/`cuda[:N]`/`mps`, default `auto`) replaces the
  hard-coded `device=-1` / `"cpu"`. `doctor` reports which build is installed instead of warning
  about CUDA wheels.
- **Columns:** text, account and time columns are named in settings (`text`/`account`/`timestamp`);
  when missing, they are guessed from common names (Telegram `from`/`date`, `author`, `created_at`...),
  then text by content (longest strings). Every guess is printed; `""` switches account/time off.

## Command surface
| Mode | Replaces | Notes |
|---|---|---|
| `osintml classify` | zero_shot_classify.py | `--labels`, `--hypothesis`, `--multi-label`, `--threshold` |
| `osintml train` | train_classifier.py | tfidf / embeddings / both; writes `.joblib` + `.json` model card |
| `osintml apply` | apply_classifier.py | `--model x.joblib --threshold --only-flagged` |
| `osintml test-model` | test_model.py | local labelled file or HF dataset; `--label-map` |
| `osintml sentiment` | score_sentiment.py | `--group-by`, `--filter TERM...`, `--timeline hourly\|daily\|weekly\|monthly`; default model `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| `osintml entities` | extract_entities.py | spaCy NER; `--search`, `--types` |
| `osintml selectors` | extract_selectors.py | regex + refang + watchlist; shared-selector pivot |
| `osintml search` | semantic_search.py | `--query` (repeatable) / `--query-file` |
| `osintml campaigns` | cluster_posts.py (campaigns) | near-identical posts from many accounts in a burst |
| `osintml topics` | cluster_posts.py (topics) | map what a large dataset is about |
| `osintml triage` | **new** | runs selectors → entities → classify → campaigns (each optional) → one `.xlsx` with a sheet per step + an HTML report |
| `osintml models` | **new** | `--list`, `download [--all\|--mode X\|name]`, `export <dir/zip>`, `import <dir/zip>` |
| `osintml doctor` | **new** | Python version, packages, torch CPU build, cached models, free RAM/disk, write permissions; each problem printed with its fix |
| `osintml init` | **new** | writes `osintml.toml` (all modes, commented, same defaults and comments as today's SETTINGS blocks) |
| `osintml` (no args) | **new** | guided menu |

Common options on every data mode: `input` (positional), `--text-column`, `--account-column`,
`--time-column`, `--max-posts`, `--sample/--no-sample`, `--output`, `--report`, `--config`, `--offline`.

## Repo layout
```
osintml/
  pyproject.toml            # deps, extras, console script osintml = osintml.cli:main
  README.md                 # install, quick examples table (port from TOOLS.md), privacy, non-English
  src/osintml/
    __init__.py  __main__.py   # python -m osintml works too
    cli.py                  # argparse root + subparsers; loads config; dispatches
    config.py               # TOML load (tomllib / tomli on 3.10), merge: defaults < file < CLI
    defaults.toml           # the canonical defaults + comments; `init` copies this
    menu.py                 # guided menu (rich prompts), prints the equivalent command
    io.py                   # read_table / write_table / flatten_text / resolve_path / column guessing
    models.py               # model_is_downloaded, offline_if_downloaded, load_embedder, embed_texts (cache), HF cache paths, MODEL REGISTRY
    report.py               # HTML report builder (one template, sections appended by modes)
    console.py              # die(), short(), rich output, threshold tables, progress
    modes/
      classify.py train.py apply.py test_model.py sentiment.py
      entities.py selectors.py search.py campaigns.py topics.py _cluster.py
      triage.py models_cmd.py doctor.py init.py
  tests/
    data/                   # tiny fixtures: posts.csv, labelled.csv, telegram_result.json, posts.xlsx
    test_io.py test_config.py test_selectors.py test_cli_smoke.py ...
  .github/workflows/ci.yml  # lint + fast tests on Linux and Windows
```

**Mode contract** (every file in `modes/` exposes the same three things so cli, menu and triage share them):
```python
NAME = "classify"; HELP = "Sort posts into your own categories, no training"
def add_arguments(parser): ...          # mode-specific options
def run(cfg) -> Result: ...             # cfg = merged settings namespace; returns Result
# Result = dataclass(frames: dict[str, DataFrame], summary: list[report sections], models_used: list[str])
```
`cli.py` handles writing `frames` to `--output` and the `--report` sections. Modes only compute and print.
Added while building: `OUTPUTS = {frame: setting}` (which setting names each frame's file),
`MODELS = [(setting, kind)]` (the registry is built from these, so it follows the user's config),
`DATA` (gets the common input/output options), and `Result.files` for files a mode writes itself (`train`).
This is what makes `triage` possible: it calls the other modes' `run()` and merges their Results.

## Port the existing code (reuse; do not rewrite)
Copy the logic from the current tools; only the plumbing changes.
- **Shared helpers → `io.py` / `models.py` / `console.py`**: `read_table`, `write_table`, `flatten_text`,
  `resolve_path`, `TEXT_COLUMN_GUESSES`, `model_is_downloaded`, `offline_if_downloaded`,
  `load_embedder`, `embed_texts`, `short`, `die`. One identical copy currently lives in every tool,
  e.g. `level3_customise/zero_shot_classify.py:67-169` and `level5_train_your_own/train_classifier.py:152-190`.
  `test_model.py` also has `hf_home()` / `dataset_is_downloaded()`; move them into `models.py`.
- **Mode logic → `modes/*.py`**: the `main()` body of each tool minus parsing/IO. Keep the domain
  functions as they are: `refang`, `load_watchlist`, `PATTERNS` (selectors); `find_campaigns`, `find_topics`
  (cluster); `search` (search); `make_classifier`, `build`, `features`, `evaluate`, `top_words` (train);
  `load_data` (test_model).
- **Defaults and help text → `defaults.toml`**: move each tool's SETTINGS block across with its comments
  (the model alternatives, multilingual options, and the "lower this if you run out of memory" notes).
- **Model bundle format stays compatible**: `train` writes the same joblib dict
  (`method`, `model`, `labels`, `target_label`, `embedding_model`) and `.json` card, so models trained in class
  with `train_classifier.py` load in `osintml apply`. Add `"osintml_version"` and `"format": 1` keys,
  and make `apply` tolerate their absence.
- **Embedding cache**: keep the md5(model + texts) `.npy` scheme. Move the default location from
  `results/.embedding_cache` to a per-user cache dir (`platformdirs`). Add `--cache-dir` and `--no-cache`.

## Config (`osintml.toml`)
```toml
[common]
text_column = "text"          # tried first; message/content/body/... guessed if missing
account_column = "account"
time_column = "timestamp"
output_dir = "results"
offline = "auto"              # auto = offline when every needed model is cached

[classify]
labels = ["a cryptocurrency or investment scam", "..."]
threshold = 0.5
model = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
#   faster: "MoritzLaurer/xtremedistil-l6-h256-zeroshot-v1.1-all-33"
#   many languages: "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
...
[triage]
steps = ["selectors", "entities", "classify", "campaigns"]
```
Lookup order: `--config PATH` → `./osintml.toml` → user config dir → built-in defaults.
Precedence: built-in < file `[common]` < file `[mode]` < CLI. Record the effective config in the HTML report
and next to the outputs (`run_config.json`), so a result can be reproduced and explained later.

## Guided menu (`menu.py`)
1. Pick a job from a numbered list built from each mode's `NAME`/`HELP`.
2. Pick the input file (lists data files in the current folder, or type a path). Show the detected columns and guessed text column.
3. Ask only that mode's key questions (declare them per mode as `PROMPTS = [("threshold", "Score needed to flag", float), ...]`), with config defaults and Enter to accept.
4. Run, then print **"Next time you can run: `osintml classify posts.csv --threshold 0.7 ...`"**.
Use `rich` (already in the course requirements) for prompts, tables and the green summary box, matching the look of the labs.

## `models` and offline use
- `models.py` holds a **registry**: mode → default model(s) + kind (hf / sentence-transformers / spacy / hf-dataset).
- `osintml models download --all` fetches everything; `--mode classify` fetches just that mode's models; a name fetches one model.
- `osintml models --list` shows each model, its size, whether it's cached, and which modes use it.
- `export` / `import` zip the HF cache entries and the spaCy packages needed (spaCy models are pip packages,
  so export their wheels using `pip download`, or copy them from site-packages).
- `--offline` (or `offline = "auto"`) sets `HF_HUB_OFFLINE=1` before transformers is imported (keep today's
  `offline_if_downloaded` ordering). Heavy imports (torch, transformers, spacy) stay **inside** the mode
  functions so `osintml --help`, `doctor` and `selectors` start quickly.

## `doctor`
Checks, each printing ✔ / ✖ and an exact fix:
Python ≥3.10; packages importable with versions; torch is the CPU build (warn if a CUDA wheel was pulled
on a no-GPU box); each registry model cached; RAM ≥4 GB; disk free in the HF cache; output dir writable;
openpyxl present for Excel. Exit code 0 if all pass, so it's scriptable.

## `triage`
Input once → run the configured steps in sequence, sharing one loaded DataFrame (and one embedding pass
for campaigns). Output: `triage.xlsx` with sheets `posts` (original + all added columns: selectors, entities,
best_label/flagged_labels, campaign_id), `shared_selectors`, `entity_counts`, `campaigns`, and `triage.html`.
Steps that need a missing model are skipped with a warning, not a crash.

## HTML report (`report.py`)
- One self-contained file: inline CSS, no JS, no external assets, so it works offline and can be emailed.
- Sections: run metadata (date, input file + row count + SHA-256, models + versions, effective config),
  per-mode summaries (threshold tables, top hits, shared selectors, campaign groups), and a fixed
  **"ML output is a lead, not evidence"** caveat.
- Escape all post text (`html.escape`); posts are untrusted input. Truncate long posts.

## Dependencies (`pyproject.toml`)
- Core: `pandas`, `rich`, `platformdirs`, `openpyxl`, `tomli; python_version<"3.11"`.
- Extras so a selectors-only user doesn't need torch:
  `[nlp]` = transformers, sentence-transformers, scikit-learn, joblib, datasets;
  `[ner]` = spacy; `[all]` = both.
  Modes that lack an extra exit with `pip install "osintml[nlp]"`.
- torch: document the CPU-only install line (as in TOOLS.md). Don't pin torch in deps.
- Keep the course pins' upper bounds (`transformers<5`, `spacy<4`) until tested.

## Build order (all done; v0.1.0 tagged after step 8)
1. Skeleton: pyproject, `cli.py` with subparsers, `config.py` + `defaults.toml`, `io.py`, `console.py`; `init` mode.
2. Port `selectors` (no ML: proves the mode contract, IO and config end to end).
3. Port `classify`, `sentiment`, `entities`, `test-model`.
4. `models.py` (registry, cache, embeddings) → port `search`, `cluster`, `train`, `apply`.
5. `report.py` + `--report` on all modes.
6. `triage`, `models`, `doctor`.
7. `menu.py`.
8. README (port the TOOLS.md content: examples, Telegram exports, privacy, non-English table, good practice), CI, tag v0.1.0, build the wheel.

## Since v0.1.0 (on `main`, not yet released)
- **Input:** stop on a misspelt column name and on a bad output file name before the run; refuse
  0-1 settings outside 0-1; read UTF-8 files that start with a BOM; explain files not saved as UTF-8.
- **selectors:** `--list` shows the types; `--ner-types` turns on `--ner`; `#` comment lines skipped
  in `--query-file`; t.me links kept out of DOMAIN.
- **classify:** picks its model by hardware. **train:** checks `--extra-test` labels against the
  training labels. **campaigns:** lists the accounts in flagged groups. **models:** listing is
  `osintml models --list`. **Reports:** link the output files.
- **sentiment:**
  - `--filter TERM [TERM ...]` scores only posts that mention any term (whole words, any case,
    `*` for word starts, quoted phrases) and adds `filter_match`.
  - `--timeline hourly|daily|weekly|monthly` averages sentiment and counts labels per period (empty
    periods kept), on screen, in the report and in `sentiment_timeline.csv` (`timeline_output`).
    The time column is found by name, then by content (`io.guess_time_column_by_content`), and
    checked before the model loads: no column, unreadable times, ids mistaken for times
    (`io.parse_times` reads only plausible Unix times) or a span too long for the period each stop
    with an error naming the columns and `--time-column`. Without `--timeline` no time column is needed.
  - Default model is now `cardiffnlp/twitter-roberta-base-sentiment-latest` (tweets, has neutral).
    `test-model` still defaults to DistilBERT SST-2, because its `--label-map` examples use its labels.
- **Install:** the README steers CPU-only installs away from the GPU build of PyTorch.

## Next steps
1. Release 0.1.1: bump `version` in `pyproject.toml`, tag `v0.1.1`, rebuild the wheel in `dist/`.
2. Check CI on GitHub for the sentiment commits (`gh auth login` was not set up when they were pushed).
3. Optional: `--filter` on other modes (classify, entities); a chart in the timeline section of the
   report (reports are tables only so far: no JavaScript); ask about the time column in the menu
   when a timeline is chosen.

## Verification
- **Unit tests** (no models, fast, in CI): `io` round-trips CSV/TSV/XLSX/JSON/JSONL/TXT and the Telegram
  `messages` + list-of-pieces text; column guessing; config precedence; selectors regexes + refang + watchlist +
  shared-selector pivot; model-bundle load of an old `train_classifier.py` joblib.
- **Smoke tests** (marked `slow`, run locally / nightly): each mode on `tests/data/posts.csv`, using the course
  datasets (`data/osint_posts.csv`, `data/labelled_scam.csv` from the lab repo). The output should match the
  current tools' results (same columns, same top hits for the same settings).
- **Offline test:** `osintml models download --all`, then disconnect the network (or set `HF_HUB_OFFLINE=1`
  and block DNS) and run every mode.
- **Platforms:** Linux 4 GB VM without a GPU (the course VM) and Windows 11, Python 3.10–3.12.
- **Student check:** install in a fresh venv from the git URL, then `osintml doctor`, `osintml` (menu) → classify a
  Telegram `result.json`, and confirm the printed command reproduces the result.

## Out of scope (follow-ups)
- Updating the lab GUIDEs and TOOLS.md to use `osintml` (do it once v0.1 is stable, per lab).
- Removing the loose tool scripts from the lab repo.
- GPU support, PyPI publishing, and a single-file `.pyz` build.
