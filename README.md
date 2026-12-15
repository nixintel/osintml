# osintml

Machine learning for OSINT, as one command: classify posts into your own categories, pull out
selectors and entities, search by meaning, find coordinated campaigns, and train your own
classifier. Everything runs **on your own computer**, works **offline** once the models are
downloaded, and every analysis can produce a self-contained **HTML report**.

```bash
osintml                    # guided menu: pick a job, a file, answer a few questions
osintml doctor             # is this computer ready? prints a fix for each problem
osintml triage posts.csv   # selectors + entities + classify + campaigns -> one workbook
```

- [Install](#install)
- [The modes](#the-modes)
- [Quick examples](#quick-examples)
- [Settings](#settings)
- [Your own data](#your-own-data)
- [Reports and reproducibility](#reports-and-reproducibility)
- [Offline and air-gapped use](#offline-and-air-gapped-use)
- [Choosing other models](#choosing-other-models)
- [Good practice](#good-practice)
- [Coming from the lab scripts](#coming-from-the-lab-scripts)

## Install

Python 3.10 or newer. Use a **new** virtual environment, so osintml's packages stay separate and
you get the right build of PyTorch:

```bash
python3 -m venv ~/osintml-env
source ~/osintml-env/bin/activate          # Windows: ~\osintml-env\Scripts\activate
```

**1. PyTorch, CPU-only build.** It is much smaller than the default GPU build, and is all a
laptop or VM needs:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Don't skip this step: on Linux, step 2 would then download the GPU build, which adds several GB
that a computer without an NVIDIA GPU cannot use. In an environment that **already has PyTorch**,
this command changes nothing, even if what you have is the GPU build. `osintml doctor` (step 3)
tells you if so, and prints the commands to switch.

**2. osintml** with everything:

```bash
pip install "osintml[all] @ git+https://github.com/nixintel/osintml"
```

Smaller installs work too. `selectors` needs no ML packages at all
(`pip install git+https://github.com/nixintel/osintml`), `[nlp]` adds the Hugging Face and
scikit-learn modes (do step 1 first), and `[ner]` adds spaCy for `entities`. If a mode's packages are missing, it
tells you what to run to fix it.

**3. Check, and download the models** (about 600 MB once, or 810 MB on a computer with a GPU):

```bash
osintml doctor
osintml models download --all
```

**No internet on the target machine?** Install from a wheel and import the models from a zip.
See [Offline and air-gapped use](#offline-and-air-gapped-use).

**NVIDIA GPU?** Install the CUDA build of PyTorch instead of the CPU one (pick the line for your
driver at <https://pytorch.org/get-started/locally/>). osintml uses the GPU automatically
(`device = "auto"`), and `--device cpu` forces the CPU. `osintml doctor` shows which build you have.
With a GPU, `classify` also switches to a larger, more accurate model (`model = "auto"`): on a CPU
it uses a smaller one that is about twice as fast. `osintml models download --all` fetches whichever
one the computer will use.

## The modes

| Mode | What it does |
| --- | --- |
| `classify` | Sort posts into **your own** categories, written in plain English, with no training (zero-shot) |
| `sentiment` | Score how positive or negative posts are; average it by account or any column |
| `entities` | Pull out people, organisations, places and dates (named-entity recognition) |
| `selectors` | Find wallets, emails, IPs, phone numbers, handles, URLs, domains and watchlist terms, and report selectors **shared between accounts** |
| `search` | Search by **meaning**, not keywords |
| `campaigns` | Find **coordinated campaigns**: near-identical posts from many accounts in a burst |
| `topics` | Map what a large dataset is about |
| `train` | Train your own classifier from a labelled file, evaluate it honestly, save it |
| `apply` | Use a trained classifier on new posts and flag those above a threshold |
| `test-model` | Check how accurate a ready-made model is on your labelled data, before you trust it |
| `triage` | Run selectors, entities, classify and campaigns on one file; one workbook + report |
| `models` | List, download, export and import models |
| `doctor` | Check Python, packages, models, memory, disk and folders |
| `init` | Write `osintml.toml`, to change the defaults |

`osintml MODE --help` lists every option of a mode with its current default, plus examples.

## Quick examples

| I want to… | Command |
| --- | --- |
| Be guided through it | `osintml` |
| Sort posts into my own categories | `osintml classify posts.csv --labels "recruitment" "fundraising" "travel plans" "other"` |
| Find wallets and handles shared between accounts | `osintml selectors posts.csv` |
| Search a Telegram export by meaning | `osintml search result.json --query "selling fake passports"` |
| Spot copy-paste campaigns | `osintml campaigns posts.csv` |
| Get a first overview of a new dataset | `osintml triage posts.csv` |
| Train my own classifier | `osintml train my_labels.csv --label-column label` |
| Use it on new data | `osintml apply new_posts.csv --threshold 0.7 --output flagged.xlsx` |
| Check a model before trusting it | `osintml test-model my_labelled.csv --label-map neg=NEGATIVE pos=POSITIVE` |
| Get a report I can send | add `--report` to any of the above |

The guided menu prints the command for whatever you did, so next time you can type it directly.

## Settings

Every setting has a default. You can change any setting for **one run** with a command-line
option (`--threshold 0.8`), or **from now on** in a settings file:

```bash
osintml init            # writes osintml.toml here: every setting, its default and a comment
osintml init --user     # or in your user config folder, used from any folder
```

```toml
[common]
text_column = "message"

[classify]
labels = ["recruitment", "fundraising", "travel plans", "other"]
threshold = 0.7
```

osintml uses the first settings file it finds: `--config FILE`, then `./osintml.toml`, then your
user config folder. When a setting is given in several places, the later one wins: built-in
defaults, then `[common]`, then the mode's own section, then the command line. A misspelt
setting is reported, not silently ignored. Option names match the settings: `threshold` is
`--threshold`, and `text_column` is `--text-column`.

## Your own data

- **Formats:** CSV, TSV, Excel, JSON and JSONL, including **Telegram Desktop exports** (point it
  at `result.json`), and `.txt` with one post per line.
- **Columns are found for you.** The text column is `text` by default. If your file has none,
  osintml tries common names (`message`, `content`, `body`...) and then the column with the
  longest text. The account column (`account`, then `from`, `author`, `user`...) and the time
  column (`timestamp`, then `date`, `created_at`...) are found the same way. Each guess is
  printed. To choose them yourself, use `--text-column`, `--account-column` and `--time-column`
  (`--account-column ''` for none). A column you name must exist: a typo stops with the
  list of columns instead of guessing.
- **Only the text is required.** Accounts and times add features: shared selectors need
  accounts, and campaign burst detection needs both.
- **Big files:** `--max-posts 500` analyses a random sample of 500 (`--no-sample` takes the
  first 500 instead).
- **Results** go to a `results/` folder in the folder you run osintml from (`--output-dir`
  changes it). The file name chooses the format: `--output flagged.xlsx`, `.csv`, `.tsv`,
  `.json` or `.jsonl`.

## Reports and reproducibility

- `--report` writes `results/MODE_report.html` (or `--report case42.html`). It is one file with
  no scripts and nothing loaded from the internet, so it opens offline and can be emailed. It
  links to the CSV and other output files from the run: to share those too, send them in the same
  folder as the report. It records the date,
  the exact command, the input file's SHA-256, the exact version of each model, the findings,
  and every setting used. It also carries the caveat that ML output is a lead, not evidence. Post
  text in the report is escaped and shortened.
- Every run also saves `results/OUTPUT_run_config.json` with the command, settings, model names,
  input hash and output files, so you can explain and repeat a result later.
- `train` saves a `.json` **model card** next to each `.joblib` model. Keep them together.

## Offline and air-gapped use

**Your data stays local.** Nothing you analyse is sent anywhere. All processing happens on your
computer; Hugging Face is only where model files are downloaded from. A download reveals your IP
address and the model's name, never your data, so download models during routine setup rather
than mid-investigation. To check, disconnect from the network and run a mode. (Hugging Face's
online demos and Inference API are different: they *do* process text on their servers. osintml
never uses them.)

Once a model is downloaded, osintml works offline automatically (`offline = "auto"`).
`--offline` refuses to go online at all, and stops with a clear message if a model is missing.

**Moving models to a computer without internet:**

```bash
# on a connected computer
osintml models download --all
osintml models export osintml-models.zip

# on the offline computer
osintml models import osintml-models.zip
osintml doctor
```

The zip holds the Hugging Face models and the spaCy packages, copied from the installed ones so
nothing needs downloading. Only import model zips you made or trust: spaCy packages contain
Python code.

**Installing osintml itself offline:** on the connected computer, collect the wheels:

```bash
pip download torch --index-url https://download.pytorch.org/whl/cpu -d wheels
pip download "osintml[all] @ git+https://github.com/nixintel/osintml" -d wheels
```

Use the same operating system and Python version as the offline computer. Copy the `wheels`
folder across, then:

```bash
pip install --no-index --find-links wheels torch "osintml[all]"
```

## Choosing other models

`osintml models --list` shows the models your settings use. The comments in `osintml.toml` list
alternatives for each model setting (faster ones, multilingual ones), and any compatible model
from [huggingface.co/models](https://huggingface.co/models) works. Before you trust a new model,
**read its model card** and **test it on your own labelled sample** with `osintml test-model`.

### Working with non-English text

Most default models learned from **English only**. On other languages they still give answers,
but those answers are close to guesses. Switch to a multilingual model instead:

| Modes | Option | Multilingual model |
| --- | --- | --- |
| `train` | `--embedding-model` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| `search`, `campaigns`, `topics` | `--model` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| `classify` | `--model` | `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` |
| `entities`, `selectors --ner` | `--spacy-model` | a spaCy model for your language, e.g. `de_core_news_sm` (`osintml models download de_core_news_sm`) |

Multilingual embedding models let you **train on labels in one language and classify posts in
another**. They are weaker on rare languages, dialects, slang and transliterated text, so test
on a labelled sample in your language before relying on them.

## Good practice

- ML output is a **lead**, never evidence on its own. Verify before you report.
- **Thresholds are choices.** Decide which is worse for your task: missing something, or
  wasting time on false alarms. `classify` prints how many posts each threshold would flag.
- **Test on data from a different source** than you trained on (`osintml train --extra-test`).
  Scores on held-back rows from the same file are optimistic.
- `.joblib` model files can contain code, so **only load models you made or trust**.
- Follow your organisation's rules on data protection and the lawful basis for collection.

## Coming from the lab scripts

Each take-away script from the course labs is now a mode, and the SETTINGS block at the top of
each script is now a section of `osintml.toml`:

| Lab script | osintml |
| --- | --- |
| `zero_shot_classify.py` | `osintml classify` |
| `score_sentiment.py` | `osintml sentiment` |
| `extract_entities.py` | `osintml entities` |
| `extract_selectors.py` | `osintml selectors` (add your own patterns under `[selectors.patterns]`, or with `--pattern NAME=REGEX`) |
| `semantic_search.py` | `osintml search` |
| `cluster_posts.py` | `osintml campaigns` and `osintml topics` |
| `train_classifier.py` | `osintml train` |
| `apply_classifier.py` | `osintml apply` |
| `test_model.py` | `osintml test-model` |

With the same settings, results match the scripts. Models trained with `train_classifier.py`
load in `osintml apply`, and the other way round.

## Licence

osintml is released under the [MIT licence](LICENSE). The models it downloads are not part of
osintml: each comes with its own licence, shown on its Hugging Face or spaCy page.
