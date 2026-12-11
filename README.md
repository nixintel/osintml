# osintml

Machine learning tools for OSINT, as one command with many modes.

> Work in progress (v0.1 development). Full documentation will come with v0.1.0.

## Install

```bash
# PyTorch first, CPU-only build (much smaller than the default GPU build):
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "osintml[all] @ git+https://github.com/<you>/osintml"
```

**NVIDIA GPU?** Install the CUDA build of PyTorch instead (pick the line for your driver at
<https://pytorch.org/get-started/locally/>). osintml uses the GPU automatically
(`device = "auto"`); `--device cpu` forces the CPU.

`selectors` needs no ML packages: `pip install git+https://github.com/<you>/osintml` is enough.

## Use

New to it? Run `osintml` on its own: a guided menu asks which job, which file and a few
questions, runs it, and prints the command so you can type it directly next time.

```bash
osintml                             # guided menu
osintml --help                      # list the modes
osintml classify posts.csv          # sort posts into your own categories (zero-shot)
osintml sentiment posts.csv         # positive / negative
osintml entities posts.csv          # people, organisations, places
osintml selectors posts.csv         # wallets, emails, IPs, handles... and who shares them
osintml search posts.csv --query "selling stolen passwords"   # search by meaning
osintml campaigns posts.csv         # coordinated near-identical posting
osintml topics posts.csv            # what is this dataset about?
osintml train labelled.csv          # train your own classifier...
osintml apply new_posts.csv         # ...and run it on new posts
osintml test-model labelled.csv     # how accurate is a ready-made model?
osintml triage posts.csv            # selectors + entities + classify + campaigns -> one workbook
osintml init                        # write osintml.toml to change the defaults
```

Add `--report` to any of them for a self-contained HTML report.

## Check, download, work offline

```bash
osintml doctor                      # is this computer ready? prints a fix for each problem
osintml models list                 # which models your settings use, and which are downloaded
osintml models download --all       # while online
osintml models export models.zip    # copy them to a computer without internet...
osintml models import models.zip    # ...and install them there
```

Every option can be set in `osintml.toml`; options on the command line override it for one run.
