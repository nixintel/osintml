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

```bash
osintml --help                      # list the modes
osintml selectors posts.csv         # wallets, emails, IPs, handles... and who shares them
osintml init                        # write osintml.toml to change the defaults
```

Every option can be set in `osintml.toml`; options on the command line override it for one run.
