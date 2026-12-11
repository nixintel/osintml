"""The modes (sub-commands) of osintml.

Every mode module exposes the same things, so cli, menu and triage can share them:

    NAME = "selectors"                 # the command name and its [section] in osintml.toml
    HELP = "one line for the menu and --help"
    DESCRIPTION = "longer help with EXAMPLES" (optional)
    DATA = True                        # True = reads a file of posts and gets the common options
    OUTPUTS = {"selectors": "output"}  # Result frame name -> setting holding its file name
    MODELS = [("model", "hf")]         # settings naming a model, and its kind (see models.KINDS)
    PROMPTS = [("threshold", "Score needed to flag", "float")]   # the guided menu's questions
    def add_arguments(parser): ...     # mode-specific options; defaults come from the config
    def run(cfg) -> Result: ...        # cfg = merged settings; compute and print, don't write files

cli.py writes each frame of the Result to its output file.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field

# Order here is the order in --help and in the guided menu.
# Module names (a module's NAME is its command, e.g. test_model -> test-model).
MODE_MODULES = ["classify", "sentiment", "entities", "selectors", "search", "campaigns",
                "topics", "train", "apply", "test_model", "triage", "models_cmd", "doctor",
                "init"]


@dataclass
class Result:
    frames: dict = field(default_factory=dict)       # name -> DataFrame, written by cli.py
    summary: list = field(default_factory=list)      # report sections (HTML report)
    models_used: list = field(default_factory=list)  # model names, for the report/run config
    rows_in: int | None = None                       # rows analysed, after max_posts
    files: list = field(default_factory=list)        # other files the mode wrote itself
    exit_code: int = 0


def load_modes():
    return [importlib.import_module(f"osintml.modes.{name}") for name in MODE_MODULES]
