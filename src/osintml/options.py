"""Command-line options shared by several modes (the common data options are in cli.py)."""

from __future__ import annotations


def add_device_option(group):
    group.add_argument("--device", metavar="DEVICE",
                       help="where the model runs: auto, cpu, cuda, cuda:N or mps")


def add_list_option(group, help):
    # The leading underscore keeps it out of the saved run settings.
    group.add_argument("--list", dest="_list", action="store_true", help=help)


def add_batch_size_option(group):
    group.add_argument("--batch-size", type=int,
                       help="posts per batch; lower this if you run out of memory")


def add_embedding_options(group, model_help="sentence-transformers model"):
    import argparse
    group.add_argument("--model", help=model_help)
    add_device_option(group)
    group.add_argument("--cache", dest="embedding_cache", action=argparse.BooleanOptionalAction,
                       help="save embeddings so a re-run on the same posts is instant")
    group.add_argument("--cache-dir", metavar="FOLDER",
                       help="where to save them ('' = your user cache folder)")
