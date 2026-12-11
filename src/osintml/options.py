"""Command-line options shared by several modes (the common data options are in cli.py)."""

from __future__ import annotations


def add_device_option(group):
    group.add_argument("--device", metavar="DEVICE",
                       help="where the model runs: auto, cpu, cuda, cuda:N or mps")


def add_batch_size_option(group):
    group.add_argument("--batch-size", type=int,
                       help="posts per batch; lower this if you run out of memory")
