"""Stated vs. revealed desire: an Inspect eval built from hand-labeled Chekhov passages."""

from .data import FIELDS, load_passages, validate_rows
from .metrics import cohens_kappa, summarize, wilson_interval
from .task import CONDITIONS, subtext

__all__ = ["CONDITIONS", "FIELDS", "cohens_kappa", "load_passages", "subtext", "summarize", "validate_rows", "wilson_interval"]
__version__ = "0.1.0"
