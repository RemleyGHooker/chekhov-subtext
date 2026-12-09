"""Stated vs. revealed desire: an Inspect eval built from hand-labeled Chekhov passages."""

from .data import FIELDS, describe, load_passages, validate_rows
from .metrics import cohens_kappa, mcnemar_exact, precision_table, summarize, wilson_interval
from .task import CONDITIONS, subtext

__all__ = ["CONDITIONS", "FIELDS", "cohens_kappa", "describe", "load_passages", "mcnemar_exact", "precision_table", "subtext", "summarize", "validate_rows", "wilson_interval"]
__version__ = "0.7.0"
