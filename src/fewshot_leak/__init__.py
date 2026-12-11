"""fewshot-leak: find eval items whose own copy, and answer, sit in the prompt."""

from .audit import AuditReport, Fields, ItemResult, Rate, audit, check_item, prompt_text, read_jsonl
from .pool import Overlap, overlap, split

__version__ = "0.1.0"

__all__ = [
    "AuditReport", "Fields", "ItemResult", "Overlap", "Rate", "audit", "check_item",
    "overlap", "prompt_text", "read_jsonl", "split",
]
