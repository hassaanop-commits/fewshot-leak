"""Audit rendered prompts from an eval run for prompt contamination.

For every graded item we take the prompt that was actually sent, remove the
one occurrence of the item that is the question being asked (the last one),
and look for the item again in what is left: verbatim, or as a near-duplicate
measured by word n-gram containment. When a copy is found we also check
whether the gold answer follows it, i.e. whether the prompt hands the model
the answer to the question it is being graded on.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .text import find_sublist, ngrams, normalize, rfind_sublist, words


@dataclass
class Fields:
    id: str = "id"
    input: str = "input"
    gold: str = "gold"
    prediction: str = "prediction"
    correct: str = "correct"
    prompt: str = "prompt"


@dataclass
class ItemResult:
    id: str
    leak: str  # "exact" | "near" | "none"
    containment: float  # share of the item's n-grams found outside the question slot
    answer_leaked: bool  # gold answer follows the leaked copy
    correct: bool | None
    detail: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Rate:
    k: int
    n: int

    @property
    def value(self) -> float | None:
        return self.k / self.n if self.n else None

    def wilson(self, z: float = 1.96) -> tuple[float, float] | None:
        if not self.n:
            return None
        p, n = self.k / self.n, self.n
        denom = 1 + z * z / n
        centre = (p + z * z / (2 * n)) / denom
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
        return max(0.0, centre - half), min(1.0, centre + half)

    def to_dict(self) -> dict:
        ci = self.wilson()
        return {"k": self.k, "n": self.n, "value": self.value,
                "ci95": list(ci) if ci else None}


@dataclass
class AuditReport:
    items: list[ItemResult]
    n: int
    exact: int
    near: int
    answer_leaked: int
    accuracy_all: Rate
    accuracy_leaked: Rate
    accuracy_clean: Rate
    settings: dict = field(default_factory=dict)

    @property
    def leaked(self) -> int:
        return self.exact + self.near

    @property
    def inflation(self) -> float | None:
        a, c = self.accuracy_all.value, self.accuracy_clean.value
        return None if a is None or c is None else a - c

    def to_dict(self) -> dict:
        return {
            "n": self.n, "leaked": self.leaked, "exact": self.exact, "near": self.near,
            "answer_leaked": self.answer_leaked,
            "accuracy_all": self.accuracy_all.to_dict(),
            "accuracy_leaked": self.accuracy_leaked.to_dict(),
            "accuracy_clean": self.accuracy_clean.to_dict(),
            "inflation": self.inflation,
            "settings": self.settings,
            "items": [i.to_dict() for i in self.items if i.leak != "none"],
        }


# --------------------------------------------------------------------------- #

def prompt_text(prompt: Any) -> str:
    """Flatten a prompt: a string, a chat ``messages`` list, or content parts."""
    if prompt is None:
        return ""
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, dict):
        if "messages" in prompt:
            return prompt_text(prompt["messages"])
        if "content" in prompt:
            return prompt_text(prompt["content"])
        if "text" in prompt:
            return prompt_text(prompt["text"])
        return ""
    if isinstance(prompt, list):
        return "\n\n".join(prompt_text(p) for p in prompt)
    return str(prompt)


def check_item(
    item_text: str,
    prompt: Any,
    gold: str | None = None,
    *,
    n: int = 8,
    threshold: float = 0.8,
    answer_window: int = 12,
) -> tuple[str, float, bool, str]:
    """Return (leak, containment, answer_leaked, detail) for one graded item."""
    q = words(item_text)
    if not q:
        return "none", 0.0, False, "empty item"

    sep = ["\u241e"]  # blocks n-grams that would span a removed question or a message boundary
    messages = prompt.get("messages") if isinstance(prompt, dict) else prompt
    last_user = _last_user_index(messages) if isinstance(messages, list) else None

    if last_user is not None:
        # Chat prompt: the question is in the last user message; everything else is context.
        before = [words(prompt_text(m)) for m in messages[:last_user]]
        after = [words(prompt_text(m)) for m in messages[last_user + 1:]]
        tail = words(prompt_text(messages[last_user]))
        slot = rfind_sublist(tail, q)
        if slot >= 0:
            tail = tail[:slot] + sep + tail[slot + len(q):]
            detail = ""
        else:
            detail = "item not found in the last user message; all of it treated as context"
        rest: list[str] = []
        for chunk in before + [tail] + after:
            rest += chunk + sep
    else:
        p = words(prompt_text(prompt))
        slot = rfind_sublist(p, q)
        if slot < 0:
            detail = "item not found verbatim in prompt; whole prompt searched"
            rest = p
        else:
            detail = ""
            rest = p[:slot] + sep + p[slot + len(q):]

    gold_w = words(gold) if gold else []

    def answer_after(end: int) -> bool:
        return bool(gold_w) and find_sublist(rest[end:end + answer_window + len(gold_w)], gold_w) >= 0

    pos = find_sublist(rest, q)
    if pos >= 0:
        return "exact", 1.0, answer_after(pos + len(q)), detail or "verbatim copy outside the question slot"

    if len(q) < n:
        return "none", 0.0, False, detail

    item_grams = ngrams(q, n)
    index: dict[tuple[str, ...], list[int]] = {}
    for i, g in enumerate(ngrams(rest, n)):
        index.setdefault(g, []).append(i)
    hits = [index[g] for g in item_grams if g in index]
    containment = len(hits) / len(item_grams)
    if containment < threshold:
        return "none", round(containment, 4), False, detail

    # Look for the answer after the last matching n-gram of the copy.
    best_end = max(max(h) for h in hits) + n
    return "near", round(containment, 4), answer_after(best_end), (
        detail or f"{containment:.0%} of the item's {n}-grams appear outside the question slot")


def _last_user_index(messages: list) -> int | None:
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, dict) and m.get("role") == "user":
            return i
    return None


def _is_correct(rec: dict, f: Fields) -> bool | None:
    if f.correct in rec and rec[f.correct] is not None:
        v = rec[f.correct]
        if isinstance(v, str):
            return v.strip().lower() in ("1", "true", "yes", "correct", "pass")
        return bool(v)
    if f.prediction in rec and f.gold in rec:
        return normalize(str(rec[f.prediction])) == normalize(str(rec[f.gold]))
    return None


def audit(
    records: Iterable[dict],
    fields: Fields | None = None,
    *,
    n: int = 8,
    threshold: float = 0.8,
    answer_window: int = 12,
) -> AuditReport:
    f = fields or Fields()
    items: list[ItemResult] = []
    for i, rec in enumerate(records):
        if f.input not in rec or f.prompt not in rec:
            raise ValueError(f"record {i}: needs '{f.input}' and '{f.prompt}' fields")
        gold = rec.get(f.gold)
        leak, cont, ans, detail = check_item(
            str(rec[f.input]), rec[f.prompt], None if gold is None else str(gold),
            n=n, threshold=threshold, answer_window=answer_window)
        items.append(ItemResult(str(rec.get(f.id, i)), leak, cont, ans, _is_correct(rec, f), detail))

    graded = [it for it in items if it.correct is not None]
    leaked = [it for it in graded if it.leak != "none"]
    clean = [it for it in graded if it.leak == "none"]
    return AuditReport(
        items=items,
        n=len(items),
        exact=sum(it.leak == "exact" for it in items),
        near=sum(it.leak == "near" for it in items),
        answer_leaked=sum(it.answer_leaked for it in items),
        accuracy_all=Rate(sum(it.correct for it in graded), len(graded)),
        accuracy_leaked=Rate(sum(it.correct for it in leaked), len(leaked)),
        accuracy_clean=Rate(sum(it.correct for it in clean), len(clean)),
        settings={"ngram": n, "threshold": threshold, "answer_window": answer_window},
    )


def read_jsonl(path: str | Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON ({exc.msg})") from None
    return out
