"""Static checks on files: few-shot pool vs eval set overlap, and a leak-proof split."""

from __future__ import annotations

from dataclasses import dataclass

from .text import content_hash, ngrams, words


@dataclass
class Overlap:
    eval_id: str
    pool_id: str
    kind: str  # "exact" | "near"
    containment: float
    same_label: bool | None


def overlap(
    pool: list[dict],
    eval_set: list[dict],
    *,
    input_field: str = "input",
    gold_field: str = "gold",
    id_field: str = "id",
    n: int = 8,
    threshold: float = 0.8,
) -> list[Overlap]:
    """Every eval item that has an exact or near-duplicate in the few-shot pool."""
    by_hash: dict[str, list[dict]] = {}
    gram_index: dict[tuple[str, ...], set[int]] = {}
    pool_words = []
    for j, rec in enumerate(pool):
        text = str(rec[input_field])
        by_hash.setdefault(content_hash(text), []).append(rec)
        w = words(text)
        pool_words.append(w)
        for g in set(ngrams(w, n)):
            gram_index.setdefault(g, set()).add(j)

    def label_eq(a: dict, b: dict) -> bool | None:
        if gold_field in a and gold_field in b:
            return " ".join(words(str(a[gold_field]))) == " ".join(words(str(b[gold_field])))
        return None

    out: list[Overlap] = []
    for i, rec in enumerate(eval_set):
        text = str(rec[input_field])
        eid = str(rec.get(id_field, i))
        exact = by_hash.get(content_hash(text))
        if exact:
            p = exact[0]
            out.append(Overlap(eid, str(p.get(id_field, "?")), "exact", 1.0, label_eq(rec, p)))
            continue
        grams = ngrams(words(text), n)
        if not grams:
            continue
        counts: dict[int, int] = {}
        for g in set(grams):
            for j in gram_index.get(g, ()):
                counts[j] = counts.get(j, 0) + 1
        if not counts:
            continue
        j, c = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))
        cont = c / len(set(grams))
        if cont >= threshold:
            p = pool[j]
            out.append(Overlap(eid, str(p.get(id_field, j)), "near", round(cont, 4), label_eq(rec, p)))
    return out


def split(records: list[dict], eval_fraction: float, *, input_field: str = "input",
          salt: str = "") -> tuple[list[dict], list[dict]]:
    """Deterministic split by normalized-content hash.

    Records whose inputs are equal after normalization always land on the same
    side, so duplicates cannot straddle the few-shot pool and the eval set.
    Adding records later never moves existing ones.
    """
    if not 0.0 < eval_fraction < 1.0:
        raise ValueError("eval_fraction must be between 0 and 1")
    pool, ev = [], []
    for rec in records:
        h = content_hash(salt + "\x00" + " ".join(words(str(rec[input_field]))))
        (ev if int(h[:8], 16) / 0x100000000 < eval_fraction else pool).append(rec)
    return pool, ev
