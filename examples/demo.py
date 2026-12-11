"""Reproduce the README results: three ways of building a few-shot pool.

Builds a synthetic support-ticket routing dataset (5 queues), samples an eval
set, and renders an 8-shot prompt for every eval ticket with a retrieval-based
few-shot selector. The "model" is a deliberately simple stand-in, not an LLM:
it answers with the queue of the most similar shot in its prompt
(1-nearest-neighbour over the prompt). That makes the effect of a leaked shot
visible and deterministic. Scenarios:

  shared-index  few-shot index built from the same file the eval was sampled from
  row-split     pool and eval split by row; resubmitted duplicate tickets straddle the split
  hash-split    split with fewshot_leak.split (normalized-content hash)

Run:  python examples/demo.py [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from fewshot_leak import audit, split
from fewshot_leak.text import words

QUEUES = {
    "billing": [
        "I was charged twice for my {plan} subscription this month",
        "my invoice for {month} shows the wrong amount",
        "please update the card on file, the old one expired",
        "why did my bill go up after the {plan} upgrade",
        "I need a VAT invoice for the {month} payment",
    ],
    "login": [
        "I cannot log in, the password reset email never arrives",
        "two-factor code is rejected every time on my {device}",
        "my account is locked after too many attempts",
        "sign in with Google fails with an error on {device}",
        "I changed my email and now I cannot sign in",
    ],
    "shipping": [
        "my order {order} has not arrived after {days} days",
        "tracking for {order} has been stuck for a week",
        "the parcel was delivered to the wrong address",
        "can I change the delivery address for order {order}",
        "courier marked {order} delivered but nothing came",
    ],
    "refund": [
        "I returned order {order} {days} days ago and still no refund",
        "please refund the {plan} plan, I cancelled within the trial",
        "the refund went to my old card, what happens now",
        "how long does a refund take after the return is received",
        "I was promised a partial refund for the damaged item in {order}",
    ],
    "technical": [
        "the app crashes when I open settings on my {device}",
        "export to CSV produces an empty file",
        "sync stopped working after the latest update on {device}",
        "the dashboard loads forever and then shows error 500",
        "notifications are not showing up on my {device}",
    ],
}
FILL = {
    "plan": ["Pro", "Team", "Basic", "annual", "monthly"],
    "month": ["March", "April", "May", "June", "July"],
    "device": ["iPhone", "Android phone", "iPad", "Windows laptop", "Mac"],
    "days": ["5", "9", "12", "14", "21"],
}
DETAILS = [
    "my account id is {acct}",
    "it started on {weekday} around {hour}:00",
    "I already tried {fix}",
    "this happened {times} times since {weekday}",
    "I am writing from {city}",
    "my reference number is {ref}",
]
DETAIL_FILL = {
    "weekday": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "fix": ["reinstalling the app", "clearing the cache", "a different browser",
            "restarting my phone", "contacting my bank", "logging out and in"],
    "city": ["Lahore", "Karachi", "Austin", "Leeds", "Toronto", "Dubai", "Berlin", "Sydney"],
}
OPENERS = ["", "hi, ", "hello team, ", "urgent: ", "quick question - ", "hey, "]
CLOSERS = ["", " thanks", " please help", " this is the second time I ask", " any update?"]


def _fill(rng: random.Random) -> dict:
    vals = {k: rng.choice(v) for k, v in FILL.items()}
    vals.update({k: rng.choice(v) for k, v in DETAIL_FILL.items()})
    vals.update(order=f"#{rng.randint(10000, 99999)}", acct=f"AC-{rng.randint(1000, 9999)}",
                ref=f"R{rng.randint(100000, 999999)}", hour=rng.randint(7, 23),
                times=rng.randint(2, 9))
    return vals


def make_tickets(n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    queues = list(QUEUES)
    out = []
    for i in range(n):
        q = rng.choice(queues)
        text = rng.choice(QUEUES[q]).format(**_fill(rng))
        if rng.random() < 0.25:  # ambiguous ticket: a second issue from another queue
            other = rng.choice([x for x in queues if x != q])
            extra = rng.choice(QUEUES[other]).format(**_fill(rng))
            text = f"{text}, also {extra}"
            if rng.random() < 0.5:
                q = other  # the agent routed it by the second issue
        detail = rng.choice(DETAILS).format(**_fill(rng))
        text = rng.choice(OPENERS) + text + ", " + detail + rng.choice(CLOSERS)
        out.append({"id": f"T{i:04d}", "input": text, "gold": q})
    # Customers resubmit: ~7% exact resubmissions with different casing/punctuation.
    for k in range(int(n * 0.07)):
        src = out[rng.randrange(len(out))]
        out.append({"id": f"T{n + k:04d}", "input": src["input"].upper() + "!!", "gold": src["gold"]})
    rng.shuffle(out)
    return out


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


def render(shots: list[dict], query: str) -> str:
    parts = ["Route the support ticket to one queue: billing, login, shipping, refund, technical."]
    for s in shots:
        parts.append(f"Ticket: {s['input']}\nQueue: {s['gold']}")
    parts.append(f"Ticket: {query}\nQueue:")
    return "\n\n".join(parts)


def run(pool: list[dict], eval_set: list[dict], k: int = 8) -> list[dict]:
    pool_sets = [(set(words(p["input"])), p) for p in pool]
    records = []
    for e in eval_set:
        qs = set(words(e["input"]))
        ranked = sorted(pool_sets, key=lambda t: (-jaccard(qs, t[0]), t[1]["id"]))[:k]
        shots = [p for _, p in reversed(ranked)]  # nearest shot sits right above the question
        prediction = ranked[0][1]["gold"]          # stand-in model: copy the nearest shot's queue
        records.append({"id": e["id"], "input": e["input"], "gold": e["gold"],
                        "prediction": prediction, "prompt": render(shots, e["input"])})
    return records


def scenarios(n: int = 600, eval_n: int = 150, seed: int = 7) -> dict[str, list[dict]]:
    data = make_tickets(n, seed)
    rng = random.Random(seed + 1)

    # shared-index: eval sampled from the file, index built from the whole file
    shared_eval = rng.sample(data, eval_n)
    # row-split: last eval_n rows held out, duplicates can sit on both sides
    row_pool, row_eval = data[:-eval_n], data[-eval_n:]
    # hash-split: normalized-content hash split
    hash_pool, hash_eval = split(data, eval_n / len(data), salt="demo")

    return {
        "shared-index": run(data, shared_eval),
        "row-split": run(row_pool, row_eval),
        "hash-split": run(hash_pool, hash_eval),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="write each scenario's run as JSONL into this directory")
    args = ap.parse_args()
    print(f"{'scenario':<13} {'n':>4} {'leaked':>7} {'answer':>7} {'reported':>9} {'clean':>7} {'inflation':>10}")
    for name, recs in scenarios().items():
        r = audit(recs)
        clean = "n/a" if r.accuracy_clean.value is None else f"{r.accuracy_clean.value:.3f}"
        infl = "n/a" if r.inflation is None else f"{r.inflation:+.3f}"
        print(f"{name:<13} {r.n:>4} {r.leaked:>7} {r.answer_leaked:>7} "
              f"{r.accuracy_all.value:>9.3f} {clean:>7} {infl:>10}")
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            with open(Path(args.out) / f"{name}.jsonl", "w", encoding="utf-8") as fh:
                for rec in recs:
                    fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
