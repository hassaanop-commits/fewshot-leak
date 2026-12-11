"""Command-line interface: ``fewshot-leak``."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .audit import Fields, audit, read_jsonl
from .pool import overlap, split


def _pct(rate) -> str:
    if rate.value is None:
        return "n/a"
    lo, hi = rate.wilson()
    return f"{rate.value:.3f} [{lo:.3f}, {hi:.3f}] ({rate.k}/{rate.n})"


def _cmd_audit(args) -> int:
    fields = Fields(id=args.id_field, input=args.input_field, gold=args.gold_field,
                    prediction=args.prediction_field, correct=args.correct_field,
                    prompt=args.prompt_field)
    report = audit(read_jsonl(args.run), fields, n=args.ngram, threshold=args.threshold,
                   answer_window=args.answer_window)
    if args.format == "json":
        print(json.dumps(report.to_dict(), indent=2))
    else:
        share = report.leaked / report.n if report.n else 0.0
        print(f"fewshot-leak audit: {report.n} graded prompts")
        print(f"  contaminated prompts : {report.leaked} ({share:.1%})  "
              f"exact {report.exact}, near-duplicate {report.near}")
        print(f"  gold answer leaked   : {report.answer_leaked}")
        print(f"  accuracy, all        : {_pct(report.accuracy_all)}")
        print(f"  accuracy, leaked     : {_pct(report.accuracy_leaked)}")
        print(f"  accuracy, clean only : {_pct(report.accuracy_clean)}")
        if report.inflation is not None:
            print(f"  inflation (all - clean): {report.inflation:+.3f}")
        shown = [i for i in report.items if i.leak != "none"][: args.show]
        if shown:
            print("")
            print("  first contaminated items:")
            for it in shown:
                ans = ", answer in prompt" if it.answer_leaked else ""
                print(f"    {it.id}: {it.leak} (containment {it.containment:.2f}{ans})")
    limit = args.max_leaked
    return 1 if limit is not None and report.leaked > limit else 0


def _cmd_overlap(args) -> int:
    pool, ev = read_jsonl(args.pool), read_jsonl(args.eval)
    hits = overlap(pool, ev, input_field=args.input_field, gold_field=args.gold_field,
                   id_field=args.id_field, n=args.ngram, threshold=args.threshold)
    if args.format == "json":
        print(json.dumps([h.__dict__ for h in hits], indent=2))
    else:
        exact = sum(h.kind == "exact" for h in hits)
        print(f"fewshot-leak overlap: {len(hits)}/{len(ev)} eval items have a copy in the pool "
              f"(exact {exact}, near-duplicate {len(hits) - exact}); pool size {len(pool)}")
        for h in hits[: args.show]:
            lab = "" if h.same_label is None else (", same label" if h.same_label else ", different label")
            print(f"  {h.eval_id} <- {h.pool_id}: {h.kind} ({h.containment:.2f}{lab})")
    limit = args.max_leaked
    return 1 if limit is not None and len(hits) > limit else 0


def _cmd_split(args) -> int:
    records = read_jsonl(args.data)
    pool, ev = split(records, args.eval_fraction, input_field=args.input_field, salt=args.salt)
    for path, recs in ((args.pool_out, pool), (args.eval_out, ev)):
        with open(path, "w", encoding="utf-8") as fh:
            for r in recs:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"fewshot-leak split: {len(pool)} pool -> {args.pool_out}, {len(ev)} eval -> {args.eval_out}")
    return 0


def _common(p, *, gold=True):
    p.add_argument("--input-field", default="input", help="item text field (default: input)")
    p.add_argument("--id-field", default="id")
    if gold:
        p.add_argument("--gold-field", default="gold")
    p.add_argument("--ngram", type=int, default=8, help="word n-gram size (default: 8)")
    p.add_argument("--threshold", type=float, default=0.8,
                   help="n-gram containment that counts as a near-duplicate (default: 0.8)")
    p.add_argument("--format", choices=["text", "json"], default="text")
    p.add_argument("--show", type=int, default=10, help="contaminated items to list (default: 10)")
    p.add_argument("--max-leaked", type=int, default=None,
                   help="exit 1 when more items than this are contaminated (CI gate)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="fewshot-leak",
        description="Find eval items whose own copy, and gold answer, appear in the prompt they were graded with.")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    a = sub.add_parser("audit", help="audit rendered prompts from an eval run (JSONL)")
    a.add_argument("run")
    _common(a)
    a.add_argument("--prompt-field", default="prompt", help="rendered prompt: string or chat messages")
    a.add_argument("--prediction-field", default="prediction")
    a.add_argument("--correct-field", default="correct", help="boolean field; overrides prediction == gold")
    a.add_argument("--answer-window", type=int, default=12,
                   help="words after a leaked copy searched for the gold answer (default: 12)")
    a.set_defaults(func=_cmd_audit)

    o = sub.add_parser("overlap", help="compare a few-shot pool file with an eval file")
    o.add_argument("--pool", required=True)
    o.add_argument("--eval", required=True)
    _common(o)
    o.set_defaults(func=_cmd_overlap)

    s = sub.add_parser("split", help="split labeled data into pool/eval by normalized-content hash")
    s.add_argument("data")
    s.add_argument("--eval-fraction", type=float, default=0.2)
    s.add_argument("--pool-out", required=True)
    s.add_argument("--eval-out", required=True)
    s.add_argument("--input-field", default="input")
    s.add_argument("--salt", default="", help="change to draw a different but still stable split")
    s.set_defaults(func=_cmd_split)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"fewshot-leak: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
