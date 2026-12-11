import json
import sys
from pathlib import Path

import pytest

from fewshot_leak import Rate, audit, check_item, overlap, prompt_text, split
from fewshot_leak.cli import main
from fewshot_leak.text import content_hash, normalize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples"))

Q = "the dashboard loads forever and then shows error 500 on my laptop"


def prompt(*shots, query=Q):
    parts = ["Route the ticket."]
    parts += [f"Ticket: {t}\nQueue: {q}" for t, q in shots]
    parts.append(f"Ticket: {query}\nQueue:")
    return "\n\n".join(parts)


# --- check_item --------------------------------------------------------------------

def test_clean_prompt():
    leak, cont, ans, _ = check_item(Q, prompt(("my invoice is wrong", "billing")), "technical")
    assert (leak, ans) == ("none", False)
    assert cont == 0.0


def test_exact_copy_with_answer():
    leak, cont, ans, _ = check_item(Q, prompt((Q, "technical")), "technical")
    assert (leak, cont, ans) == ("exact", 1.0, True)


def test_exact_copy_survives_case_and_punctuation():
    shot = Q.upper() + "!!!"
    leak, _, ans, _ = check_item(Q, prompt((shot, "technical")), "technical")
    assert (leak, ans) == ("exact", True)


def test_copy_with_different_label_is_leak_without_answer():
    leak, _, ans, _ = check_item(Q, prompt((Q, "billing")), "technical")
    assert (leak, ans) == ("exact", False)


def test_near_duplicate():
    near = Q.replace("laptop", "desktop") + " since monday"
    leak, cont, ans, _ = check_item(Q, prompt((near, "technical")), "technical")
    assert leak == "near"
    assert 0.8 <= cont < 1.0
    assert ans


def test_shared_template_below_threshold_is_not_flagged():
    other = "the dashboard loads forever on my phone when I open the reports tab"
    leak, cont, _, _ = check_item(Q, prompt((other, "technical")), "technical")
    assert leak == "none" and cont < 0.8


def test_question_slot_itself_is_not_a_leak():
    leak, _, _, _ = check_item(Q, f"Classify: {Q}", "technical")
    assert leak == "none"


def test_chat_question_slot_is_last_user_message_only():
    # The item appears once, in a shot; the question was rendered differently.
    msgs = [{"role": "user", "content": Q}, {"role": "assistant", "content": "technical"},
            {"role": "user", "content": "Classify ticket #7 (text truncated)"}]
    leak, _, ans, detail = check_item(Q, msgs, "technical")
    assert (leak, ans) == ("exact", True)
    assert "last user message" in detail


def test_string_prompt_treats_last_occurrence_as_question():
    leak, _, _, _ = check_item(Q, prompt((Q, "technical"), query="something else entirely"), "technical")
    assert leak == "none"  # documented limit: use chat messages to disambiguate


def test_ngrams_do_not_span_the_removed_question():
    # Words before and after the question slot must not join into a fake n-gram.
    q = "a b c d e f g h"
    p = "a b c d " + q + " e f g h"
    leak, _, _, _ = check_item(q, p, None, n=8)
    assert leak == "none"


def test_short_items_only_match_exactly():
    leak, _, _, _ = check_item("reset password", "Ticket: reset my password\n\nTicket: reset password", None)
    assert leak == "none"


def test_answer_must_follow_the_copy():
    # Gold label appears in the prompt, but far from the leaked copy.
    p = "technical " + " ".join(["filler"] * 30) + f" Ticket: {Q} Queue: billing Ticket: {Q} Queue:"
    leak, _, ans, _ = check_item(Q, p, "technical")
    assert (leak, ans) == ("exact", False)


def test_chat_messages_prompt():
    msgs = [{"role": "system", "content": "Route."},
            {"role": "user", "content": [{"type": "text", "text": Q}]},
            {"role": "assistant", "content": "technical"},
            {"role": "user", "content": Q}]
    assert check_item(Q, msgs, "technical")[0] == "exact"
    assert "Route." in prompt_text({"messages": msgs})


# --- audit --------------------------------------------------------------------------

def test_audit_accuracy_split_and_inflation():
    recs = [
        {"id": "a", "input": Q, "gold": "technical", "prediction": "technical", "prompt": prompt((Q, "technical"))},
        {"id": "b", "input": "my invoice is wrong again", "gold": "billing", "prediction": "refund",
         "prompt": prompt(("tracking stuck for a week", "shipping"), query="my invoice is wrong again")},
        {"id": "c", "input": "cannot log in at all today", "gold": "login", "correct": True,
         "prompt": prompt(("tracking stuck for a week", "shipping"), query="cannot log in at all today")},
    ]
    r = audit(recs)
    assert (r.n, r.exact, r.near, r.answer_leaked) == (3, 1, 0, 1)
    assert (r.accuracy_all.k, r.accuracy_all.n) == (2, 3)
    assert (r.accuracy_clean.k, r.accuracy_clean.n) == (1, 2)
    assert r.inflation == pytest.approx(2 / 3 - 1 / 2)


def test_audit_requires_fields():
    with pytest.raises(ValueError):
        audit([{"input": "x"}])


def test_wilson_interval():
    lo, hi = Rate(127, 150).wilson()
    assert lo == pytest.approx(0.7804, abs=1e-3)
    assert hi == pytest.approx(0.8964, abs=1e-3)
    assert Rate(0, 0).wilson() is None


# --- pool overlap and split --------------------------------------------------------

def test_overlap_exact_and_near():
    pool = [{"id": "p1", "input": Q.upper(), "gold": "technical"},
            {"id": "p2", "input": "my parcel was delivered to the wrong address on tuesday evening", "gold": "shipping"}]
    ev = [{"id": "e1", "input": Q, "gold": "technical"},
          {"id": "e2", "input": "my parcel was delivered to the wrong address on tuesday", "gold": "billing"},
          {"id": "e3", "input": "totally unrelated question about invoices", "gold": "billing"}]
    hits = {h.eval_id: h for h in overlap(pool, ev)}
    assert hits["e1"].kind == "exact" and hits["e1"].same_label is True
    assert hits["e2"].kind == "near" and hits["e2"].same_label is False
    assert "e3" not in hits


def test_split_keeps_normalized_duplicates_together_and_is_stable():
    recs = [{"input": f"ticket number {i} about something"} for i in range(400)]
    recs += [{"input": r["input"].upper() + "?"} for r in recs[:50]]
    pool, ev = split(recs, 0.25)
    pool_h = {content_hash(r["input"]) for r in pool}
    assert not pool_h & {content_hash(r["input"]) for r in ev}
    assert 0.15 < len(ev) / len(recs) < 0.35
    pool2, ev2 = split(recs + [{"input": "a brand new ticket"}], 0.25)
    assert [r["input"] for r in ev2 if r["input"] != "a brand new ticket"] == [r["input"] for r in ev]


def test_split_rejects_bad_fraction():
    with pytest.raises(ValueError):
        split([{"input": "x"}], 1.5)


def test_normalize():
    assert normalize("Hello,  WORLD!! ") == "hello world"


# --- demo reproduces README numbers -------------------------------------------------

def test_demo_numbers_match_readme():
    import demo
    got = {}
    for name, recs in demo.scenarios().items():
        r = audit(recs)
        got[name] = (r.n, r.leaked, r.answer_leaked, r.accuracy_all.k, r.accuracy_clean.k, r.accuracy_clean.n)
    assert got == {
        "shared-index": (150, 150, 150, 150, 0, 0),
        "row-split": (150, 23, 23, 127, 104, 127),
        "hash-split": (152, 13, 13, 128, 115, 139),
    }


# --- CLI ----------------------------------------------------------------------------

def test_cli_audit_sample(capsys):
    assert main(["audit", str(ROOT / "examples" / "sample_run.jsonl")]) == 0
    out = capsys.readouterr().out
    assert "contaminated prompts : 2 (50.0%)" in out


def test_cli_gate_and_json(capsys):
    assert main(["audit", str(ROOT / "examples" / "sample_run.jsonl"), "--max-leaked", "0",
                 "--format", "json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["leaked"] == 2 and len(data["items"]) == 2


def test_cli_overlap_and_split(tmp_path, capsys):
    data = tmp_path / "data.jsonl"
    rows = [{"id": str(i), "input": f"ticket {i} about a delayed parcel and a refund request", "gold": "x"}
            for i in range(100)]
    data.write_text("\n".join(json.dumps(r) for r in rows))
    pool, ev = tmp_path / "pool.jsonl", tmp_path / "eval.jsonl"
    assert main(["split", str(data), "--pool-out", str(pool), "--eval-out", str(ev)]) == 0
    assert main(["overlap", "--pool", str(pool), "--eval", str(ev), "--max-leaked", "0"]) == 0
    assert main(["overlap", "--pool", str(data), "--eval", str(ev), "--max-leaked", "0"]) == 1


def test_cli_bad_file(tmp_path, capsys):
    p = tmp_path / "bad.jsonl"
    p.write_text("{not json")
    assert main(["audit", str(p)]) == 2
