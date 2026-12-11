# fewshot-leak

[![CI](https://github.com/hassaanop-commits/fewshot-leak/actions/workflows/ci.yml/badge.svg)](https://github.com/hassaanop-commits/fewshot-leak/actions/workflows/ci.yml)

Find eval items whose own copy, and gold answer, appear in the prompt they were graded with. Then see what your score is on the items that were not leaked.

## The problem

Retrieval-based few-shot selection is a sensible engineering choice: put the most similar labeled examples above the question. But if the retrieval pool and the eval set come from the same file, the most similar example to an eval item is the item itself, with its label attached. The eval then grades the model on questions whose answers are in the prompt.

- A ticket-routing eval scored **0.94 for five weeks**. The few-shot index had been built from the same `labeled_tickets.jsonl` the eval was sampled from. After rebuilding the index from the few-shot side only, the same eval scored **0.79** ([write-up](https://dev.to/ethanwritesai/our-few-shot-examples-came-from-the-eval-set-the-094-was-fiction-b78)). The leak was found by chance, by reading one rendered prompt from a slow trace.
- The same pattern, with the eval CSV becoming the in-context examples through a retrieval index, is described in [The Eval Set That Started Leaking Into Your Prompt](https://tianpan.co/blog/2026-06-01-the-eval-set-that-started-leaking-into-your-prompt).
- [Questionable practices in machine learning](https://arxiv.org/abs/2407.12220) names this **prompt contamination**: drawing few-shot examples from the benchmark data, or including the answer in the prompt.

Train/eval decontamination tools compare two files. That misses the case above, where the files are fine and the leak happens at render time through a retrieval index. `fewshot-leak` audits the prompts that were actually sent.

## How it works

`fewshot-leak audit` reads an eval run as JSONL: one graded item per line, with the item text, the gold answer, the prediction (or a `correct` flag) and the rendered prompt (a string or a chat `messages` list).

For each item:

1. **Remove the question slot.** In a chat prompt the question is the last user message. In a string prompt it is the last occurrence of the item. A separator replaces it, so n-grams cannot join across the gap.
2. **Look for the item in the rest of the prompt.** It is `exact` if the item's normalized words appear verbatim (case, punctuation and Unicode forms are normalized). It is `near` if at least 80% of its word 8-grams appear. [Tulu 3](https://arxiv.org/abs/2411.15124) uses 8-gram matching for decontamination; [GPT-3](https://arxiv.org/abs/2005.14165) used 13-grams.
3. **Check for the answer.** Does the gold label appear within 12 words after the leaked copy? If so, the prompt hands the model the answer.
4. **Split the score.** Report accuracy on all items, on leaked items and on clean items, each with a 95% Wilson interval. Inflation is all minus clean.

Two file-level commands help prevent the leak:

- `fewshot-leak overlap --pool pool.jsonl --eval eval.jsonl` lists eval items with an exact or near-duplicate in the few-shot pool, and whether the pool copy has the same label.
- `fewshot-leak split data.jsonl` splits labeled data by a hash of normalized content. Resubmitted duplicates always land on the same side, and adding rows never moves existing ones.

## Results

`examples/demo.py` builds a synthetic support-ticket routing dataset of 642 tickets in 5 queues: 600 originals (159 of them raise two issues) plus 42 resubmissions that differ only in case and punctuation. It renders an 8-shot prompt for every eval ticket with a nearest-neighbour few-shot selector, then answers with a deterministic stand-in model that copies the queue of the most similar shot.

**The stand-in is not an LLM.** It makes the effect of a leaked shot visible and reproducible without an API key. With a real model, the size of the inflation depends on how strongly the model copies a matching example.

The pool is built three ways. Output of `python examples/demo.py`, plus the intervals from `fewshot-leak audit`:

| few-shot pool | eval n | contaminated prompts | answer in prompt | reported accuracy | clean-only accuracy (95% CI) | inflation |
|---|---:|---:|---:|---:|---:|---:|
| shared index (pool = whole file) | 150 | 150 (100%) | 150 | 1.000 | n/a, no clean items | n/a |
| split by row | 150 | 23 (15.3%): 12 exact, 11 near | 23 | 0.847 | 0.819 [0.743, 0.876] | +0.028 |
| split by content hash (`fewshot-leak split`) | 152 | 13 (8.6%): 0 exact, 13 near | 13 | 0.842 | 0.827 [0.756, 0.881] | +0.015 |

How to read it:

- **Shared index.** Every prompt contains the graded ticket and its queue directly above the question, and the reported score is perfect. The honest score in the clean conditions is about 0.82, so the leak is worth roughly 17 to 18 points. That is the same order as the 15-point drop in the write-up above.
- **Split by row.** Resubmitted tickets straddle the split. The 23 leaked items score 23/23, and the clean items score 0.819.
- **Split by content hash.** All exact leaks are gone. The 13 remaining flags are tickets with the same wording that differ only in an account number or city. Whether those count as contamination is a policy choice. Tulu 3 treats "only the numbers differ" as contaminated. Raise `--threshold` to ignore them.

## Install

```bash
pip install git+https://github.com/hassaanop-commits/fewshot-leak
```

Python 3.10+, no runtime dependencies.

## Usage

Log one record per graded item with the prompt exactly as sent:

```json
{"id": "q1", "input": "I was charged twice ...", "gold": "billing", "prediction": "billing",
 "prompt": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, ...]}
```

```console
$ fewshot-leak audit examples/sample_run.jsonl
fewshot-leak audit: 4 graded prompts
  contaminated prompts : 2 (50.0%)  exact 2, near-duplicate 0
  gold answer leaked   : 2
  accuracy, all        : 0.750 [0.301, 0.954] (3/4)
  accuracy, leaked     : 1.000 [0.342, 1.000] (2/2)
  accuracy, clean only : 0.500 [0.095, 0.905] (1/2)
  inflation (all - clean): +0.250

  first contaminated items:
    q1: exact (containment 1.00, answer in prompt)
    q2: exact (containment 1.00, answer in prompt)
```

Other field names: `--input-field`, `--gold-field`, `--prediction-field`, `--correct-field`, `--prompt-field`, `--id-field`. Tuning: `--ngram` (default 8), `--threshold` (default 0.8), `--answer-window` (default 12). Output: `--format json`.

CI gate: `--max-leaked 0` exits 1 if any prompt is contaminated. It works on `audit` and `overlap`.

Prevent it at the source:

```bash
fewshot-leak split labeled.jsonl --eval-fraction 0.2 --pool-out fewshot_pool.jsonl --eval-out eval.jsonl
fewshot-leak overlap --pool fewshot_pool.jsonl --eval eval.jsonl --max-leaked 0
```

As a library:

```python
from fewshot_leak import audit, read_jsonl

report = audit(read_jsonl("run.jsonl"))
print(report.leaked, report.accuracy_clean.value, report.inflation)
```

## Limits

- Matching is lexical. Paraphrases with little word overlap are not caught. For paraphrase-level checks, see the LLM-based [llm-decontaminator](https://github.com/lm-sys/llm-decontaminator).
- In a string prompt, the last occurrence of the item is assumed to be the question. If the question is rendered differently from the `input` field (truncated or reformatted), log a chat `messages` list instead: there the question is taken from the last user message.
- The answer check looks for the gold string after the leaked copy. It suits short labels (classes, short answers) better than long free-text answers.
- Clean-only accuracy is an estimate on a subset. If leaked items are systematically easier or harder than the rest, it is biased. Treat it as a diagnostic, not a replacement for a properly split eval.
- The demo uses synthetic tickets and a stand-in model, so its numbers show the mechanism, not the size of the effect on any production system.

## References

- E. Walker, *Our few-shot examples came from the eval set. The 0.94 was fiction.*, DEV, 2026. https://dev.to/ethanwritesai/our-few-shot-examples-came-from-the-eval-set-the-094-was-fiction-b78
- *The Eval Set That Started Leaking Into Your Prompt*, tianpan.co, 2026. https://tianpan.co/blog/2026-06-01-the-eval-set-that-started-leaking-into-your-prompt
- G. Leech et al., *Questionable practices in machine learning*, 2024 (section 3.1.2, prompt contamination). https://arxiv.org/abs/2407.12220
- N. Lambert et al., *Tulu 3: Pushing Frontiers in Open Language Model Post-Training*, 2024 (section 3.2, 8-gram decontamination). https://arxiv.org/abs/2411.15124
- T. Brown et al., *Language Models are Few-Shot Learners*, 2020 (13-gram contamination analysis). https://arxiv.org/abs/2005.14165
- E. B. Wilson, *Probable inference, the law of succession, and statistical inference*, JASA, 1927.

## License

MIT © 2026 Muhammad Hassaan
