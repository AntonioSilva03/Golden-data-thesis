# golden_v1: synthetic review histories for testing LLM schedulers against FSRS

`golden_v1` is a small, fixed benchmark for one question: **can a language model reproduce what the FSRS spaced-repetition
algorithm, and a simple scheduling policy built on top of it, would do for a flashcard?**

It contains 300 invented review histories of one card each (dates and ratings only), generated with a fixed random seed.
For every history the correct answer is computed exactly, so any scheduler (an LLM, a heuristic, another algorithm) can be
scored against it. **There is no question text and no data from real students.** The histories are random draws, not
recorded behaviour.

> Status: companion data of an MSc dissertation (Universidade do Minho). Code and data are released under the MIT
> licence (see `LICENSE`). A citation entry will be added when the dissertation is public.

## What is in this folder

```
data/
  golden_v1.jsonl        300 cases, one JSON object per line
  golden_v1.meta.json    seed, FSRS version, policy used for level 2, category counts
results/
  raw/                   raw model answers, one file per model and prompt: <model>__<prompt level>.jsonl
  scores_*.csv           scores per model, prompt and category (first 300 / 150 / 100 / 50 cases, and all)
  baselines.csv          floors (fixed 3-day interval, always "original") and the oracle
code/
  app/ scripts/          the code that generates the data, builds the prompts and scores the answers
```

## The two levels of ground truth

Each case has two ground-truth fields.

**Level 1, `truth_memory`.** The FSRS state computed on the history (`stability`, `difficulty`, `retrievability`) and the due
date of the next review (`due_at`). FSRS-6 with the 21 default weights of the `py-fsrs` package (version 6.3.2), desired
retention 0.9, no fuzzing. The LLM must answer with a due date; the score is the share of answers within 1 day of `due_at`
and the median absolute error in days.

**Level 2, `truth_decision`.** What a rule-based orchestrator decides to show next: `form` (`original` or `variant`),
`source` (`original`, `reuse` an existing variant, or `generate` a new one) and `kind` (type of variant). The rules are
provisional and written in `code/app/scheduling/policies.py`: show a variant only when the stability is at least 10 days and
the last rating was 3 or 4; reuse a variant not yet seen if one exists, otherwise generate one. The LLM receives the FSRS state and the rules and has to apply
them. This measures rule following, and **the "correct" decision is by construction the policy's own decision**, so it says
nothing about whether the policy is good.

## Case format

```json
{"case_id": 1, "category": "muito_hard",
 "reviews": [{"at": "2026-01-11T23:41:00Z", "rating": 1}, "..."],
 "now": "2026-02-26T20:44:00Z",
 "variants_available": 0, "variants_seen": 0,
 "truth_memory": {"stability": 20.58, "difficulty": 9.26, "retrievability": 0.94, "due_at": "2026-03-09T00:31:00Z", "scheduled_days": 21},
 "truth_decision": {"form": "original", "source": "original", "kind": null, "reason": "..."}}
```

Ratings follow FSRS: 1 Again, 2 Hard, 3 Good, 4 Easy. The `reason` text is in Portuguese.

## Categories (13, 300 cases)

new card (12), one review (20), only Good (36), mixed ratings (50), lapse (30), mostly Hard (20), mostly Easy (20),
same-day reviews (20), early reviews (20), late reviews (20), stability near the 10-day threshold (20), rating boundary (20),
variants available or all seen (12). Each case covers at most two years of study. The median stability is 16.6 days.
The correct level-2 decision is `original` in 154 cases, `variant/reuse` in 53 and `variant/generate` in 93, so no constant answer is right more than
half of the time.

## Prompts

Three prompt versions, frozen **before** any model was run and never tuned on the results (the text is in
`code/app/scheduling/llm_scheduler.py`; prompts are in Portuguese):

| Prompt | File suffix | Level | What it says |
|---|---|---|---|
| `sch-m1` | `memory-goal` | 1 | only the goal: review when recall probability is about 90% |
| `sch-m2` | `memory-fsrs` | 1 | the goal plus a description of the FSRS memory model (no formulas, no weights) |
| `sch-d1` | `decision` | 2 | the FSRS state and the policy rules with their thresholds |

The model must answer with one JSON object. An answer that is not valid JSON counts as invalid and as wrong.

## Results so far (single run per model, temperature 0 for local models)

Share of due dates within 1 day of FSRS (level 1) and share of fully correct decisions (level 2). Local models are
4-bit quantised and ran on all 300 cases. The hosted GPT agent ran on the first 50 cases (level 1) and the first 150 (level 2),
so it must be compared with its own floor, not with the 300-case rows.

| Model | Level 1, sch-m1 | Level 1, sch-m2 | Level 2, all fields |
|---|---|---|---|
| Floor (fixed 3 days / always `original`), 300 cases | 12.0% | 12.0% | 51.3% |
| Qwen3.5-9B | 34.0% | 37.7% | 55.3% |
| Ministral-3-14B | 16.0% | 34.3% | 70.0% |
| Ministral-3-8B | 10.0% | 35.7% | 59.0% |
| EuroLLM-9B | 24.3% | 21.0% | 17.7% |
| AMALIA-9B | 11.0% (24% invalid) | 14.3% | 51.3% |
| Gemma 3 12B | 6.0% | 5.3% | 59.3% |
| Floor on the GPT subsets (50 cases / 150 cases) | 10.0% | 10.0% | 50.0% |
| GPT 5.5 (hosted agent, 50 / 50 / 150 cases) | 36.0% | 20.0% | 100.0% |

Read these as a check that the method works, not as a ranking of models: one run each, no confidence intervals, prompts
that a small change could reorder, and a ground truth that is a formula (level 1) and a provisional policy (level 2), not a
student's memory. The hosted GPT agent is a remote service whose model version, temperature and system prompt are not
controlled by the authors; its answers were collected over several days and are not guaranteed to be reproducible. The
files named `iaedu-gpt__*` are its raw answers.

## Reproduce

Python 3.14 and `fsrs==6.3.2`. From the `code/` folder:

```bash
# regenerate the dataset (byte-identical to data/golden_v1.jsonl)
python -m scripts.make_golden --out ../regenerated

# score raw answers
python -m scripts.golden_eval --golden ../data/golden_v1.jsonl --raw "../results/raw/*.jsonl" --out scores.csv
python -m scripts.golden_eval --golden ../data/golden_v1.jsonl --raw "../results/raw/*.jsonl" --first 50 --out scores_first50.csv
```

To run **your own model**, build the prompt for each case and write one JSON line per case with the fields
`config, level, prompt_version, case_id, response, seconds, new_tokens` in `results/raw/<config>__<level>.jsonl`:

```python
import json
from scripts.golden_eval import load
from app.scheduling.llm_scheduler import build_prompt, PROMPT_VERSIONS

level = "memory-fsrs"                      # or "memory-goal", "decision"
with open(f"../results/raw/my-model__{level}.jsonl", "a", encoding="utf-8") as out:
    for case in load("../data/golden_v1.jsonl"):
        reply = my_model(build_prompt(case, level))      # your function; return the raw text
        out.write(json.dumps({"config": "my-model", "level": level, "prompt_version": PROMPT_VERSIONS[level],
                              "case_id": case.case_id, "response": reply, "seconds": None, "new_tokens": None},
                             ensure_ascii=False) + "\n")
```

Then run `golden_eval` as above.

## Limitations

- The histories are synthetic random draws and cover one card at a time, not real learners.
- Level 1 truth is the FSRS formula, which is itself a model of memory, not a measurement of it.
- Level 2 truth is the provisional policy of the project, so it measures consistency with that policy only.
- One run per model; no confidence intervals; the GPT results come from a different (smaller) sample than the local models.
- The cases and the prompts are in Portuguese.

## TODO (authors)

- Add a citation entry (`CITATION.cff`) and the dissertation reference when it is public.
