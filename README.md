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
  history/               history ablation of the local models: raw answers (raw/) and scores (history_ablation*.csv);
                         the two hosted models have their own folders (gpt/ and grok/), see below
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
4-bit quantised and ran on all 300 cases. The two hosted models, GPT 5.5 and Grok 4.3, ran on the first 150 cases in all
three prompts, so they must be compared with the floor on those 150 cases, not with the 300-case rows.

| Model | Level 1, sch-m1 | Level 1, sch-m2 | Level 2, all fields |
|---|---|---|---|
| Floor (fixed 3 days / always `original`), 300 cases | 12.0% | 12.0% | 51.3% |
| Qwen3.5-9B | 34.0% | 37.7% | 55.3% |
| Ministral-3-14B | 16.0% | 34.3% | 70.0% |
| Ministral-3-8B | 10.0% | 35.7% | 59.0% |
| EuroLLM-9B | 24.3% | 21.0% | 17.7% |
| AMALIA-9B | 11.0% (24% invalid) | 14.3% | 51.3% |
| Gemma 3 12B | 6.0% | 5.3% | 59.3% |
| Floor on the first 150 cases | 10.0% | 10.0% | 50.0% |
| GPT 5.5 (hosted agent, first 150 cases) | 39.3% | 26.7% | 100.0% |
| Grok 4.3 (xAI API, low reasoning effort, first 150 cases) | 31.3% | 25.3% | 100.0% |

Read these as a check that the method works, not as a ranking of models: one run each, no confidence intervals, prompts
that a small change could reorder, and a ground truth that is a formula (level 1) and a provisional policy (level 2), not a
student's memory. The hosted GPT agent is a remote service whose model version, temperature and system prompt are not
controlled by the authors; its answers were collected over several days and are not guaranteed to be reproducible. The
files named `iaedu-gpt__*` are its raw answers.

Grok 4.3 was called through the xAI API with reasoning effort `low`, temperature 0 and seed 42. It is also a remote
service, so a repeated run is not guaranteed to give the same answers. The files named `xai-grok-4.3-low__*` are its raw
answers.

## Reproduce

Python 3.14 and `fsrs==6.3.2`. From the `code/` folder:

```bash
# regenerate the dataset (byte-identical to data/golden_v1.jsonl)
python -m scripts.make_golden --out ../regenerated

# score raw answers
python -m scripts.golden_eval --golden ../data/golden_v1.jsonl --raw "../results/raw/*.jsonl" --out scores.csv
python -m scripts.golden_eval --golden ../data/golden_v1.jsonl --raw "../results/raw/*.jsonl" --first 50 --out scores_first50.csv   # also --first 100, 150, 300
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

## History ablation

A second experiment asks how much of the card's history a model needs. The scheduler and the 300 cases stay the same, and
only what the prompt shows of the card changes (six conditions):

| Condition | What the prompt shows of the card | Levels |
|---|---|---|
| `hfull` | the whole history, without the FSRS state (at level 1 this is the frozen `sch-m2`) | 1, 2 |
| `h1`, `h3`, `h5` | only the last 1, 3 or 5 reviews and the current instant; the prompt says the earlier ones are not available | 1 |
| `hstate` | the last review, the current instant and the FSRS memory state (stability, difficulty, retrievability), without the history | 1, 2 |
| `hstate+full` | the whole history and the FSRS state (at level 2 this is the frozen `sch-d1`) | 1, 2 |

At level 1 the starting point is `sch-m2`; at level 2 it is `sch-d1`. Build the prompt of a condition with
`build_prompt(case, level, condition="h3")` (no `condition` gives the frozen prompt). When a window covers the whole history
the prompt is identical to the frozen one, and `needs_request(case, level, condition)` is `False`: the existing answer in
`results/raw/` is reused and the request is not repeated (258, 181 and 84 new requests in `h1`, `h3` and `h5`).

Results of the six local models, all 300 cases, one run, temperature 0 (the two hosted models follow further down):

| | Ministral-3-14B | Qwen3.5-9B | Ministral-3-8B | Gemma 3 12B | EuroLLM-9B | AMALIA-9B |
|---|---|---|---|---|---|---|
| Level 1, within 1 day of FSRS: `h1` | 49.3% | 43.3% | 34.3% | 4.7% | 19.7% | 13.3% |
| `h3` | 36.7% | 38.0% | 30.7% | 6.0% | 18.7% | 11.3% |
| `h5` | 33.3% | 38.7% | 32.7% | 5.3% | 19.3% | 12.0% |
| `hfull` (frozen `sch-m2`) | 34.3% | 37.7% | 35.7% | 5.3% | 21.0% | 14.3% |
| `hstate` | 36.0% | 43.3% | 34.0% | 4.3% | 23.7% | 14.3% |
| `hstate+full` | 28.7% | 43.3% | 35.3% | 6.0% | 30.0% | 13.7% |
| Level 2, all fields correct: `hfull` (no state) | 71.0% | 52.0% | 62.0% | 51.3% | 17.7% | 51.3% |
| `hstate` | 69.3% | 64.0% | 57.0% | 62.3% | 17.7% | 52.3% |
| `hstate+full` (frozen `sch-d1`) | 70.0% | 55.3% | 59.0% | 59.3% | 17.7% | 51.3% |

Floors on the same cases: 12.0% (level 1) and 51.3% (level 2). Files: `results/history/raw/<model>__<level>__<condition>.jsonl`
(raw answers, one file per model, level and condition), `history_ablation.csv` (per model, level, condition and group of
number of reviews: 0-1, 2-3, 4-5, 6+), `history_ablation_pairs.csv` (paired differences between conditions with a 95%
bootstrap interval over the 300 cases), `history_ablation_bias.csv` (signed date error) and `history_ablation_categories.csv`
(level 2 by case category). To score them, from the `code/` folder:

```bash
python -m scripts.history_ablation --golden ../data/golden_v1.jsonl --raw ../results/raw --history ../results/history/raw --out ../results/history/history_ablation.csv
```

GPT 5.5 and Grok 4.3 ran level 2 only, on the first 150 cases, in the conditions `hfull` and `hstate` (`hstate+full` is their
frozen `sch-d1` answer, already in `results/raw/`):

| Level 2, all fields correct, first 150 cases | GPT 5.5 | Grok 4.3 |
|---|---|---|
| `hfull` (no state) | 93.3% | 90.0% |
| `hstate` | 100.0% | 100.0% |
| `hstate+full` (frozen `sch-d1`) | 100.0% | 100.0% |

The floor on these 150 cases is 50.0%. Their answers and scores are in `results/history/gpt/` and `results/history/grok/`,
apart from the local models, so that the command above still reproduces `history_ablation.csv` exactly. To score them, from
the `code/` folder:

```bash
python -m scripts.history_ablation --golden ../data/golden_v1.jsonl --raw ../results/raw --history ../results/history/gpt/raw --first 150 --out ../results/history/gpt/history_ablation_gpt.csv
python -m scripts.history_ablation --golden ../data/golden_v1.jsonl --raw ../results/raw --history ../results/history/grok/raw --first 150 --out ../results/history/grok/history_ablation_grok.csv
```

To run your own model, loop over the cases as in the previous section but call `build_prompt(case, level, condition=c)` and
skip the cases where `needs_request(case, level, c)` is `False`; write the answers to
`results/history/raw/my-model__<level>__<condition>.jsonl`. Caveats: six models, one run each and invented histories; the
intervals only capture the sampling of the 300 cases, not a repeated run or a reworded prompt; the sentence that tells the
model that earlier reviews are unavailable in the short windows is a design choice; per-category readings have 12 to 50 cases
and are exploratory. Gemma 3 is below the level-1 floor in every condition (its dates are about 18 days too late) and AMALIA-9B is at it, so their level-1 rows measure almost nothing; at level 2, EuroLLM-9B answers `variant` to every case in every condition and AMALIA-9B almost always `original`. The effect of the FSRS state differs between models.

## Generating more cases

`golden_v1` is frozen (300 cases, seed 20261114) and cannot be extended: a different seed or a different size changes
every case. To get more data, generate a **new, independent set** with its own name and seed. From the `code/` folder:

```bash
# a 600-case set: every category twice as large (about 30 seconds)
python -m scripts.make_golden --out ../data --name golden_v2 --seed 20261201 --scale 2

# or a second set of 300 cases, e.g. to check that results hold on cases the models have not seen
python -m scripts.make_golden --out ../data --name golden_v1b --seed 20261202
```

| Option | Default | Meaning |
|---|---|---|
| `--name` | `golden_v1` | name of the set; writes `<name>.jsonl` and `<name>.meta.json` |
| `--seed` | `20261114` | random seed; the same seed, scale and code always give the same file |
| `--scale` | `1` | multiplies the number of cases of every category (`300 x scale` cases) |
| `--out` | `data/golden` | output folder |
| `--force` | off | allow changing an existing file whose content would differ |

The script refuses to overwrite an existing file with different content, so `golden_v1` cannot be changed by accident.
Two things to keep in mind:

- **Case ids restart at 1 in every set**, so the raw answers of each set must live in their own folder (for example
  `results_v2/raw/`), and each set is scored on its own:
  `python -m scripts.golden_eval --golden ../data/golden_v2.jsonl --raw "../results_v2/raw/*.jsonl" --out ../results_v2/scores.csv`.
  Never mix answers from different sets in the same `<model>__<prompt>.jsonl` file.
- **Cost grows with the number of cases**: every case is one request per prompt and per model, so a 600-case set needs
  twice the time and the hosted-model requests of `golden_v1`. Results on different sets are not directly comparable.

## Limitations

- The histories are synthetic random draws and cover one card at a time, not real learners.
- Level 1 truth is the FSRS formula, which is itself a model of memory, not a measurement of it.
- Level 2 truth is the provisional policy of the project, so it measures consistency with that policy only.
- One run per model; no confidence intervals in the main tables (the history ablation reports them for differences between conditions); the GPT and Grok results come from a different (smaller) sample than the local models.
- The cases and the prompts are in Portuguese.
