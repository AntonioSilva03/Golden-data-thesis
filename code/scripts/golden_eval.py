"""Pontua configurações de agendamento sobre os dados golden (data/golden/golden_v1.jsonl).

Sem argumentos: as respostas de referência, o oráculo (teto, 100%) e dois pisos sem modelo (revisão a intervalo fixo no
nível 1; mostrar sempre o original no nível 2). Com --raw: as respostas em bruto de agendadores LLM gravadas por
scripts.golden_llm (um ficheiro por configuração e nível), pontuadas da mesma forma, só nos casos que o ficheiro tem.
Grava, com --out, um CSV por configuração, nível e categoria (sem texto de questões).

Uso: python -m scripts.golden_eval [--raw results/golden/raw/*.jsonl] [--golden data/golden/golden_v1.jsonl]
                                   [--out results/golden/baselines.csv] [--first 50]
"""

import argparse
import csv
import glob
import json
from pathlib import Path
from statistics import mean

from app.scheduling.golden import (
    GoldenCase, always_original_answer, fixed_interval_answer, oracle_answer, score_decision, score_memory,
    summarize_decision, summarize_memory,
)
from app.scheduling.llm_scheduler import parse_answer

COLUMNS = ["config", "level", "category", "n", "level1_within_1_day", "level1_due_error_days_median", "level1_invalid",
           "level2_form", "level2_source", "level2_kind", "level2_all", "level2_invalid", "seconds_mean"]


def load(path: str) -> list[GoldenCase]:
    return [GoldenCase.from_json(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _categories(cases: list[GoldenCase]):
    for category in [None] + sorted({c.category for c in cases}):
        yield category, [c for c in cases if category in (None, c.category)]


def _level1(name: str, level: str, category, chosen, answer, seconds=None) -> dict:
    m = summarize_memory([score_memory(c, answer(c)) for c in chosen])
    return {"config": name, "level": level, "category": category or "todas", "n": m["n"],
            "level1_within_1_day": m["within_1_day_rate"], "level1_due_error_days_median": m["due_error_days_median"],
            "level1_invalid": m["invalid_rate"], "seconds_mean": seconds}


def _level2(name: str, level: str, category, chosen, answer, seconds=None) -> dict:
    d = summarize_decision([score_decision(c, answer(c)) for c in chosen])
    return {"config": name, "level": level, "category": category or "todas", "n": d["n"], "level2_form": d["form"],
            "level2_source": d["source"], "level2_kind": d["kind"], "level2_all": d["all"],
            "level2_invalid": d["invalid_rate"], "seconds_mean": seconds}


def reference_rows(cases: list[GoldenCase]) -> list[dict]:
    rows = []
    for name, memory_answer, decision_answer in (
        ("oraculo", lambda c: oracle_answer(c)[0], lambda c: oracle_answer(c)[1]),
        ("piso_fixo_3_dias_e_sempre_original", lambda c: fixed_interval_answer(c, 3), lambda c: always_original_answer()),
    ):
        for category, chosen in _categories(cases):
            rows.append({**_level1(name, "ambos", category, chosen, memory_answer),
                         **{k: v for k, v in _level2(name, "ambos", category, chosen, decision_answer).items()
                            if k.startswith("level2")}})
    return rows


def raw_rows(path: Path, cases: list[GoldenCase]) -> list[dict]:
    """Pontua um ficheiro em bruto. Uma resposta ilegível conta como inválida (None)."""
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        return []
    config, level = records[0]["config"], records[0]["level"]
    answers = {r["case_id"]: parse_answer(level, r["response"]) for r in records}
    seconds = {r["case_id"]: r["seconds"] for r in records}
    ran = [c for c in cases if c.case_id in answers]
    rows = []
    for category, chosen in _categories(ran):
        mean_seconds = mean(seconds[c.case_id] for c in chosen)
        score = _level2 if level == "decision" else _level1
        rows.append(score(config, level, category, chosen, lambda c: answers[c.case_id], mean_seconds))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--golden", default="data/golden/golden_v1.jsonl")
    parser.add_argument("--raw", nargs="*", default=[], help="ficheiros em bruto de scripts.golden_llm")
    parser.add_argument("--out", default=None)
    parser.add_argument("--first", type=int, default=None,
                        help="pontuar só os N primeiros casos do ficheiro golden (os mesmos que --limit N do golden_llm), "
                             "para comparar configurações com amostras diferentes no mesmo conjunto de casos")
    args = parser.parse_args()
    cases = load(args.golden)[: args.first]
    paths = sorted({Path(match) for pattern in args.raw for match in (glob.glob(pattern) or [pattern])})  # o PowerShell não expande o *
    rows = reference_rows(cases) + [row for path in paths for row in raw_rows(path, cases)]
    for row in rows:
        if row["category"] == "todas":
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if v is not None})
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS, restval="")
            writer.writeheader()
            writer.writerows(rows)
        print("gravado:", out)


if __name__ == "__main__":
    main()
