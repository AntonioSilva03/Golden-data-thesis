"""Pontua a ablação do histórico (T1) sobre os dados golden, por condição e por número de revisões do cartão.

Cada condição muda só quanto histórico, e se o estado do FSRS, entra no pedido (app/scheduling/llm_scheduler.py):
h1, h3, h5 (as últimas 1, 3 ou 5 revisões), hfull (o histórico inteiro, o pedido congelado dos níveis de memória), hstate (o estado
do FSRS e a última revisão, sem o histórico) e hstate+full (o estado e o histórico inteiro, o pedido congelado do nível 2).

Entradas: as respostas em bruto de base (results/golden/raw/<config>__<nível>.jsonl) e as das condições
(results/golden/history/raw/<config>__<nível>__<condição>.jsonl, de scripts.golden_llm --conditions). Nos casos em que o pedido
da condição é igual ao congelado (uma janela que cobre o histórico todo) usa-se a resposta de base, e só nos outros a da condição;
a coluna n_novos diz quantos casos têm de facto um pedido diferente. Todas as condições de um modelo e nível comparam-se sobre os
mesmos casos (os que têm resposta em todas), e há linhas de piso (revisão sempre 3 dias depois; mostrar sempre o original).

Grava, com --out, um CSV por modelo, nível, condição e grupo de revisões (sem texto de questões) e, ao lado dele, três CSV
(<nome>_pairs.csv, <nome>_bias.csv e <nome>_categories.csv): as diferenças emparelhadas entre condições, com o intervalo de
confiança a 95% por bootstrap (reamostragem dos casos, semente fixa), o enviesamento da data (previsto menos verdadeiro,
em dias) e a decisão certa por categoria de caso.

Uso: python -m scripts.history_ablation [--raw results/golden/raw] [--history results/golden/history/raw]
                                        [--out results/golden/history/history_ablation.csv] [--first 150]
"""

import argparse
import csv
import json
import random
from pathlib import Path
from statistics import mean, median

from app.scheduling.golden import (
    GoldenCase, _parse, always_original_answer, fixed_interval_answer, score_decision, score_memory, summarize_decision,
    summarize_memory,
)
from app.scheduling.llm_scheduler import BASELINE_CONDITION, needs_request, parse_answer
from scripts.golden_eval import load

BUCKETS = (("0-1", 0, 1), ("2-3", 2, 3), ("4-5", 4, 5), ("6+", 6, 10**6))
ORDER = {  # da menos para a mais informação
    "memory-fsrs": ["h1", "h3", "h5", "hfull", "hstate", "hstate+full"],
    "memory-goal": ["h1", "h3", "h5", "hfull", "hstate", "hstate+full"],
    "decision": ["hfull", "hstate", "hstate+full"],
}
# Pares (A, B) comparados: a diferença A - B na métrica principal (datas a menos de 1 dia; decisões todas certas).
PAIRS = {
    "memory-fsrs": [("h1", "hfull"), ("h3", "hfull"), ("h5", "hfull"), ("hstate", "hfull"), ("hstate+full", "hfull"),
                    ("hstate+full", "hstate")],
    "memory-goal": [("h1", "hfull"), ("h3", "hfull"), ("h5", "hfull"), ("hstate", "hfull"), ("hstate+full", "hfull"),
                    ("hstate+full", "hstate")],
    "decision": [("hfull", "hstate+full"), ("hstate", "hstate+full"), ("hstate", "hfull")],
}
RESAMPLES, BOOTSTRAP_SEED = 2000, 1
PAIR_COLUMNS = ["config", "level", "a", "b", "n", "diff_pp", "ci95_low_pp", "ci95_high_pp", "only_a", "only_b"]
BIAS_COLUMNS = ["config", "level", "condition", "n", "bias_median_days", "over_1_day", "under_1_day", "near_stability"]
CATEGORY_COLUMNS = ["config", "level", "category", "n", "condition", "all_correct"]
COLUMNS = ["config", "level", "condition", "bucket", "n", "n_new", "within_1_day", "due_error_days_median", "all_correct",
           "invalid", "seconds_mean_new"]


def read_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def discover(history_dir: Path) -> dict[tuple[str, str], dict[str, Path]]:
    """{(configuração, nível): {condição: ficheiro}} a partir dos nomes <config>__<nível>__<condição>.jsonl."""
    found: dict[tuple[str, str], dict[str, Path]] = {}
    for path in sorted(history_dir.glob("*__*__*.jsonl")):
        if path.stat().st_size == 0:
            continue  # ficheiro criado por uma corrida que parou antes do primeiro pedido
        config, level, condition = path.stem.split("__")
        found.setdefault((config, level), {})[condition] = path
    return found


def answers_by_condition(cases, config: str, level: str, base_path: Path, condition_paths: dict[str, Path]):
    """Respostas lidas por condição: {condição: {case_id: (resposta lida, segundos, pedido novo?)}}."""
    base = {r["case_id"]: (parse_answer(level, r["response"]), r["seconds"]) for r in read_records(base_path)}
    result = {}
    for condition in ORDER[level]:
        if condition == BASELINE_CONDITION[level]:
            result[condition] = {cid: (a, s, False) for cid, (a, s) in base.items()}
            continue
        if condition not in condition_paths:
            continue
        own = {r["case_id"]: (parse_answer(level, r["response"]), r["seconds"]) for r in read_records(condition_paths[condition])}
        answers = {}
        for case in cases:
            if needs_request(case, level, condition):
                if case.case_id in own:
                    answers[case.case_id] = (*own[case.case_id], True)
            elif case.case_id in base:
                answers[case.case_id] = (*base[case.case_id], False)
        result[condition] = answers
    return result


def metrics(level: str, chosen: list[GoldenCase], answer) -> dict:
    if level == "decision":
        d = summarize_decision([score_decision(c, answer(c)) for c in chosen])
        return {"all_correct": d["all"], "invalid": d["invalid_rate"]}
    m = summarize_memory([score_memory(c, answer(c)) for c in chosen])
    return {"within_1_day": m["within_1_day_rate"], "due_error_days_median": m["due_error_days_median"],
            "invalid": m["invalid_rate"]}


def score_level(cases: list[GoldenCase], config: str, level: str, answers: dict[str, dict]) -> list[dict]:
    """Linhas (condição × grupo de revisões) sobre os casos que têm resposta em todas as condições."""
    common = set.intersection(*(set(a) for a in answers.values())) if answers else set()
    chosen = [c for c in cases if c.case_id in common]
    rows = []
    groups = [("todas", chosen)] + [(name, [c for c in chosen if low <= len(c.reviews) <= high]) for name, low, high in BUCKETS]
    floor = (lambda c: always_original_answer()) if level == "decision" else (lambda c: fixed_interval_answer(c, 3))
    for bucket, group in groups:
        if not group:
            continue
        for condition, answered in answers.items():
            new = [c for c in group if answered[c.case_id][2]]
            row = {"config": config, "level": level, "condition": condition, "bucket": bucket, "n": len(group), "n_new": len(new),
                   "seconds_mean_new": mean(answered[c.case_id][1] for c in new) if new else None}
            rows.append({**row, **metrics(level, group, lambda c, a=answered: a[c.case_id][0])})
        rows.append({"config": config, "level": level, "condition": "piso", "bucket": bucket, "n": len(group), "n_new": 0,
                     **metrics(level, group, floor)})
    return rows


def _hits(level: str, case: GoldenCase, answer) -> int:
    if level == "decision":
        return int(score_decision(case, answer)["all"])
    return int(score_memory(case, answer)["within_1_day"])


def common_cases(cases: list[GoldenCase], answers: dict[str, dict]) -> list[GoldenCase]:
    common = set.intersection(*(set(a) for a in answers.values())) if answers else set()
    return [c for c in cases if c.case_id in common]


def paired_differences(cases: list[GoldenCase], config: str, level: str, answers: dict[str, dict]) -> list[dict]:
    """A diferença A - B (em pontos percentuais) emparelhada por caso, com o intervalo de confiança a 95% por bootstrap.
    only_a e only_b são os casos em que só A, ou só B, acerta."""
    chosen = common_cases(cases, answers)
    rng = random.Random(BOOTSTRAP_SEED)
    rows = []
    for a, b in PAIRS[level]:
        if a not in answers or b not in answers or not chosen:
            continue
        diffs = [_hits(level, c, answers[a][c.case_id][0]) - _hits(level, c, answers[b][c.case_id][0]) for c in chosen]
        means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(RESAMPLES))
        rows.append({"config": config, "level": level, "a": a, "b": b, "n": len(diffs),
                     "diff_pp": sum(diffs) / len(diffs) * 100, "ci95_low_pp": means[int(0.025 * RESAMPLES)] * 100,
                     "ci95_high_pp": means[int(0.975 * RESAMPLES) - 1] * 100,
                     "only_a": sum(d == 1 for d in diffs), "only_b": sum(d == -1 for d in diffs)})
    return rows


def date_bias(cases: list[GoldenCase], config: str, level: str, answers: dict[str, dict]) -> list[dict]:
    """Enviesamento da data (só nível 1, cartões com revisões): data prevista menos data verdadeira, em dias.
    Positivo = o modelo marca a revisão tarde demais. over_1_day e under_1_day contam os casos a mais de 1 dia de cada lado.
    near_stability conta os casos em que o intervalo previsto (da última revisão à data) fica a menos de meio dia da
    estabilidade do FSRS, que com a retenção de 90% é o intervalo que o FSRS marca."""
    if level == "decision":
        return []
    chosen = [c for c in common_cases(cases, answers) if c.reviews]
    rows = []
    for condition, answered in answers.items():
        gaps, near = [], 0
        for c in chosen:
            try:
                due = _parse(str(answered[c.case_id][0]["due_at"]))
            except (TypeError, KeyError, ValueError):
                continue  # resposta ilegível: sem data, fica fora do enviesamento (conta nas inválidas)
            gaps.append((due - _parse(c.memory["due_at"])).total_seconds() / 86400)
            near += abs((due - c.reviews[-1].at).total_seconds() / 86400 - c.memory["stability"]) <= 0.5
        if gaps:
            rows.append({"config": config, "level": level, "condition": condition, "n": len(gaps),
                         "bias_median_days": median(gaps), "over_1_day": sum(g > 1 for g in gaps),
                         "under_1_day": sum(g < -1 for g in gaps), "near_stability": near})
    return rows


def by_category(cases: list[GoldenCase], config: str, level: str, answers: dict[str, dict]) -> list[dict]:
    """Decisões todas certas por categoria de caso (só o nível 2; poucos casos por categoria: leitura exploratória)."""
    if level != "decision":
        return []
    chosen = common_cases(cases, answers)
    rows = []
    for category in sorted({c.category for c in chosen}):
        group = [c for c in chosen if c.category == category]
        for condition, answered in answers.items():
            rows.append({"config": config, "level": level, "category": category, "n": len(group), "condition": condition,
                         "all_correct": sum(_hits(level, c, answered[c.case_id][0]) for c in group) / len(group)})
    return rows


def show_extra(pairs: list[dict], bias: list[dict]) -> None:
    for config, level in sorted({(r["config"], r["level"]) for r in pairs}):
        print(f"\n{config} / {level}: diferenças emparelhadas (pontos percentuais, IC 95% por bootstrap)")
        for r in (r for r in pairs if r["config"] == config and r["level"] == level):
            print(f"  {r['a']:12s} - {r['b']:12s} {r['diff_pp']:+6.1f}  [{r['ci95_low_pp']:+6.1f}, {r['ci95_high_pp']:+6.1f}]"
                  f"   só A acerta {r['only_a']}, só B acerta {r['only_b']}")
    for config, level in sorted({(r["config"], r["level"]) for r in bias}):
        print(f"\n{config} / {level}: enviesamento da data (mediana de previsto menos verdadeiro, dias; + = tarde demais)")
        for r in (r for r in bias if r["config"] == config and r["level"] == level):
            print(f"  {r['condition']:12s} {r['bias_median_days']:+6.2f}   tarde (>1 d): {r['over_1_day']:3d}   cedo (>1 d): {r['under_1_day']:3d}"
                  f"   perto da estabilidade (±0,5 d): {r['near_stability']:3d}")


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(rows)


def show(rows: list[dict]) -> None:
    """Imprime, por modelo e nível, a métrica principal por condição e grupo de revisões."""
    keys = sorted({(r["config"], r["level"]) for r in rows})
    for config, level in keys:
        mine = [r for r in rows if r["config"] == config and r["level"] == level]
        main = "all_correct" if level == "decision" else "within_1_day"
        total = next((r["n"] for r in mine if r["bucket"] == "todas"), 0)
        print(f"\n{config} / {level}   ({'decisões certas' if level == 'decision' else 'datas a menos de 1 dia'}; {total} casos comuns)")
        print(f"  {'condição':12s} {'novos':>6s} {'todas':>7s} " + " ".join(f"{name:>6s}" for name, _, _ in BUCKETS)
              + ("" if level == "decision" else f" {'erro med.':>9s}") + f" {'inválidas':>9s}")
        for condition in [*ORDER[level], "piso"]:
            line = {r["bucket"]: r for r in mine if r["condition"] == condition}
            if "todas" not in line:
                continue
            cells = " ".join(f"{line[name][main] * 100:5.1f}%" if name in line else f"{'-':>6s}" for name, _, _ in BUCKETS)
            median = None if level == "decision" else line["todas"]["due_error_days_median"]
            err = "" if level == "decision" else (f" {median:9.1f}" if median is not None else f" {'-':>9s}")
            print(f"  {condition:12s} {line['todas']['n_new']:6d} {line['todas'][main] * 100:6.1f}% {cells}{err} "
                  f"{line['todas']['invalid'] * 100:8.1f}%")
        sizes = {r["bucket"]: r["n"] for r in mine if r["condition"] == ORDER[level][0] or r["condition"] == "piso"}
        print("  casos por grupo:", ", ".join(f"{name} = {sizes.get(name, 0)}" for name, _, _ in BUCKETS))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--golden", default="data/golden/golden_v1.jsonl")
    parser.add_argument("--raw", default="results/golden/raw", help="pasta das respostas de base")
    parser.add_argument("--history", default="results/golden/history/raw", help="pasta das respostas das condições")
    parser.add_argument("--out", default=None)
    parser.add_argument("--first", type=int, default=None, help="pontuar só os N primeiros casos do ficheiro golden")
    args = parser.parse_args()
    cases = load(args.golden)[: args.first]
    rows, pairs, bias, categories = [], [], [], []
    for (config, level), condition_paths in discover(Path(args.history)).items():
        base_path = Path(args.raw) / f"{config}__{level}.jsonl"
        if not base_path.exists():
            print(f"sem respostas de base para {config} / {level} ({base_path}); salta")
            continue
        answers = answers_by_condition(cases, config, level, base_path, condition_paths)
        rows += score_level(cases, config, level, answers)
        pairs += paired_differences(cases, config, level, answers)
        bias += date_bias(cases, config, level, answers)
        categories += by_category(cases, config, level, answers)
    if not rows:
        print("não há respostas de condições para pontuar")
        return
    show(rows)
    show_extra(pairs, bias)
    if args.out:
        out = Path(args.out)
        write_csv(out, COLUMNS, rows)
        extra = [("pairs", PAIR_COLUMNS, pairs), ("bias", BIAS_COLUMNS, bias), ("categories", CATEGORY_COLUMNS, categories)]
        for name, columns, content in extra:
            write_csv(out.with_name(f"{out.stem}_{name}{out.suffix}"), columns, content)
        print("\ngravado:", out, "e", ", ".join(f"{out.stem}_{name}{out.suffix}" for name, _, _ in extra))


if __name__ == "__main__":
    main()
