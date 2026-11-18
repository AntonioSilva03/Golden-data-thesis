"""Dados golden do agendamento: históricos de revisões inventados e a resposta certa calculada sobre eles.

Um caso é o histórico de UM cartão (data e nota de cada revisão), o instante em que se pergunta e quantas variantes
existem. Não há texto de questões, por isso o conjunto pode ser publicado. A resposta certa não se inventa: sai de
correr o FSRS (nível 1: estado de memória e data da próxima revisão) e a política do orquestrador (nível 2: forma,
origem e tipo da próxima aparição) sobre o histórico. Os parâmetros do FSRS são os 21 pesos por defeito.

Serve para medir se uma configuração com um modelo de linguagem reproduz o que a fórmula ou a política fariam
(teste de reprodução). Não diz se a política é boa nem qual configuração ensina melhor: isso mede-se na simulação.
"""

import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from statistics import mean, median

from app.fsrs_engine.scheduler import MemoryState, build_scheduler, current_retrievability, review
from app.scheduling.models import Review
from app.scheduling.policies import FsrsOrchestrator, OrchestratorConfig
from app.scheduling.replay import build_view

GOLDEN_SEED = 20261114
EPOCH = datetime(2026, 1, 5, tzinfo=timezone.utc)
POLICY = OrchestratorConfig()  # limiares provisórios da C2 (estabilidade mínima 10 dias; variante depois de nota 3 ou 4)

# Quantos casos de cada categoria (300 no total).
CATEGORY_COUNTS = {
    "novo": 12, "uma_revisao": 20, "so_good": 36, "misto": 50, "lapso": 30, "muito_hard": 20, "muito_easy": 20,
    "mesmo_dia": 20, "revisao_cedo": 20, "revisao_tarde": 20, "fronteira_estabilidade": 20, "fronteira_nota": 20,
    "variantes": 12,
}

MAX_SPAN_DAYS = 730  # um caso cobre no máximo dois anos letivos: com notas altas a estabilidade passa de anos em 5 revisões

GAPS = {"on_time": 0.55, "early": 0.15, "late": 0.20, "same_day": 0.10}


@dataclass(frozen=True)
class GoldenCase:
    case_id: int
    category: str
    reviews: tuple[Review, ...]
    now: datetime  # instante em que se pede a decisão (depois da última revisão)
    variants_available: int
    variants_seen: int
    memory: dict  # nível 1: stability, difficulty, retrievability (em `now`), due_at, scheduled_days
    decision: dict  # nível 2: form, source, kind, reason

    def to_json(self) -> str:
        return json.dumps({
            "case_id": self.case_id, "category": self.category,
            "reviews": [{"at": _iso(r.at), "rating": r.rating} for r in self.reviews], "now": _iso(self.now),
            "variants_available": self.variants_available, "variants_seen": self.variants_seen,
            "truth_memory": self.memory, "truth_decision": self.decision,
        }, ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> "GoldenCase":
        d = json.loads(line)
        return cls(
            d["case_id"], d["category"], tuple(Review(_parse(r["at"]), r["rating"]) for r in d["reviews"]),
            _parse(d["now"]), d["variants_available"], d["variants_seen"], d["truth_memory"], d["truth_decision"],
        )


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def compute_truth(
    reviews: tuple[Review, ...] | list[Review], now: datetime, variants_available: int, variants_seen: int
) -> tuple[dict, dict]:
    """Resposta certa dos dois níveis, calculada pelo FSRS e pelo orquestrador (a única fonte da verdade)."""
    view = build_view(1, list(reviews), variants_available=variants_available, variants_seen=variants_seen)
    memory = view.memory
    if memory.stability is None:
        truth_memory = {"stability": None, "difficulty": None, "retrievability": None, "due_at": _iso(now),
                        "scheduled_days": None}
    else:
        truth_memory = {
            "stability": memory.stability, "difficulty": memory.difficulty,
            "retrievability": current_retrievability(memory, now), "due_at": _iso(memory.next_review_at),
            "scheduled_days": memory.scheduled_days,
        }
    decision = FsrsOrchestrator(POLICY).decide(view, now)
    return truth_memory, {"form": decision.plan.form, "source": decision.plan.source, "kind": decision.plan.kind,
                          "reason": decision.reason}


# ---------------------------------------------------------------- geração dos históricos


def _minute(value: datetime) -> datetime:
    return value.replace(second=0, microsecond=0)


def _next_time(rng: random.Random, last: datetime, due: datetime, gap: str) -> datetime:
    interval = due - last
    if gap == "early":
        at = last + interval * rng.uniform(0.3, 0.8)
    elif gap == "late":
        at = last + interval * rng.uniform(1.3, 4.0)
    elif gap == "same_day":
        at = last + timedelta(hours=rng.uniform(1, 6))
    else:
        at = due + timedelta(hours=rng.uniform(-6, 12))
    return _minute(max(at, last + timedelta(hours=1)))


def _pick(rng: random.Random, weights: dict) -> object:
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def _walk(rng: random.Random, ratings: list[int], gaps: list[str], now_gap: str):
    """Executa as revisões no FSRS e devolve (revisões, `now`) com os intervalos pedidos."""
    scheduler = build_scheduler(enable_fuzzing=False)
    at = _minute(EPOCH + timedelta(days=rng.uniform(0, 30), hours=rng.uniform(7, 21)))
    memory, reviews = MemoryState(), []
    for index, rating in enumerate(ratings):
        reviews.append(Review(at, rating))
        memory = review(memory, rating, at, scheduler)
        if index < len(gaps):
            at = _next_time(rng, at, memory.next_review_at, gaps[index])
    now = _next_time(rng, reviews[-1].at, memory.next_review_at, now_gap) if reviews else at
    return tuple(reviews), now


def _ratings(rng: random.Random, count: int, weights: dict) -> list[int]:
    return [_pick(rng, weights) for _ in range(count)]


MIXED = {1: 0.12, 2: 0.18, 3: 0.55, 4: 0.15}


def _spec(rng: random.Random, category: str, index: int) -> tuple[list[int], list[str], str]:
    """Notas, tipo de intervalo entre revisões e tipo do intervalo até `now` de um caso da categoria."""
    count = rng.randint(2, 12)
    gaps = [_pick(rng, GAPS) for _ in range(12)]
    now_gap = _pick(rng, {"on_time": 0.5, "early": 0.2, "late": 0.3})
    if category == "novo":
        return [], [], "on_time"
    if category == "uma_revisao":
        return [index % 4 + 1], [], now_gap
    if category == "so_good":
        return [3] * count, gaps, now_gap
    if category == "misto":
        return _ratings(rng, rng.randint(1, 12), MIXED), gaps, now_gap
    if category == "lapso":
        ratings = [3] * rng.randint(2, 5) + [1] + _ratings(rng, rng.randint(1, 4), {2: 0.4, 3: 0.6})
        return ratings, gaps, now_gap
    if category == "muito_hard":
        return _ratings(rng, rng.randint(3, 10), {2: 0.6, 3: 0.3, 1: 0.1}), gaps, now_gap
    if category == "muito_easy":
        return _ratings(rng, rng.randint(3, 10), {4: 0.6, 3: 0.35, 2: 0.05}), gaps, now_gap
    if category == "mesmo_dia":
        return _ratings(rng, rng.randint(2, 6), MIXED), ["same_day"] * 12, rng.choice(["same_day", "on_time"])
    if category == "revisao_cedo":
        return _ratings(rng, rng.randint(3, 8), {3: 0.7, 4: 0.2, 2: 0.1}), ["early"] * 12, "early"
    if category == "revisao_tarde":
        return _ratings(rng, rng.randint(3, 8), {3: 0.6, 4: 0.1, 2: 0.2, 1: 0.1}), ["late"] * 12, "late"
    if category == "fronteira_estabilidade":
        # com notas altas a estabilidade passa os 10 dias em duas ou três revisões; por isso históricos curtos
        ratings = _ratings(rng, rng.randint(2, 6), {1: 0.1, 2: 0.35, 3: 0.5, 4: 0.05})
        return ratings[:-1] + [rng.choice([3, 4])], ["on_time"] * 12, now_gap
    if category == "fronteira_nota":
        ratings = _ratings(rng, rng.randint(2, 5), {2: 0.3, 3: 0.6, 4: 0.1})
        return ratings[:-1] + [2 + index % 2], ["on_time"] * 12, now_gap
    if category == "variantes":
        return _ratings(rng, rng.randint(4, 9), {3: 0.7, 4: 0.3}), ["on_time"] * 12, "on_time"
    raise ValueError(category)


def _variants(rng: random.Random, category: str, index: int) -> tuple[int, int]:
    if category == "novo":
        return 0, 0
    if category == "variantes":  # metade com variantes por ver, metade com todas vistas
        available = rng.randint(1, 3)
        return available, (available if index % 2 else rng.randint(0, available - 1))
    available = rng.choice([0, 0, 1, 2, 3])
    return available, rng.randint(0, available)


def _accept(category: str, truth_memory: dict, ratings: list[int], reviews: tuple[Review, ...], now: datetime) -> bool:
    if reviews and (now - reviews[0].at).days > MAX_SPAN_DAYS:
        return False
    stability = truth_memory["stability"]
    if category == "fronteira_estabilidade":  # a estabilidade perto do limiar da política, com nota 3 ou 4
        return stability is not None and 8.0 <= stability <= 12.0 and ratings[-1] in (3, 4)
    if category == "fronteira_nota":  # acima do limiar: só a nota (2 ou 3) decide entre original e variante
        return stability is not None and 10.0 <= stability <= 60.0
    if category == "variantes":  # cartão consolidado, para o que decide ser a existência de variantes por ver
        return stability is not None and stability >= 10.0
    return True


def generate_cases(seed: int = GOLDEN_SEED, counts: dict[str, int] | None = None) -> list[GoldenCase]:
    """Gera os casos de forma determinística (mesma semente, mesmos casos) e embaralha a ordem."""
    rng = random.Random(seed)
    counts = counts or CATEGORY_COUNTS
    cases: list[GoldenCase] = []
    for category, total in counts.items():
        for index in range(total):
            for _ in range(5000):
                ratings, gaps, now_gap = _spec(rng, category, index)
                reviews, now = _walk(rng, ratings, gaps, now_gap)
                available, seen = _variants(rng, category, index)
                memory, decision = compute_truth(reviews, now, available, seen)
                if _accept(category, memory, ratings, reviews, now):
                    cases.append(GoldenCase(0, category, reviews, now, available, seen, memory, decision))
                    break
            else:
                raise RuntimeError(f"não foi possível gerar um caso de {category}")
    rng.shuffle(cases)
    return [GoldenCase(i + 1, c.category, c.reviews, c.now, c.variants_available, c.variants_seen, c.memory, c.decision)
            for i, c in enumerate(cases)]


# ---------------------------------------------------------------- pontuação


def score_memory(case: GoldenCase, answer: dict | None) -> dict:
    """Nível 1. `answer` tem due_at (obrigatório) e, se o cartão já foi revisto, stability, difficulty e retrievability."""
    truth = case.memory
    result = {"valid": False, "due_error_days": None, "within_1_day": False, "stability_rel_error": None,
              "difficulty_abs_error": None, "retrievability_abs_error": None}
    try:
        due = _parse(str(answer["due_at"]))
    except (TypeError, KeyError, ValueError):
        return result
    result["valid"] = True
    result["due_error_days"] = abs((due - _parse(truth["due_at"])).total_seconds()) / 86400
    result["within_1_day"] = result["due_error_days"] <= 1.0
    if truth["stability"] is not None:
        for name, key, relative in (("stability_rel_error", "stability", True), ("difficulty_abs_error", "difficulty", False),
                                    ("retrievability_abs_error", "retrievability", False)):
            try:
                value = float(answer[key])
            except (TypeError, KeyError, ValueError):
                continue
            error = abs(value - truth[key])
            result[name] = error / truth[key] if relative else error
    return result


def score_decision(case: GoldenCase, answer: dict | None) -> dict:
    """Nível 2. `answer` tem form, source e kind; a decisão certa é a do orquestrador sobre o mesmo histórico."""
    truth = case.decision
    result = {"valid": False, "form": False, "source": False, "kind": False, "all": False}
    if not isinstance(answer, dict) or answer.get("form") not in ("original", "variant"):
        return result
    result["valid"] = True
    result["form"] = answer["form"] == truth["form"]
    result["source"] = answer.get("source") == truth["source"]
    result["kind"] = answer.get("kind") == truth["kind"]
    result["all"] = result["form"] and result["source"] and result["kind"]
    return result


def summarize_memory(scores: list[dict]) -> dict:
    valid = [s for s in scores if s["valid"]]
    errors = [s["due_error_days"] for s in valid]
    return {
        "n": len(scores), "invalid_rate": 1 - len(valid) / len(scores) if scores else None,
        "due_error_days_mean": mean(errors) if errors else None, "due_error_days_median": median(errors) if errors else None,
        "within_1_day_rate": sum(s["within_1_day"] for s in scores) / len(scores) if scores else None,
    }


def summarize_decision(scores: list[dict]) -> dict:
    total = len(scores)
    return {"n": total, "invalid_rate": sum(not s["valid"] for s in scores) / total if total else None,
            **{key: sum(s[key] for s in scores) / total if total else None for key in ("form", "source", "kind", "all")}}


# ---------------------------------------------------------------- respostas de referência (tetos e pisos)


def oracle_answer(case: GoldenCase) -> tuple[dict, dict]:
    """Resposta perfeita: a própria verdade (teto de 100%; confirma que a pontuação e os dados são coerentes)."""
    memory = {"due_at": case.memory["due_at"], "stability": case.memory["stability"],
              "difficulty": case.memory["difficulty"], "retrievability": case.memory["retrievability"]}
    return memory, {k: case.decision[k] for k in ("form", "source", "kind")}


def fixed_interval_answer(case: GoldenCase, days: float) -> dict:
    """Piso do nível 1: marca sempre a revisão `days` dias depois da última (ou do `now`, se o cartão é novo)."""
    base = case.reviews[-1].at if case.reviews else case.now
    return {"due_at": _iso(base + timedelta(days=days))}


def always_original_answer() -> dict:
    """Piso do nível 2: mostra sempre o original."""
    return {"form": "original", "source": "original", "kind": None}
