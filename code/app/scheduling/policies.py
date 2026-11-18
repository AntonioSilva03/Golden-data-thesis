"""Políticas de agendamento: devolvem uma Decisão (quando rever e que variante mostrar) a partir de um CardView.

- FsrsBaseline: o FSRS puro (sempre o item original, no momento que o FSRS calcula). É a referência.
- FsrsOrchestrator (C2): o momento continua a ser o do FSRS; o estado de memória decide também se a próxima
  aparição é o original ou uma variante, de que tipo, e se se reutiliza uma variante existente ou se gera uma nova.

Os limiares de OrchestratorConfig são PROVISÓRIOS: a definição exata da C2 fica por fechar com o orientador
(reunião de 12 de novembro). O agente LLM agendador (C3) implementará a mesma interface.
"""

import random
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from app.scheduling.models import CardView, Decision, VariantPlan
from app.scheduling.replay import next_due


class SchedulingPolicy(Protocol):
    name: str

    def decide(self, view: CardView, now: datetime) -> Decision: ...


class FsrsBaseline:
    name = "fsrs"

    def decide(self, view: CardView, now: datetime) -> Decision:
        return Decision(next_due(view, now), VariantPlan("original"), "FSRS puro: sempre o original")


@dataclass(frozen=True)
class OrchestratorConfig:
    min_stability_days: float = 10.0  # abaixo disto o cartão ainda não está consolidado: mostra-se o original
    variant_kind: str = "C2"  # tipo de variante pedido ao gerador
    variant_ratings: tuple[int, ...] = (3, 4)  # só se passa a variante depois de Good ou Easy


class FixedMix:
    """Linha de base para a H5: o momento é o do FSRS, mas a forma não depende do estado de memória.

    Cada aparição (depois da primeira) é uma variante com probabilidade `variant_share`, sorteada de forma
    determinística por (semente, cartão, nº de revisões); reutiliza uma variante por ver se houver, senão gera.
    """

    def __init__(self, variant_share: float = 0.5, seed: int = 1, variant_kind: str = "C2") -> None:
        self.variant_share, self.seed, self.variant_kind = variant_share, seed, variant_kind
        self.name = f"fixed_mix_{variant_share:g}"

    def decide(self, view: CardView, now: datetime) -> Decision:
        due = next_due(view, now)
        draw = random.Random(f"{self.seed}-{view.card_id}-{len(view.reviews)}").random()
        if not view.reviews or draw >= self.variant_share:
            return Decision(due, VariantPlan("original"), "mistura fixa: original")
        source = "reuse" if view.variants_available > view.variants_seen else "generate"
        return Decision(due, VariantPlan("variant", source, self.variant_kind), "mistura fixa: variante, sem olhar ao estado")


class FsrsOrchestrator:
    name = "fsrs_orchestrator"

    def __init__(self, config: OrchestratorConfig | None = None) -> None:
        self.config = config or OrchestratorConfig()

    def decide(self, view: CardView, now: datetime) -> Decision:
        due = next_due(view, now)
        config, memory = self.config, view.memory
        if view.last_rating is None or memory.stability is None:
            return Decision(due, VariantPlan("original"), "cartão novo: original")
        if view.last_rating not in config.variant_ratings:
            return Decision(due, VariantPlan("original"), "última nota baixa: volta ao original")
        if memory.stability < config.min_stability_days:
            return Decision(due, VariantPlan("original"), f"estabilidade {memory.stability:.1f} d abaixo do limiar")
        if view.variants_available > view.variants_seen:
            plan = VariantPlan("variant", "reuse", config.variant_kind)
            return Decision(due, plan, "consolidado: reutiliza uma variante ainda não vista")
        plan = VariantPlan("variant", "generate", config.variant_kind)
        return Decision(due, plan, "consolidado e sem variantes por ver: gera uma nova")
