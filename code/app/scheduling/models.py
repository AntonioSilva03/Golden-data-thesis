"""Tipos partilhados pelas políticas de agendamento (sem BD e sem texto de questões).

A política só vê o que está em CardView: o id do cartão, o histórico de notas, o estado de memória do FSRS e
quantas variantes existem. Nunca vê o enunciado, o que serve a privacidade e a comparação limpa entre o
orquestrador (regras sobre o estado FSRS) e o agente LLM agendador (C3), que devolvem a mesma Decisão.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from app.fsrs_engine.scheduler import MemoryState

RATINGS = {1: "Again", 2: "Hard", 3: "Good", 4: "Easy"}


@dataclass(frozen=True)
class Review:
    at: datetime
    rating: int  # 1 a 4 (Again, Hard, Good, Easy)


@dataclass(frozen=True)
class CardView:
    card_id: int
    reviews: tuple[Review, ...]
    memory: MemoryState  # estado FSRS depois da última revisão (calculado por app.scheduling.replay)
    variants_available: int = 0  # variantes já geradas e aprovadas para este cartão
    variants_seen: int = 0  # variantes que o aluno já viu

    @property
    def last_rating(self) -> int | None:
        return self.reviews[-1].rating if self.reviews else None


@dataclass(frozen=True)
class VariantPlan:
    """O que mostrar na próxima aparição do cartão."""

    form: Literal["original", "variant"]
    source: Literal["original", "reuse", "generate"] = "original"
    kind: str | None = None  # tipo de variante pedido ao gerador (só se form == "variant")


@dataclass(frozen=True)
class Decision:
    due_at: datetime  # quando rever
    plan: VariantPlan
    reason: str  # curto e legível, para registar e discutir cada decisão
