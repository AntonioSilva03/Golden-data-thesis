"""Constrói o CardView de um cartão repetindo as suas revisões no FSRS (a única fonte do estado de memória)."""

from datetime import datetime

from fsrs import Scheduler

from app.fsrs_engine.scheduler import MemoryState, build_scheduler, review
from app.scheduling.models import CardView, Review


def build_view(
    card_id: int,
    reviews: list[Review],
    *,
    variants_available: int = 0,
    variants_seen: int = 0,
    scheduler: Scheduler | None = None,
) -> CardView:
    """Estado FSRS depois de aplicar as revisões por ordem cronológica."""
    scheduler = scheduler or build_scheduler(enable_fuzzing=False)
    memory = MemoryState()
    for item in sorted(reviews, key=lambda r: r.at):
        memory = review(memory, item.rating, item.at, scheduler)
    return CardView(
        card_id=card_id,
        reviews=tuple(sorted(reviews, key=lambda r: r.at)),
        memory=memory,
        variants_available=variants_available,
        variants_seen=variants_seen,
    )


def next_due(view: CardView, now: datetime) -> datetime:
    """Quando o FSRS marca a próxima revisão (agora, se o cartão ainda não foi revisto)."""
    return view.memory.next_review_at or now
