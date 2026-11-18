"""Lógica FSRS pura (sem BD): converte o estado guardado em Card, aplica uma revisão e devolve o novo estado.

learning_steps/relearning_steps estão vazios: o cartão passa logo para o estado Review, o que permite
reconstruir o Card só com os campos já existentes em user_question_state (sem guardar state/step).
Datas são UTC; na BD guardam-se naive (DATETIME2).
"""

from dataclasses import dataclass, replace
from datetime import datetime, timezone

from fsrs import Card, Rating, Scheduler, State

DESIRED_RETENTION = 0.9

_STATE_TO_STATUS = {
    State.Learning: "learning",
    State.Review: "review",
    State.Relearning: "relearning",
}


@dataclass(frozen=True)
class MemoryState:
    stability: float | None = None
    difficulty: float | None = None
    retrievability: float | None = None
    scheduled_days: int | None = None
    last_review_at: datetime | None = None
    next_review_at: datetime | None = None
    repetition_count: int = 0
    lapse_count: int = 0
    success_count: int = 0
    failure_count: int = 0
    mastery_status: str = "new"


def build_scheduler(desired_retention: float = DESIRED_RETENTION, enable_fuzzing: bool = True) -> Scheduler:
    return Scheduler(
        desired_retention=desired_retention,
        learning_steps=(),
        relearning_steps=(),
        enable_fuzzing=enable_fuzzing,
    )


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _to_card(state: MemoryState) -> Card:
    if state.stability is None:
        return Card()
    return Card(
        state=State.Review,
        step=None,
        stability=state.stability,
        difficulty=state.difficulty,
        due=_as_utc(state.next_review_at),
        last_review=_as_utc(state.last_review_at),
    )


def review(state: MemoryState, rating: int, now: datetime, scheduler: Scheduler | None = None) -> MemoryState:
    """Aplica uma revisão (rating 1-4: Again/Hard/Good/Easy) e devolve o novo estado."""
    scheduler = scheduler or build_scheduler()
    now = _as_utc(now)
    rating_enum = Rating(rating)

    is_first_review = state.stability is None
    card, _log = scheduler.review_card(_to_card(state), rating_enum, now)

    recalled = rating_enum != Rating.Again
    return replace(
        state,
        stability=card.stability,
        difficulty=card.difficulty,
        retrievability=scheduler.get_card_retrievability(card, now),
        scheduled_days=max(round((card.due - now).total_seconds() / 86400), 0),
        last_review_at=now,
        next_review_at=card.due,
        repetition_count=state.repetition_count + 1,
        lapse_count=state.lapse_count + (1 if (not recalled and not is_first_review) else 0),
        success_count=state.success_count + (1 if recalled else 0),
        failure_count=state.failure_count + (0 if recalled else 1),
        mastery_status=_STATE_TO_STATUS[card.state],
    )


def is_due(state: MemoryState, now: datetime) -> bool:
    if state.next_review_at is None:
        return True
    return _as_utc(state.next_review_at) <= _as_utc(now)


def current_retrievability(state: MemoryState, now: datetime, scheduler: Scheduler | None = None) -> float | None:
    if state.stability is None:
        return None
    scheduler = scheduler or build_scheduler()
    return scheduler.get_card_retrievability(_to_card(state), _as_utc(now))
