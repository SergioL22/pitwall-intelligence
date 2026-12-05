"""Chronological season boundaries for the planned evaluations."""

from enum import Enum


class Evaluation(str, Enum):
    DEVELOPMENT = "development"
    FROZEN = "frozen"
    ROLLING_REFIT = "rolling-refit"


class Purpose(str, Enum):
    FIT = "fit"
    VALIDATE = "validate"
    SCORE = "score"


_PARTITIONS: dict[tuple[Evaluation, Purpose], tuple[int, ...]] = {
    (Evaluation.DEVELOPMENT, Purpose.FIT): (2022,),
    (Evaluation.DEVELOPMENT, Purpose.VALIDATE): (2023,),
    (Evaluation.FROZEN, Purpose.FIT): (2022, 2023),
    (Evaluation.FROZEN, Purpose.SCORE): (2024, 2025),
    (Evaluation.ROLLING_REFIT, Purpose.FIT): (2022, 2023, 2024),
    (Evaluation.ROLLING_REFIT, Purpose.SCORE): (2025,),
}


def allowed_seasons(evaluation: Evaluation, purpose: Purpose) -> tuple[int, ...]:
    """Seasons a reader may open for this evaluation and purpose."""
    seasons = _PARTITIONS.get((evaluation, purpose))
    if seasons is None:
        raise ValueError(f"No {purpose.value} split in {evaluation.value}")
    return seasons


def require_partition(
    evaluation: Evaluation, purpose: Purpose, season: int
) -> None:
    """Reject a season before a data reader opens its partition."""
    if season not in _PARTITIONS.get((evaluation, purpose), ()):
        raise ValueError(
            f"{season} is outside the {evaluation.value} {purpose.value} split"
        )
