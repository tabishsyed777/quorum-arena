"""Scorer protocol and integrity verification utilities."""

from __future__ import annotations

import math
from typing import Any, Protocol, runtime_checkable

from quorum_arena.core.scenario import Scenario
from quorum_arena.core.types import ScoreBreakdown


@runtime_checkable
class Scorer(Protocol):
    """Protocol for verifiable scorers computed strictly from engine state."""

    def score(self, engine_state: Any, scenario: Scenario) -> ScoreBreakdown:
        """Compute authoritative ScoreBreakdown from internal engine state."""
        ...


def verify_score_breakdown(breakdown: ScoreBreakdown) -> None:
    """Validate numerical consistency and completeness of a ScoreBreakdown."""
    for name, val in [
        ("team_score", breakdown.team_score),
        ("baseline_score", breakdown.baseline_score),
        ("improvement_over_baseline", breakdown.improvement_over_baseline),
    ]:
        if not math.isfinite(val):
            raise ValueError(f"ScoreBreakdown.{name} is not finite: {val}")

    for aid, val in breakdown.agent_scores.items():
        if not math.isfinite(val):
            raise ValueError(f"ScoreBreakdown.agent_scores[{aid}] is not finite: {val}")

    for comp, val in breakdown.components.items():
        if not math.isfinite(val):
            raise ValueError(f"ScoreBreakdown.components[{comp}] is not finite: {val}")

    expected_delta = breakdown.team_score - breakdown.baseline_score
    if abs(expected_delta - breakdown.improvement_over_baseline) > 1e-7:
        raise ValueError(
            "ScoreBreakdown inconsistency: "
            f"team_score - baseline_score = {expected_delta}, "
            f"improvement_over_baseline = {breakdown.improvement_over_baseline}"
        )

    if not breakdown.state_digest:
        raise ValueError("ScoreBreakdown.state_digest must be non-empty")
