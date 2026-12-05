"""Core types, exceptions, and reward/score separation utilities for QuorumArena."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

AgentID = str

MIN_AGENTS = 2
MAX_AGENTS = 16
MIN_DIFFICULTY = 1
MAX_DIFFICULTY = 5


class QuorumError(Exception):
    """Base exception for QuorumArena errors."""


class LifecycleError(QuorumError):
    """Raised when an environment is stepped out of valid lifecycle order."""


class InvalidActionError(QuorumError):
    """Raised when an agent submits a malformed or out-of-space action."""


class ScenarioError(QuorumError):
    """Raised when scenario parameters are invalid."""


class ReplayMismatchError(QuorumError):
    """Raised when deterministic replay diverges from recorded trajectory."""


def canonical_agent_ids(num_agents: int) -> tuple[AgentID, ...]:
    """Return canonical sorted agent identifiers for ``num_agents`` in [2, 16]."""
    if isinstance(num_agents, bool) or not isinstance(num_agents, int):
        raise ScenarioError(f"num_agents must be an int, got {type(num_agents).__name__}")
    if not (MIN_AGENTS <= num_agents <= MAX_AGENTS):
        raise ScenarioError(
            f"num_agents must be in [{MIN_AGENTS}, {MAX_AGENTS}], got {num_agents}"
        )
    return tuple(f"agent_{i:02d}" for i in range(num_agents))


class RewardMode(StrEnum):
    """Selects how RL training rewards are constructed from individual and team signals."""

    TEAM = "team"
    INDIVIDUAL = "individual"
    MIXED = "mixed"
    BASELINE_DELTA = "baseline_delta"


@dataclass(frozen=True)
class ScoreBreakdown:
    """Authoritative evaluation metrics derived strictly from engine state.

    Scores are never sourced from agent outputs or messages and remain independent
    of ``RewardMode`` shaping used during RL training.
    """

    agent_scores: dict[AgentID, float]
    team_score: float
    baseline_score: float
    improvement_over_baseline: float
    components: dict[str, float] = field(default_factory=dict)
    state_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize breakdown to a canonical JSON-compatible dictionary."""
        return {
            "agent_scores": {k: float(self.agent_scores[k]) for k in sorted(self.agent_scores)},
            "team_score": float(self.team_score),
            "baseline_score": float(self.baseline_score),
            "improvement_over_baseline": float(self.improvement_over_baseline),
            "components": {k: float(self.components[k]) for k in sorted(self.components)},
            "state_digest": str(self.state_digest),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ScoreBreakdown:
        """Reconstruct a ScoreBreakdown from a serialized mapping."""
        return cls(
            agent_scores={str(k): float(v) for k, v in data["agent_scores"].items()},
            team_score=float(data["team_score"]),
            baseline_score=float(data["baseline_score"]),
            improvement_over_baseline=float(data["improvement_over_baseline"]),
            components={str(k): float(v) for k, v in data.get("components", {}).items()},
            state_digest=str(data.get("state_digest", "")),
        )


@dataclass(frozen=True)
class StepOutput:
    """Simultaneous multi-agent transition output with separated reward signals."""

    observations: dict[AgentID, Any]
    rewards: dict[AgentID, float]
    reward_individual: dict[AgentID, float]
    reward_team: float
    terminations: dict[AgentID, bool]
    truncations: dict[AgentID, bool]
    infos: dict[AgentID, dict[str, Any]]


def mix_rewards(
    agent_ids: tuple[AgentID, ...],
    reward_individual: Mapping[AgentID, float],
    reward_team: float,
    baseline_delta: float,
    mode: RewardMode,
    alpha: float = 0.5,
) -> dict[AgentID, float]:
    """Combine individual, team, and baseline-delta signals into RL training rewards."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    out: dict[AgentID, float] = {}
    for aid in agent_ids:
        r_ind = float(reward_individual.get(aid, 0.0))
        if mode == RewardMode.TEAM:
            out[aid] = float(reward_team)
        elif mode == RewardMode.INDIVIDUAL:
            out[aid] = r_ind
        elif mode == RewardMode.MIXED:
            out[aid] = alpha * r_ind + (1.0 - alpha) * float(reward_team)
        elif mode == RewardMode.BASELINE_DELTA:
            out[aid] = float(baseline_delta)
        else:  # pragma: no cover - defensive exhaustiveness
            raise ValueError(f"Unsupported RewardMode: {mode}")
    return out
