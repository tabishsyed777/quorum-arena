"""Policy protocol and statistical evaluation harness."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import gymnasium as gym
import numpy as np

from quorum_arena.core.base_env import BaseMultiAgentEnv
from quorum_arena.core.types import AgentID, ScoreBreakdown


@runtime_checkable
class Policy(Protocol):
    """Unified policy interface supporting random, heuristic, PyTorch RL, and LLM agents."""

    def reset(self, agent_id: AgentID, scenario_public: dict[str, Any]) -> None:
        """Reset per-episode policy state."""
        ...

    def act(
        self,
        observation: Any,
        action_space: gym.Space[Any],
        info: dict[str, Any],
    ) -> Any:
        """Select a valid action given local observation, action space, and info."""
        ...


@dataclass(frozen=True)
class EpisodeResult:
    """Outcome of a single evaluated episode."""

    env_name: str
    seed: int
    difficulty: int
    num_agents: int
    steps: int
    team_score: float
    baseline_score: float
    improvement_over_baseline: float
    agent_scores: dict[AgentID, float]
    total_team_reward: float
    total_individual_rewards: dict[AgentID, float]
    components: dict[str, float]
    state_digest: str
    replay_digest: str | None = None


@dataclass(frozen=True)
class MetricSummary:
    """Mean, standard deviation, and 95% confidence interval for a metric."""

    mean: float
    std: float
    ci95_low: float
    ci95_high: float
    n: int


@dataclass(frozen=True)
class EvaluationReport:
    """Aggregated multi-seed, multi-difficulty evaluation summary."""

    env_name: str
    num_episodes: int
    team_score: MetricSummary
    baseline_score: MetricSummary
    improvement_over_baseline: MetricSummary
    by_difficulty: dict[int, MetricSummary]
    episodes: list[EpisodeResult] = field(default_factory=list)


def summarize_values(values: Sequence[float]) -> MetricSummary:
    """Compute sample mean, std, and normal-approx/t-critical 95% CI."""
    n = len(values)
    if n == 0:
        return MetricSummary(0.0, 0.0, 0.0, 0.0, 0)
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    if n == 1:
        return MetricSummary(mean, 0.0, mean, mean, 1)
    std = float(np.std(arr, ddof=1))
    # 1.96 normal critical value for large n; exact Student-t via scipy for small n
    from scipy import stats

    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    half = t_crit * std / math.sqrt(n)
    return MetricSummary(mean, std, mean - half, mean + half, n)


class Evaluator:
    """Runs any policy mapping across (seeds x difficulties) and collects verifiable metrics."""

    def evaluate(
        self,
        env_factory: Callable[[Path | None], BaseMultiAgentEnv],
        policies_factory: Callable[[tuple[AgentID, ...]], dict[AgentID, Policy]],
        seeds: Sequence[int],
        difficulties: Sequence[int],
        num_agents: int,
        replay_dir: Path | None = None,
    ) -> EvaluationReport:
        """Evaluate policies deterministically across every (difficulty, seed) pair."""
        episodes: list[EpisodeResult] = []
        env_name = ""

        for diff in difficulties:
            for seed in seeds:
                replay_path: Path | None = None
                if replay_dir is not None:
                    replay_dir.mkdir(parents=True, exist_ok=True)
                    replay_path = replay_dir / f"d{diff}_s{seed}_n{num_agents}.jsonl"

                env = env_factory(replay_path)
                try:
                    env_name = env.env_name
                    obs, infos = env.reset(seed=seed, difficulty=diff, num_agents=num_agents)
                    policies = policies_factory(env.agent_ids)
                    public_state = env.get_public_state()
                    for aid in env.agent_ids:
                        policies[aid].reset(aid, public_state)

                    total_team_reward = 0.0
                    total_ind_rewards: dict[AgentID, float] = {aid: 0.0 for aid in env.agent_ids}

                    while not env.is_done:
                        actions = {
                            aid: policies[aid].act(
                                obs[aid], env.action_space(aid), infos[aid]
                            )
                            for aid in env.agent_ids
                        }
                        out = env.step(actions)
                        obs = out.observations
                        infos = out.infos
                        total_team_reward += float(out.reward_team)
                        for aid in env.agent_ids:
                            total_ind_rewards[aid] += float(out.reward_individual[aid])

                    score: ScoreBreakdown = env.get_score()
                    replay_digest: str | None = None
                    if env._replay is not None:
                        replay_digest = env._replay.finalize(score)

                    episodes.append(
                        EpisodeResult(
                            env_name=env.env_name,
                            seed=seed,
                            difficulty=diff,
                            num_agents=num_agents,
                            steps=env.step_count,
                            team_score=score.team_score,
                            baseline_score=score.baseline_score,
                            improvement_over_baseline=score.improvement_over_baseline,
                            agent_scores=dict(score.agent_scores),
                            total_team_reward=total_team_reward,
                            total_individual_rewards=total_ind_rewards,
                            components=dict(score.components),
                            state_digest=score.state_digest,
                            replay_digest=replay_digest,
                        )
                    )
                finally:
                    env.close()

        by_diff: dict[int, MetricSummary] = {}
        for diff in difficulties:
            vals = [ep.team_score for ep in episodes if ep.difficulty == diff]
            by_diff[diff] = summarize_values(vals)

        return EvaluationReport(
            env_name=env_name,
            num_episodes=len(episodes),
            team_score=summarize_values([ep.team_score for ep in episodes]),
            baseline_score=summarize_values([ep.baseline_score for ep in episodes]),
            improvement_over_baseline=summarize_values(
                [ep.improvement_over_baseline for ep in episodes]
            ),
            by_difficulty=by_diff,
            episodes=episodes,
        )
