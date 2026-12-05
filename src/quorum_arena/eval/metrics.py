"""Benchmark evaluation, do-nothing baseline deltas, Elo ratings, and exploitability proxy."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from quorum_arena.core.base_env import BaseMultiAgentEnv
from quorum_arena.core.evaluator import Evaluator, MetricSummary, Policy, summarize_values
from quorum_arena.core.types import AgentID, canonical_agent_ids
from quorum_arena.envs.bazaar import BazaarEnv
from quorum_arena.policies.heuristic import BazaarHeuristicPolicy
from quorum_arena.policies.random_policy import NullPolicy


@dataclass(frozen=True)
class PolicyBenchmarkRow:
    """Single policy evaluation row with explicit do-nothing comparison."""

    env_name: str
    policy_name: str
    num_episodes: int
    score: MetricSummary
    donothing_score: MetricSummary
    improvement_over_donothing: MetricSummary
    by_difficulty: dict[int, MetricSummary]

    def to_dict(self) -> dict[str, Any]:
        return {
            "env_name": self.env_name,
            "policy_name": self.policy_name,
            "num_episodes": self.num_episodes,
            "score": asdict(self.score),
            "donothing_score": asdict(self.donothing_score),
            "improvement_over_donothing": asdict(self.improvement_over_donothing),
            "by_difficulty": {str(k): asdict(v) for k, v in sorted(self.by_difficulty.items())},
        }


def evaluate_with_donothing_baseline(
    *,
    env_factory: Callable[[], BaseMultiAgentEnv],
    policies_factory: Callable[[tuple[AgentID, ...]], dict[AgentID, Policy]],
    policy_name: str,
    seeds: Sequence[int],
    difficulties: Sequence[int],
    num_agents: int,
) -> PolicyBenchmarkRow:
    """Evaluate ``policies_factory`` and ``NullPolicy`` on identical (difficulty, seed) pairs."""
    evaluator = Evaluator()
    target_report = evaluator.evaluate(
        env_factory=lambda _rp: env_factory(),
        policies_factory=policies_factory,
        seeds=seeds,
        difficulties=difficulties,
        num_agents=num_agents,
    )
    null_report = evaluator.evaluate(
        env_factory=lambda _rp: env_factory(),
        policies_factory=lambda aids: {aid: NullPolicy(0) for aid in aids},
        seeds=seeds,
        difficulties=difficulties,
        num_agents=num_agents,
    )
    deltas = [
        t_ep.team_score - n_ep.team_score
        for t_ep, n_ep in zip(target_report.episodes, null_report.episodes, strict=True)
    ]
    return PolicyBenchmarkRow(
        env_name=target_report.env_name,
        policy_name=policy_name,
        num_episodes=target_report.num_episodes,
        score=target_report.team_score,
        donothing_score=null_report.team_score,
        improvement_over_donothing=summarize_values(deltas),
        by_difficulty=target_report.by_difficulty,
    )


def compute_pairwise_elo(
    *,
    policy_factories: dict[str, Callable[[int], Policy]],
    seeds: Sequence[int],
    difficulty: int = 2,
    num_agents: int = 4,
    k_factor: float = 32.0,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute Elo ratings and pairwise win rates on BazaarEnv via seat-swapped matches."""
    names = sorted(policy_factories.keys())
    elo: dict[str, float] = {name: 1000.0 for name in names}
    wins: dict[str, float] = {name: 0.0 for name in names}
    games: dict[str, int] = {name: 0 for name in names}

    half = num_agents // 2
    for i, name_a in enumerate(names):
        for name_b in names[i + 1 :]:
            for seed in seeds:
                # Run two mirror matches swapping seat assignments to cancel seat bias
                for swap in (False, True):
                    env = BazaarEnv()
                    try:
                        obs, infos = env.reset(
                            seed=seed, difficulty=difficulty, num_agents=num_agents
                        )
                        aids = env.agent_ids
                        group_a = set(aids[half:] if swap else aids[:half])
                        policies: dict[AgentID, Policy] = {}
                        for idx, aid in enumerate(aids):
                            p = (
                                policy_factories[name_a](seed * 100 + idx)
                                if aid in group_a
                                else policy_factories[name_b](seed * 100 + idx)
                            )
                            p.reset(aid, env.get_public_state())
                            policies[aid] = p

                        while not env.is_done:
                            acts = {
                                aid: policies[aid].act(obs[aid], env.action_space(aid), infos[aid])
                                for aid in aids
                            }
                            out = env.step(acts)
                            obs, infos = out.observations, out.infos

                        sc = env.get_score().agent_scores
                        mean_a = float(np.mean([sc[a] for a in aids if a in group_a]))
                        mean_b = float(np.mean([sc[a] for a in aids if a not in group_a]))

                        if abs(mean_a - mean_b) < 1e-9:
                            outcome_a = 0.5
                        elif mean_a > mean_b:
                            outcome_a = 1.0
                        else:
                            outcome_a = 0.0

                        exp_a = 1.0 / (1.0 + 10.0 ** ((elo[name_b] - elo[name_a]) / 400.0))
                        elo[name_a] += k_factor * (outcome_a - exp_a)
                        elo[name_b] += k_factor * ((1.0 - outcome_a) - (1.0 - exp_a))

                        wins[name_a] += outcome_a
                        wins[name_b] += 1.0 - outcome_a
                        games[name_a] += 1
                        games[name_b] += 1
                    finally:
                        env.close()

    win_rates = {
        name: (wins[name] / float(games[name]) if games[name] > 0 else 0.5) for name in names
    }
    return elo, win_rates


def compute_exploitability_proxy(
    *,
    target_factory: Callable[[int], Policy],
    seeds: Sequence[int],
    difficulty: int = 2,
    num_agents: int = 4,
) -> MetricSummary:
    """Measure surplus gap gained by replacing one seat with BazaarHeuristicPolicy best-response."""
    aids = canonical_agent_ids(num_agents)
    gaps: list[float] = []

    for idx_s, seed in enumerate(seeds):
        br_seat = aids[idx_s % num_agents]
        env = BazaarEnv()
        try:
            obs, infos = env.reset(seed=seed, difficulty=difficulty, num_agents=num_agents)
            pub = env.get_public_state()
            policies: dict[AgentID, Policy] = {}
            for j, aid in enumerate(aids):
                pol: Policy = (
                    BazaarHeuristicPolicy(seed=seed * 31 + j)
                    if aid == br_seat
                    else target_factory(seed * 31 + j)
                )
                pol.reset(aid, pub)
                policies[aid] = pol

            while not env.is_done:
                acts = {
                    aid: policies[aid].act(obs[aid], env.action_space(aid), infos[aid])
                    for aid in aids
                }
                out = env.step(acts)
                obs, infos = out.observations, out.infos

            sc = env.get_score().agent_scores
            br_score = sc[br_seat]
            others_mean = float(np.mean([sc[a] for a in aids if a != br_seat]))
            gaps.append(br_score - others_mean)
        finally:
            env.close()

    return summarize_values(gaps)
