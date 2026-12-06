"""Paired multi-seed ablation experiments (a) through (e) for QuorumArena."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from quorum_arena.core.comm import CommConfig
from quorum_arena.core.evaluator import Evaluator, Policy
from quorum_arena.core.types import AgentID, RewardMode
from quorum_arena.envs import BazaarEnv, BeaconEnv, GridLockEnv
from quorum_arena.policies.heuristic import (
    BazaarHeuristicPolicy,
    BeaconHeuristicPolicy,
    GridLockHeuristicPolicy,
)
from quorum_arena.training.ppo_trainer import PPOTrainConfig, train_mappo


@dataclass(frozen=True)
class PairedComparison:
    """Paired statistical comparison across identical seeds."""

    ablation: str
    variant_a: str
    variant_b: str
    n_seeds: int
    scores_a: list[float]
    scores_b: list[float]
    mean_a: float
    mean_b: float
    mean_diff_a_minus_b: float
    ci95_diff: tuple[float, float]
    paired_p_value: float


def paired_compare(
    ablation: str,
    variant_a: str,
    variant_b: str,
    scores_a: list[float],
    scores_b: list[float],
) -> PairedComparison:
    """Compute paired mean difference, 95% Student-t CI, and two-sided paired p-value."""
    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)
    diffs = arr_a - arr_b
    n = len(diffs)
    mean_d = float(np.mean(diffs))
    if n < 2 or float(np.std(diffs, ddof=1)) < 1e-12:
        return PairedComparison(
            ablation=ablation,
            variant_a=variant_a,
            variant_b=variant_b,
            n_seeds=n,
            scores_a=scores_a,
            scores_b=scores_b,
            mean_a=float(np.mean(arr_a)),
            mean_b=float(np.mean(arr_b)),
            mean_diff_a_minus_b=mean_d,
            ci95_diff=(mean_d, mean_d),
            paired_p_value=1.0,
        )
    std_d = float(np.std(diffs, ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    half = t_crit * std_d / math.sqrt(n)
    _t_stat, p_val = stats.ttest_rel(arr_a, arr_b)
    return PairedComparison(
        ablation=ablation,
        variant_a=variant_a,
        variant_b=variant_b,
        n_seeds=n,
        scores_a=scores_a,
        scores_b=scores_b,
        mean_a=float(np.mean(arr_a)),
        mean_b=float(np.mean(arr_b)),
        mean_diff_a_minus_b=mean_d,
        ci95_diff=(mean_d - half, mean_d + half),
        paired_p_value=float(p_val),
    )


def _beacon_pol_factory(
    seed_base: int, use_comm: bool
) -> Callable[[tuple[AgentID, ...]], dict[AgentID, Policy]]:
    def _build(aids: tuple[AgentID, ...]) -> dict[AgentID, Policy]:
        return {
            a: BeaconHeuristicPolicy(seed=seed_base * 10 + i, use_comm=use_comm)
            for i, a in enumerate(aids)
        }

    return _build


def _bazaar_pol_factory(seed_base: int) -> Callable[[tuple[AgentID, ...]], dict[AgentID, Policy]]:
    def _build(aids: tuple[AgentID, ...]) -> dict[AgentID, Policy]:
        return {a: BazaarHeuristicPolicy(seed=seed_base * 10 + i) for i, a in enumerate(aids)}

    return _build


def _beacon_env_factory(sense_range: int) -> Callable[[Path | None], BeaconEnv]:
    def _build(_rp: Path | None) -> BeaconEnv:
        return BeaconEnv(sense_range_override=sense_range)

    return _build


def run_all_ablations(
    *,
    out_dir: Path,
    train_seeds: tuple[int, ...] = (0, 1, 2),
    eval_seeds: tuple[int, ...] = (600, 601, 602, 603, 604),
    total_updates: int = 12,
) -> dict[str, Any]:
    """Run all five Phase 7 ablations (a-e) with paired comparisons over 3+ seeds."""
    out_dir.mkdir(parents=True, exist_ok=True)
    evaluator = Evaluator()

    # (a) Communication on vs off (BeaconEnv across 3 seed blocks)
    comm_on_scores: list[float] = []
    comm_off_scores: list[float] = []
    for s in train_seeds:
        block_seeds = [s * 100 + k for k in range(5)]
        rep_on = evaluator.evaluate(
            env_factory=lambda _rp: BeaconEnv(
                comm_config=CommConfig(enabled=True, max_bytes_per_message=32)
            ),
            policies_factory=_beacon_pol_factory(s, True),
            seeds=block_seeds,
            difficulties=[2, 3, 4],
            num_agents=4,
        )
        rep_off = evaluator.evaluate(
            env_factory=lambda _rp: BeaconEnv(
                comm_config=CommConfig(enabled=False, max_bytes_per_message=32)
            ),
            policies_factory=_beacon_pol_factory(s, False),
            seeds=block_seeds,
            difficulties=[2, 3, 4],
            num_agents=4,
        )
        comm_on_scores.append(rep_on.team_score.mean)
        comm_off_scores.append(rep_off.team_score.mean)

    ablation_a = paired_compare(
        "a_communication", "comm_on", "comm_off", comm_on_scores, comm_off_scores
    )

    # (b) Team vs Individual reward on GridLockEnv MAPPO (3 seeds)
    team_rew_scores: list[float] = []
    ind_rew_scores: list[float] = []
    team_curves: list[list[dict[str, float]]] = []
    ind_curves: list[list[dict[str, float]]] = []
    for s in train_seeds:
        res_t = train_mappo(
            lambda: GridLockEnv(reward_mode=RewardMode.TEAM),
            PPOTrainConfig(
                env_name="gridlock",
                algo="mappo",
                reward_mode=RewardMode.TEAM,
                seed=s,
                total_updates=total_updates,
                episodes_per_update=3,
                curriculum=True,
            ),
            out_dir=out_dir / "ablation_b_team",
            eval_seeds=eval_seeds,
            eval_difficulties=(1, 2, 3, 4, 5),
        )
        res_i = train_mappo(
            lambda: GridLockEnv(reward_mode=RewardMode.INDIVIDUAL),
            PPOTrainConfig(
                env_name="gridlock",
                algo="mappo",
                reward_mode=RewardMode.INDIVIDUAL,
                seed=s,
                total_updates=total_updates,
                episodes_per_update=3,
                curriculum=True,
            ),
            out_dir=out_dir / "ablation_b_ind",
            eval_seeds=eval_seeds,
            eval_difficulties=(1, 2, 3, 4, 5),
        )
        team_rew_scores.append(res_t.after_score_mean)
        ind_rew_scores.append(res_i.after_score_mean)
        team_curves.append(res_t.history)
        ind_curves.append(res_i.history)

    ablation_b = paired_compare(
        "b_reward_mode", "team_reward", "individual_reward", team_rew_scores, ind_rew_scores
    )

    # (c) Curriculum vs Fixed difficulty on GridLockEnv MAPPO (3 seeds)
    curr_scores: list[float] = []
    fixed_scores: list[float] = []
    curr_curves: list[list[dict[str, float]]] = []
    fixed_curves: list[list[dict[str, float]]] = []
    for s in train_seeds:
        res_c = train_mappo(
            GridLockEnv,
            PPOTrainConfig(
                env_name="gridlock",
                algo="mappo",
                seed=s,
                total_updates=total_updates,
                episodes_per_update=3,
                curriculum=True,
            ),
            out_dir=out_dir / "ablation_c_curr",
            eval_seeds=eval_seeds,
            eval_difficulties=(1, 2, 3, 4, 5),
        )
        res_f = train_mappo(
            GridLockEnv,
            PPOTrainConfig(
                env_name="gridlock",
                algo="mappo",
                seed=s,
                total_updates=total_updates,
                episodes_per_update=3,
                curriculum=False,
                fixed_difficulty=3,
            ),
            out_dir=out_dir / "ablation_c_fixed",
            eval_seeds=eval_seeds,
            eval_difficulties=(1, 2, 3, 4, 5),
        )
        curr_scores.append(res_c.after_score_mean)
        fixed_scores.append(res_f.after_score_mean)
        curr_curves.append(res_c.history)
        fixed_curves.append(res_f.history)

    ablation_c = paired_compare(
        "c_curriculum", "curriculum_1_to_5", "fixed_diff_3", curr_scores, fixed_scores
    )

    # (d) Number of agents N in {2, 4, 8, 16} across all 3 envs (3 seed blocks each)
    n_agent_results: dict[str, dict[str, list[float]]] = {
        "gridlock": {},
        "bazaar": {},
        "beacon": {},
    }
    for n in (2, 4, 8, 16):
        gl_vals, bz_vals, bc_vals = [], [], []
        for s in train_seeds:
            block = [s * 10 + k for k in range(3)]
            gl_vals.append(
                evaluator.evaluate(
                    env_factory=lambda _rp: GridLockEnv(),
                    policies_factory=lambda aids: {a: GridLockHeuristicPolicy() for a in aids},
                    seeds=block,
                    difficulties=[2, 4],
                    num_agents=n,
                ).team_score.mean
            )
            bz_vals.append(
                evaluator.evaluate(
                    env_factory=lambda _rp: BazaarEnv(),
                    policies_factory=_bazaar_pol_factory(s),
                    seeds=block,
                    difficulties=[2, 4],
                    num_agents=n,
                ).team_score.mean
            )
            bc_vals.append(
                evaluator.evaluate(
                    env_factory=lambda _rp: BeaconEnv(),
                    policies_factory=_beacon_pol_factory(s, True),
                    seeds=block,
                    difficulties=[2, 4],
                    num_agents=n,
                ).team_score.mean
            )
        n_agent_results["gridlock"][str(n)] = gl_vals
        n_agent_results["bazaar"][str(n)] = bz_vals
        n_agent_results["beacon"][str(n)] = bc_vals

    # (e) Observation range on BeaconEnv: sense_range in {1, 2, 3}
    range_scores: dict[int, list[float]] = {1: [], 2: [], 3: []}
    for r in (1, 2, 3):
        for s in train_seeds:
            block = [s * 100 + k for k in range(5)]
            rep_r = evaluator.evaluate(
                env_factory=_beacon_env_factory(r),
                policies_factory=_beacon_pol_factory(s, True),
                seeds=block,
                difficulties=[2, 3, 4],
                num_agents=4,
            )
            range_scores[r].append(rep_r.team_score.mean)

    ablation_e = paired_compare(
        "e_observation_range", "sense_range_2", "sense_range_1", range_scores[2], range_scores[1]
    )

    return {
        "a_communication": asdict(ablation_a),
        "b_reward_mode": {
            "comparison": asdict(ablation_b),
            "team_learning_curves": team_curves,
            "individual_learning_curves": ind_curves,
        },
        "c_curriculum": {
            "comparison": asdict(ablation_c),
            "curriculum_learning_curves": curr_curves,
            "fixed_learning_curves": fixed_curves,
        },
        "d_num_agents": n_agent_results,
        "e_observation_range": {
            "scores_by_range": {str(k): v for k, v in range_scores.items()},
            "comparison_r2_vs_r1": asdict(ablation_e),
        },
    }
