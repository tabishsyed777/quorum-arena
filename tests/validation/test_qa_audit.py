"""QA audit tests for Task 1: reward/score bounds, edge-case coverage, and invariants."""

from __future__ import annotations

import math

import pytest

from quorum_arena.core import CommConfig, CommTopology, RewardMode, verify_score_breakdown
from quorum_arena.envs import BazaarEnv, BeaconEnv, GridLockEnv
from quorum_arena.envs.bazaar import BazaarScenarioGenerator, BazaarScorer, SettlementLedger
from quorum_arena.envs.beacon import BeaconScenarioGenerator, BeaconScorer
from quorum_arena.envs.gridlock import GridLockScenarioGenerator, GridLockScorer
from quorum_arena.envs.gridlock.engine import TrafficEngineState
from quorum_arena.policies import (
    BazaarHeuristicPolicy,
    BeaconHeuristicPolicy,
    GridLockHeuristicPolicy,
    NullPolicy,
    RandomPolicy,
)


@pytest.mark.parametrize("difficulty", [1, 3, 5])
@pytest.mark.parametrize("num_agents", [2, 4, 8])
def test_gridlock_documented_score_and_reward_bounds(difficulty: int, num_agents: int) -> None:
    max_steps = 35 + difficulty * 5
    score_low = -0.02 * float(max_steps)
    score_high = 1.0
    max_q_total = 4 * num_agents * max_steps
    step_r_low = -0.05 * float(max_q_total) - 1e-6
    step_r_high = 6.0 * float(num_agents) + 1e-6

    for pol_kind in ("null", "random", "heuristic"):
        env = GridLockEnv(reward_mode=RewardMode.TEAM)
        obs, infos = env.reset(seed=100 + difficulty, difficulty=difficulty, num_agents=num_agents)
        pols = {
            a: (
                NullPolicy(0)
                if pol_kind == "null"
                else (
                    RandomPolicy(i)
                    if pol_kind == "random"
                    else GridLockHeuristicPolicy()
                )
            )
            for i, a in enumerate(env.agent_ids)
        }
        for a, p in pols.items():
            p.reset(a, env.get_public_state())

        ep_ret = {a: 0.0 for a in env.agent_ids}
        while not env.is_done:
            acts = {a: pols[a].act(obs[a], env.action_space(a), infos[a]) for a in env.agent_ids}
            out = env.step(acts)
            for a in env.agent_ids:
                r = out.rewards[a]
                assert math.isfinite(r)
                assert step_r_low <= r <= step_r_high
                ep_ret[a] += r
            obs, infos = out.observations, out.infos

        bd = env.get_score()
        verify_score_breakdown(bd)
        assert score_low - 1e-9 <= bd.team_score <= score_high + 1e-9
        for a in env.agent_ids:
            assert 0.0 <= bd.agent_scores[a] <= 1.0 + 1e-9
            assert max_steps * step_r_low <= ep_ret[a] <= max_steps * step_r_high
        env.close()


@pytest.mark.parametrize("difficulty", [1, 3, 5])
@pytest.mark.parametrize("num_agents", [2, 4, 8])
def test_bazaar_documented_score_and_reward_bounds(difficulty: int, num_agents: int) -> None:
    for pol_kind in ("null", "random", "heuristic"):
        env = BazaarEnv(reward_mode=RewardMode.INDIVIDUAL)
        obs, infos = env.reset(seed=200 + difficulty, difficulty=difficulty, num_agents=num_agents)
        pols = {
            a: (
                NullPolicy(0)
                if pol_kind == "null"
                else (
                    RandomPolicy(i)
                    if pol_kind == "random"
                    else BazaarHeuristicPolicy(seed=i)
                )
            )
            for i, a in enumerate(env.agent_ids)
        }
        for a, p in pols.items():
            p.reset(a, env.get_public_state())

        ep_ret = {a: 0.0 for a in env.agent_ids}
        while not env.is_done:
            acts = {a: pols[a].act(obs[a], env.action_space(a), infos[a]) for a in env.agent_ids}
            out = env.step(acts)
            for a in env.agent_ids:
                r = out.rewards[a]
                assert math.isfinite(r)
                assert -500.0 <= r <= 500.0
                ep_ret[a] += r
            obs, infos = out.observations, out.infos

        bd = env.get_score()
        verify_score_breakdown(bd)
        assert -2000.0 <= bd.team_score <= 2000.0
        # Under INDIVIDUAL mode, telescoping sum of utility changes equals realized agent surplus
        for a in env.agent_ids:
            assert -1000.0 <= bd.agent_scores[a] <= 1000.0
            assert ep_ret[a] == pytest.approx(bd.agent_scores[a], abs=1e-6)
        env.close()


@pytest.mark.parametrize("difficulty", [1, 3, 5])
@pytest.mark.parametrize("num_agents", [2, 4, 8])
def test_beacon_documented_score_and_reward_bounds(difficulty: int, num_agents: int) -> None:
    max_steps = 45 + difficulty * 10
    side = max(8, min(18, 7 + difficulty + (num_agents // 3)))
    max_energy = 40 + difficulty * 10 + side * 2
    score_low = -(0.25 * float(max_steps) + 0.05 * float(num_agents * max_energy))
    score_high = 100.0

    for pol_kind in ("null", "random", "heuristic"):
        env = BeaconEnv(reward_mode=RewardMode.TEAM)
        obs, infos = env.reset(seed=300 + difficulty, difficulty=difficulty, num_agents=num_agents)
        pols = {
            a: (
                NullPolicy(0)
                if pol_kind == "null"
                else (
                    RandomPolicy(i)
                    if pol_kind == "random"
                    else BeaconHeuristicPolicy(seed=i)
                )
            )
            for i, a in enumerate(env.agent_ids)
        }
        for a, p in pols.items():
            p.reset(a, env.get_public_state())

        ep_ret = {a: 0.0 for a in env.agent_ids}
        while not env.is_done:
            acts = {a: pols[a].act(obs[a], env.action_space(a), infos[a]) for a in env.agent_ids}
            out = env.step(acts)
            for a in env.agent_ids:
                r = out.rewards[a]
                assert math.isfinite(r)
                assert -(0.05 * float(num_agents) + 0.25) - 1e-6 <= r <= 22.0 * float(num_agents) + 4.0 + 1e-6
                ep_ret[a] += r
            obs, infos = out.observations, out.infos

        bd = env.get_score()
        verify_score_breakdown(bd)
        assert score_low - 1e-9 <= bd.team_score <= score_high + 1e-9
        for a in env.agent_ids:
            assert -0.05 * float(max_energy) - 1e-9 <= bd.agent_scores[a] <= score_high + 1e-9
            assert ep_ret[a] >= score_low - 1e-6
        env.close()


def test_scorer_zero_and_edge_branches_for_100pct_coverage() -> None:
    # Ensure zero-spawned GridLock and zero-trade Bazaar and CommChannel drop-on-noise are covered
    gl_scen = GridLockScenarioGenerator().generate(seed=1, difficulty=1, num_agents=2)
    gl_state = TrafficEngineState(
        queues={"agent_00": {"N": 0, "S": 0, "E": 0, "W": 0}, "agent_01": {"N": 0, "S": 0, "E": 0, "W": 0}},
        phases={"agent_00": 0, "agent_01": 0},
        phase_timers={"agent_00": 0, "agent_01": 0},
        clearance_remaining={"agent_00": 0, "agent_01": 0},
        active_incidents={"agent_00": False, "agent_01": False},
        total_spawned=0,
        total_exited=0,
        total_wait_ticks=0,
        spillback_events=0,
        discharged_per_agent={"agent_00": 0, "agent_01": 0},
        step_count=0,
    )
    gl_bd = GridLockScorer().score(gl_state, gl_scen)
    assert gl_bd.team_score == 0.0

    bz_scen = BazaarScenarioGenerator().generate(seed=1, difficulty=3, num_agents=2)
    bz_ledger = SettlementLedger(
        inventories={k: list(v) for k, v in bz_scen.spec["endowments"].items()},
        cash=dict(bz_scen.spec["initial_cash"]),
        init_inventories={k: list(v) for k, v in bz_scen.spec["endowments"].items()},
        init_cash=dict(bz_scen.spec["initial_cash"]),
    )
    bz_bd = BazaarScorer().score(bz_ledger, bz_scen)
    assert bz_bd.team_score == 0.0

    bc_scen = BeaconScenarioGenerator().generate(seed=1, difficulty=1, num_agents=2)
    env = BeaconEnv(
        comm_config=CommConfig(
            enabled=True,
            topology=CommTopology.ALL_TO_ALL,
            noise_prob=1.0,
            drop_on_noise=True,
        )
    )
    env.reset(seed=1, difficulty=1, num_agents=2)
    out = env.step({"agent_00": {"action": 0, "comm": {"recipient": "agent_01", "payload": "B:1,1"}}, "agent_01": 0})
    assert out.infos["agent_01"]["messages"] == []
    assert out.infos["agent_00"]["comm_stats"]["dropped"] == 1
    assert BeaconScorer().score(env._get_engine_state(), bc_scen).team_score < 0.0
    env.close()


def test_task2_device_selection_and_compact_llm_client(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from quorum_arena.policies import OpenAICompatibleLLMClient
    from quorum_arena.training import select_device
    from quorum_arena.wrappers import TextEnvAdapter

    dev = select_device("auto")
    if torch.cuda.is_available():
        assert dev.type == "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        assert dev.type == "mps"
    else:
        assert dev.type == "cpu"
    assert select_device("cpu").type == "cpu"

    monkeypatch.setenv("QUORUM_LLM_MODEL", "test-model")
    monkeypatch.setenv("QUORUM_LLM_BASE_URL", "http://127.0.0.1:11434/v1/chat/completions")
    c = OpenAICompatibleLLMClient(json_mode=True)
    assert c.model == "test-model"
    assert c.base_url == "http://127.0.0.1:11434/v1/chat/completions"

    env = GridLockEnv()
    obs, infos = env.reset(seed=1, difficulty=1, num_agents=2)
    compact_prompt = TextEnvAdapter(env).render_observation(
        "agent_00", obs["agent_00"], infos["agent_00"], compact=True
    )
    assert "valid_action" in compact_prompt
    env.close()
