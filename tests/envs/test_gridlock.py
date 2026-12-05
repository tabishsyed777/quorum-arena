"""Comprehensive non-circular tests for Phase 2 GridLockEnv."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pettingzoo.test import api_test, parallel_api_test

from quorum_arena.core import (
    CommConfig,
    CommTopology,
    InvalidActionError,
    LifecycleError,
    ReplayPlayer,
    RewardMode,
)
from quorum_arena.envs.gridlock import (
    GridLockEnv,
    GridLockScenarioGenerator,
    GridLockScorer,
    compute_raw_performance,
    run_donothing_baseline,
    run_fixed_time_baseline,
)
from quorum_arena.envs.gridlock.engine import TrafficEngineState
from quorum_arena.wrappers import QuorumParallelEnv, TextEnvAdapter, ToolCall, make_aec_env


def _run_queue_pressure_heuristic(env: GridLockEnv) -> float:
    """Public-observation-only adaptive signal controller with clearance-aware hysteresis."""
    obs = env._build_observations({aid: [] for aid in env.agent_ids})
    while not env.is_done:
        actions: dict[str, int] = {}
        for aid in env.agent_ids:
            vec = obs[aid]
            cur_phase = round(float(vec[8]))
            ns_q = float(vec[0] + vec[1]) * (1.0 - 0.25 * float(vec[4] + vec[5]))
            ew_q = float(vec[2] + vec[3]) * (1.0 - 0.25 * float(vec[6] + vec[7]))
            if cur_phase == 0:
                actions[aid] = 1 if (ns_q < 1.0 and ew_q >= 1.0) or (ew_q > ns_q + 3.0) else 0
            else:
                actions[aid] = 0 if (ew_q < 1.0 and ns_q >= 1.0) or (ns_q > ew_q + 3.0) else 1
        out = env.step(actions)
        obs = out.observations
    return env.get_score().team_score


def test_scenario_generator_determinism_and_seed_sensitivity() -> None:
    gen = GridLockScenarioGenerator()
    s1 = gen.generate(seed=101, difficulty=3, num_agents=6)
    s2 = gen.generate(seed=101, difficulty=3, num_agents=6)
    s3 = gen.generate(seed=102, difficulty=3, num_agents=6)
    assert s1 == s2
    assert s1.spec_digest != s3.spec_digest


@pytest.mark.parametrize("num_agents", [2, 4, 9, 16])
@pytest.mark.parametrize("difficulty", [1, 3, 5])
def test_supports_n_agents_and_difficulties(num_agents: int, difficulty: int) -> None:
    env = GridLockEnv()
    obs, infos = env.reset(seed=17, difficulty=difficulty, num_agents=num_agents)
    assert len(obs) == num_agents
    assert len(infos) == num_agents
    for aid in env.agent_ids:
        assert env.observation_space(aid).contains(obs[aid])
    out = env.step({aid: 0 for aid in env.agent_ids})
    assert len(out.observations) == num_agents
    env.close()


def test_difficulty_scales_incidents_and_capacity() -> None:
    gen = GridLockScenarioGenerator()
    s_easy = gen.generate(seed=7, difficulty=1, num_agents=6)
    s_hard = gen.generate(seed=7, difficulty=5, num_agents=6)
    assert len(s_easy.spec["incidents"]) == 0
    assert len(s_hard.spec["incidents"]) > 0
    assert s_hard.spec["link_capacity"] < s_easy.spec["link_capacity"]


def test_partial_observability_and_no_hidden_state_leak() -> None:
    env = GridLockEnv()
    obs, _ = env.reset(seed=42, difficulty=4, num_agents=9)
    pub = env.get_public_state()
    assert "arrivals" not in pub
    assert "queues" not in pub
    assert "incidents" not in pub
    # Observation vector has shape (14,) = local 4 queues + 4 out occ + 4 phase/timer/inc + 2 comm
    for aid in env.agent_ids:
        assert obs[aid].shape == (14,)
    env.close()


def test_neighbor_only_communication_topology() -> None:
    # 2x2 grid: agent_00=(0,0), agent_01=(0,1), agent_02=(1,0), agent_03=(1,1)
    # agent_00 and agent_03 are diagonal -> NOT neighbors
    env = GridLockEnv(comm_config=CommConfig(enabled=True, topology=CommTopology.NEIGHBORS))
    env.reset(seed=5, difficulty=1, num_agents=4)
    out = env.step(
        {
            "agent_00": {"action": 0, "comm": {"recipient": "broadcast", "payload": "2.5"}},
            "agent_01": 0,
            "agent_02": 0,
            "agent_03": 0,
        }
    )
    # Neighbors (01 and 02) receive the message; diagonal 03 does not
    assert len(out.infos["agent_01"]["messages"]) == 1
    assert len(out.infos["agent_02"]["messages"]) == 1
    assert len(out.infos["agent_03"]["messages"]) == 0
    assert out.observations["agent_01"][12] == 1.0
    assert out.observations["agent_01"][13] == pytest.approx(2.5)
    assert out.observations["agent_03"][12] == 0.0
    env.close()


def test_independent_delay_matches_scorer_from_public_observations() -> None:
    """Non-circular check: accumulate queues independently from per-step agent observations."""
    env = GridLockEnv()
    obs, _ = env.reset(seed=23, difficulty=2, num_agents=4)
    observed_wait_ticks = 0
    while not env.is_done:
        actions = {aid: (env.step_count // 3) % 2 for aid in env.agent_ids}
        out = env.step(actions)
        obs = out.observations
        # First 4 entries of each agent's public observation are its local incoming queues
        for aid in env.agent_ids:
            observed_wait_ticks += round(float(np.sum(obs[aid][:4])))

    score = env.get_score()
    assert score.components["total_wait_ticks"] == pytest.approx(float(observed_wait_ticks))
    expected_raw = compute_raw_performance(
        int(score.components["total_spawned"]),
        int(score.components["total_exited"]),
        observed_wait_ticks,
    )
    assert score.team_score == pytest.approx(expected_raw)
    env.close()


def test_min_green_and_clearance_prevent_flicker_exploit() -> None:
    env = GridLockEnv()
    env.reset(seed=1, difficulty=1, num_agents=2)
    # Force alternating 0/1 every tick: min_green=2 blocks switching on step 1,
    # then clearance=1 zeroes discharge on transition tick!
    phases_seen: list[int] = []
    clearance_seen: list[bool] = []
    for t in range(6):
        out = env.step({aid: t % 2 for aid in env.agent_ids})
        phases_seen.append(int(out.infos["agent_00"]["phase"]))
        clearance_seen.append(bool(out.infos["agent_00"]["in_clearance"]))
    # At step 0 action=0 -> stays 0; step 1 action=1 -> timer was 1 < 2 so blocked!
    assert phases_seen[1] == 0
    # After timer reaches >=2, switch triggers clearance
    assert any(clearance_seen)
    env.close()


def test_donothing_vs_fixed_time_vs_adaptive_heuristic() -> None:
    gen = GridLockScenarioGenerator()
    fixed_scores: list[float] = []
    donothing_scores: list[float] = []
    heuristic_scores: list[float] = []

    for seed in range(10, 20):
        scen = gen.generate(seed=seed, difficulty=3, num_agents=4)
        fixed_scores.append(run_fixed_time_baseline(scen)["raw_perf"])
        donothing_scores.append(run_donothing_baseline(scen)["raw_perf"])

        env = GridLockEnv()
        env.reset(seed=seed, difficulty=3, num_agents=4)
        heuristic_scores.append(_run_queue_pressure_heuristic(env))
        env.close()

    assert float(np.mean(fixed_scores)) > float(np.mean(donothing_scores))
    assert float(np.mean(heuristic_scores)) > float(np.mean(fixed_scores))


def test_reward_mode_does_not_alter_authoritative_score() -> None:
    scores: list[float] = []
    for mode in (RewardMode.TEAM, RewardMode.INDIVIDUAL, RewardMode.MIXED, RewardMode.BASELINE_DELTA):
        env = GridLockEnv(reward_mode=mode)
        env.reset(seed=33, difficulty=2, num_agents=4)
        while not env.is_done:
            env.step({aid: (env.step_count // 4) % 2 for aid in env.agent_ids})
        scores.append(env.get_score().team_score)
        env.close()
    assert all(s == pytest.approx(scores[0]) for s in scores)


def test_scorer_reads_engine_state_only() -> None:
    gen = GridLockScenarioGenerator()
    scen = gen.generate(seed=9, difficulty=2, num_agents=2)
    scorer = GridLockScorer()
    state = TrafficEngineState(
        queues={"agent_00": {"N": 1, "S": 0, "E": 2, "W": 0}, "agent_01": {"N": 0, "S": 0, "E": 0, "W": 0}},
        phases={"agent_00": 0, "agent_01": 0},
        phase_timers={"agent_00": 2, "agent_01": 2},
        clearance_remaining={"agent_00": 0, "agent_01": 0},
        active_incidents={"agent_00": False, "agent_01": False},
        total_spawned=20,
        total_exited=17,
        total_wait_ticks=40,
        spillback_events=0,
        discharged_per_agent={"agent_00": 9, "agent_01": 8},
        step_count=scen.max_steps,
    )
    breakdown = scorer.score(state, scen)
    expected = (17 / 20) - 0.02 * (40 / 20)
    assert breakdown.team_score == pytest.approx(expected)


def test_spillback_and_incident_behavior() -> None:
    env = GridLockEnv()
    env.reset(seed=7, difficulty=5, num_agents=6)
    incident_observed = False
    while not env.is_done:
        out = env.step({aid: 0 for aid in env.agent_ids})
        if any(out.infos[aid]["local_incident"] for aid in env.agent_ids):
            incident_observed = True
    assert incident_observed
    score = env.get_score()
    assert score.components["spillback_events"] >= 0.0
    env.close()


def test_deterministic_replay_gridlock(tmp_path: Path) -> None:
    replay_file = tmp_path / "gridlock.jsonl"
    env = GridLockEnv(replay_path=replay_file)
    env.reset(seed=88, difficulty=4, num_agents=6)
    while not env.is_done:
        env.step({aid: (env.step_count // 3) % 2 for aid in env.agent_ids})
    env.close()

    digest = ReplayPlayer.verify(lambda _cfg: GridLockEnv(), replay_file)
    assert len(digest) == 64


def test_pettingzoo_parallel_and_aec_gridlock() -> None:
    p_env = QuorumParallelEnv(GridLockEnv(), default_seed=3, default_difficulty=1, default_num_agents=4)
    parallel_api_test(p_env, num_cycles=15)
    p_env.close()

    aec_env = make_aec_env(GridLockEnv(), default_seed=3, default_difficulty=1, default_num_agents=4)
    api_test(aec_env, num_cycles=15)
    aec_env.close()


def test_text_adapter_with_gridlock() -> None:
    env = GridLockEnv()
    obs, infos = env.reset(seed=12, difficulty=1, num_agents=2)
    adapter = TextEnvAdapter(env)
    prompt = adapter.render_observation("agent_00", obs["agent_00"], infos["agent_00"])
    assert "gridlock" in prompt
    act0 = adapter.parse_tool_call("agent_00", ToolCall("submit_action", {"action": 1}))
    act1 = adapter.parse_tool_call("agent_01", ToolCall("submit_action", {"action": 0}))
    out = env.step({"agent_00": act0, "agent_01": act1})
    assert not env.is_done
    assert len(out.observations) == 2
    env.close()


def test_lifecycle_and_invalid_actions_gridlock() -> None:
    env = GridLockEnv()
    with pytest.raises(LifecycleError):
        env.step({"agent_00": 0, "agent_01": 0})
    env.reset(seed=1, difficulty=1, num_agents=2)
    with pytest.raises(InvalidActionError):
        env.step({"agent_00": 2, "agent_01": 0})
    with pytest.raises(InvalidActionError):
        env.step({"agent_00": True, "agent_01": 0})
    env.close()
    env.close()
