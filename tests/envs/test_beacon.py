"""Comprehensive non-circular tests for Phase 4 BeaconEnv."""

from __future__ import annotations

from collections import deque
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
from quorum_arena.envs.beacon import (
    BeaconEnv,
    BeaconScenarioGenerator,
    BeaconScorer,
)
from quorum_arena.wrappers import QuorumParallelEnv, TextEnvAdapter, ToolCall, make_aec_env


def _move_toward(cur: list[int], target: list[int], rng: np.random.Generator) -> int:
    dr = target[0] - cur[0]
    dc = target[1] - cur[1]
    if abs(dr) + abs(dc) == 0:
        return 0
    if abs(dr) >= abs(dc):
        return 2 if dr > 0 else 1
    return 3 if dc > 0 else 4


def _run_beacon_search_heuristic(env: BeaconEnv, *, seed: int, comm_enabled: bool) -> float:
    """Public-observation-only cooperative search & quorum extraction heuristic."""
    _, infos = env.reset(seed=seed, difficulty=3, num_agents=4)
    rng = np.random.default_rng(seed + 1000)
    shared_target: list[int] | None = None
    patrol_targets: dict[str, list[int]] = {}
    gh, gw = infos["agent_00"]["grid_shape"]
    corners = [[1, 1], [1, gw - 2], [gh - 2, 1], [gh - 2, gw - 2]]
    for idx, aid in enumerate(env.agent_ids):
        patrol_targets[aid] = corners[idx % len(corners)]

    prev_pos: dict[str, list[int]] = {aid: list(infos[aid]["pos"]) for aid in env.agent_ids}

    while not env.is_done:
        actions: dict[str, object] = {}
        # Read comm messages if enabled
        if comm_enabled:
            for aid in env.agent_ids:
                for m in infos[aid]["messages"]:
                    p = str(m["payload"])
                    if p.startswith("B:"):
                        parts = p[2:].split(",")
                        shared_target = [int(parts[0]), int(parts[1])]

        for aid in env.agent_ids:
            info = infos[aid]
            pos = info["pos"]
            depot = info["depot"]
            vis = info["visible_beacons"]

            # If carrying -> return to depot and drop off
            if info["carrying"] is not None:
                if max(abs(pos[0] - depot[0]), abs(pos[1] - depot[1])) <= 1:
                    actions[aid] = 6
                else:
                    act = _move_toward(pos, depot, rng)
                    if pos == prev_pos[aid] and env.step_count > 1:
                        act = int(rng.integers(1, 5))
                    actions[aid] = act
                continue

            # If sees a beacon nearby
            if vis:
                b = vis[0]
                bpos = b["pos"]
                dist = max(abs(pos[0] - bpos[0]), abs(pos[1] - bpos[1]))
                if dist <= 1:
                    act_val: object = 5
                else:
                    act_val = _move_toward(pos, bpos, rng)
                if comm_enabled and b["required_agents"] >= 2:
                    actions[aid] = {
                        "action": act_val,
                        "comm": {"recipient": "broadcast", "payload": f"B:{bpos[0]},{bpos[1]}"},
                    }
                else:
                    actions[aid] = act_val
                continue

            # Navigate to shared quorum target or patrol sector
            goal = shared_target if (comm_enabled and shared_target is not None) else patrol_targets[aid]
            if max(abs(pos[0] - goal[0]), abs(pos[1] - goal[1])) <= 1:
                patrol_targets[aid] = [
                    int(rng.integers(0, gh)),
                    int(rng.integers(0, gw)),
                ]
                goal = patrol_targets[aid]
                if shared_target == goal:
                    shared_target = None
            act = _move_toward(pos, goal, rng)
            if pos == prev_pos[aid] and env.step_count > 1:
                act = int(rng.integers(1, 5))
            actions[aid] = act

        prev_pos = {aid: list(infos[aid]["pos"]) for aid in env.agent_ids}
        out = env.step(actions)
        infos = out.infos

    return env.get_score().team_score


def test_beacon_scenario_determinism_and_connectivity() -> None:
    gen = BeaconScenarioGenerator()
    s1 = gen.generate(seed=31, difficulty=4, num_agents=6)
    s2 = gen.generate(seed=31, difficulty=4, num_agents=6)
    assert s1 == s2

    # Verify independently via BFS that every beacon is reachable from depot
    h, w = s1.spec["grid_h"], s1.spec["grid_w"]
    depot = tuple(s1.spec["depot"])
    walls = {tuple(x) for x in s1.spec["walls"]}
    visited = {depot}
    q = deque([depot])
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and (nr, nc) not in walls and (nr, nc) not in visited:
                visited.add((nr, nc))
                q.append((nr, nc))
    for b in s1.spec["beacons"]:
        assert tuple(b["pos"]) in visited


@pytest.mark.parametrize("num_agents", [2, 4, 8, 16])
@pytest.mark.parametrize("difficulty", [1, 3, 5])
def test_beacon_scales_n_and_difficulties(num_agents: int, difficulty: int) -> None:
    env = BeaconEnv()
    obs, _ = env.reset(seed=5, difficulty=difficulty, num_agents=num_agents)
    assert len(obs) == num_agents
    for aid in env.agent_ids:
        assert env.observation_space(aid).contains(obs[aid])
    out = env.step({aid: 0 for aid in env.agent_ids})
    assert len(out.rewards) == num_agents
    env.close()


def test_partial_observability_masking_and_no_beacon_leak() -> None:
    env = BeaconEnv(sense_range_override=1)
    obs, _ = env.reset(seed=10, difficulty=2, num_agents=2)
    pub = env.get_public_state()
    assert "beacons" not in pub
    assert "walls" not in pub
    # Outer ring cells (dr=-2, dc=-2 -> index 0..3) must be masked -1.0 when sense_range=1
    assert list(obs["agent_00"][:4]) == [-1.0, -1.0, -1.0, -1.0]
    env.close()


def test_quorum_beacon_requires_two_agents() -> None:
    gen = BeaconScenarioGenerator()
    scen = gen.generate(seed=4, difficulty=3, num_agents=2)
    quorum = next(b for b in scen.spec["beacons"] if b["required_agents"] == 2)
    q_pos = tuple(quorum["pos"])

    env = BeaconEnv()
    env.reset(seed=4, difficulty=3, num_agents=2)
    # Place agent_00 alone at quorum beacon and agent_01 far away via direct engine check
    assert env._engine is not None  # test setup only
    env._engine.state.agent_positions["agent_00"] = q_pos
    env._engine.state.agent_positions["agent_01"] = (0, 0) if q_pos != (0, 0) else (7, 7)

    out1 = env.step({"agent_00": 5, "agent_01": 0})
    assert out1.infos["agent_00"]["carrying"] is None  # Solo pickup fails!

    # Now co-locate agent_01 at q_pos and retry pickup
    env._engine.state.agent_positions["agent_01"] = q_pos
    out2 = env.step({"agent_00": 5, "agent_01": 0})
    assert out2.infos["agent_00"]["carrying"] == quorum["id"]
    env.close()


def test_comm_ablation_switch_improves_search_score() -> None:
    scores_on: list[float] = []
    scores_off: list[float] = []
    for seed in range(1, 13):
        env_on = BeaconEnv(comm_config=CommConfig(enabled=True, max_bytes_per_message=32))
        env_off = BeaconEnv(comm_config=CommConfig(enabled=False, max_bytes_per_message=32))
        scores_on.append(_run_beacon_search_heuristic(env_on, seed=seed, comm_enabled=True))
        scores_off.append(_run_beacon_search_heuristic(env_off, seed=seed, comm_enabled=False))
        env_on.close()
        env_off.close()

    assert float(np.mean(scores_on)) > float(np.mean(scores_off))


def test_independent_energy_and_donothing_baseline_verification() -> None:
    env = BeaconEnv()
    _, init_infos = env.reset(seed=19, difficulty=2, num_agents=3)
    init_energy = {aid: int(init_infos[aid]["energy"]) for aid in env.agent_ids}

    infos = init_infos
    while not env.is_done:
        out = env.step({aid: 0 for aid in env.agent_ids})
        infos = out.infos

    # Independently compute total energy used from public initial vs final energy
    obs_energy_used = sum(init_energy[aid] - int(infos[aid]["energy"]) for aid in env.agent_ids)
    score = env.get_score()
    assert obs_energy_used == 0
    assert score.components["total_energy_used"] == 0.0
    assert score.team_score == pytest.approx(score.baseline_score)
    assert score.improvement_over_baseline == pytest.approx(0.0)
    env.close()


def test_spatial_range_comm_filtering() -> None:
    env = BeaconEnv(
        comm_config=CommConfig(
            enabled=True, topology=CommTopology.SPATIAL_RANGE, comm_range=1.0
        )
    )
    env.reset(seed=2, difficulty=1, num_agents=2)
    assert env._engine is not None
    env._engine.state.agent_positions["agent_00"] = (0, 0)
    env._engine.state.agent_positions["agent_01"] = (5, 5)
    out = env.step(
        {
            "agent_00": {"action": 0, "comm": {"recipient": "agent_01", "payload": "B:1,1"}},
            "agent_01": 0,
        }
    )
    assert out.infos["agent_01"]["messages"] == []
    env.close()


def test_reward_mode_does_not_alter_beacon_scorer() -> None:
    scores = []
    for mode in (RewardMode.TEAM, RewardMode.INDIVIDUAL, RewardMode.MIXED):
        env = BeaconEnv(reward_mode=mode)
        env.reset(seed=13, difficulty=2, num_agents=3)
        for t in range(12):
            env.step({aid: (t % 4) + 1 for aid in env.agent_ids})
        scores.append(env.get_score().team_score)
        env.close()
    assert all(s == pytest.approx(scores[0]) for s in scores)


def test_deterministic_replay_beacon(tmp_path: Path) -> None:
    replay_file = tmp_path / "beacon.jsonl"
    env = BeaconEnv(replay_path=replay_file)
    env.reset(seed=66, difficulty=3, num_agents=4)
    for t in range(15):
        env.step(
            {
                aid: (
                    {"action": (t % 4) + 1, "comm": {"recipient": "broadcast", "payload": "B:2,3"}}
                    if aid == "agent_00"
                    else (t % 4) + 1
                )
                for aid in env.agent_ids
            }
        )
    score = env.get_score()
    assert env._replay is not None
    env._replay.finalize(score)
    env.close()

    digest = ReplayPlayer.verify(lambda _cfg: BeaconEnv(), replay_file)
    assert len(digest) == 64


def test_pettingzoo_parallel_and_aec_beacon() -> None:
    p_env = QuorumParallelEnv(BeaconEnv(), default_seed=6, default_difficulty=1, default_num_agents=3)
    parallel_api_test(p_env, num_cycles=15)
    p_env.close()

    aec_env = make_aec_env(BeaconEnv(), default_seed=6, default_difficulty=1, default_num_agents=3)
    api_test(aec_env, num_cycles=15)
    aec_env.close()


def test_text_adapter_and_lifecycle_beacon() -> None:
    env = BeaconEnv()
    with pytest.raises(LifecycleError):
        env.step({"agent_00": 0, "agent_01": 0})
    obs, infos = env.reset(seed=3, difficulty=1, num_agents=2)
    adapter = TextEnvAdapter(env)
    prompt = adapter.render_observation("agent_00", obs["agent_00"], infos["agent_00"])
    assert "beacon" in prompt
    act0 = adapter.parse_tool_call("agent_00", ToolCall("submit_action", {"action": 1}))
    act1 = adapter.parse_tool_call("agent_01", ToolCall("submit_action", {"action": 2}))
    env.step({"agent_00": act0, "agent_01": act1})
    with pytest.raises(InvalidActionError):
        env.step({"agent_00": 7, "agent_01": 0})
    env.close()


def test_beacon_scorer_class_direct() -> None:
    gen = BeaconScenarioGenerator()
    scen = gen.generate(seed=1, difficulty=1, num_agents=2)
    env = BeaconEnv()
    env.reset(seed=1, difficulty=1, num_agents=2)
    scorer = BeaconScorer()
    breakdown = scorer.score(env._get_engine_state(), scen)
    assert breakdown.team_score == 0.0
    env.close()
