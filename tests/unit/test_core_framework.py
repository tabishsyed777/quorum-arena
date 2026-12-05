"""Unit tests for QuorumArena Phase 1 core framework."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quorum_arena.core import (
    AgentID,
    BaseMultiAgentEnv,
    CommChannel,
    CommConfig,
    CommTopology,
    Evaluator,
    InvalidActionError,
    LifecycleError,
    Message,
    ReplayMismatchError,
    ReplayPlayer,
    RewardMode,
    Scenario,
    ScenarioError,
    ScenarioGenerator,
    ScoreBreakdown,
    Scorer,
    canonical_agent_ids,
    canonical_digest,
    make_rng,
)


class _ToyScenarioGen(ScenarioGenerator):
    def generate(self, seed: int, difficulty: int, num_agents: int) -> Scenario:
        rng = make_rng(seed, "toy", difficulty, num_agents)
        target = int(rng.integers(5, 10 + difficulty * 3))
        return Scenario.build(
            env_name="toy_counter",
            seed=seed,
            difficulty=difficulty,
            num_agents=num_agents,
            max_steps=6 + difficulty,
            spec={"target": target, "weights": [int(x) for x in rng.integers(1, 5, size=num_agents)]},
        )


@dataclass
class _ToyState:
    counts: dict[AgentID, int]
    step: int
    target: int


class _ToyScorer(Scorer):
    def score(self, engine_state: _ToyState, scenario: Scenario) -> ScoreBreakdown:
        total = float(sum(engine_state.counts.values()))
        baseline = float(len(engine_state.counts))
        return ScoreBreakdown(
            agent_scores={k: float(v) for k, v in sorted(engine_state.counts.items())},
            team_score=total,
            baseline_score=baseline,
            improvement_over_baseline=total - baseline,
            components={"target": float(engine_state.target)},
            state_digest=canonical_digest({"counts": engine_state.counts, "step": engine_state.step}),
        )


class _ToyEnv(BaseMultiAgentEnv):
    env_name = "toy_counter"

    def __init__(
        self,
        *,
        reward_mode: RewardMode = RewardMode.TEAM,
        reward_alpha: float = 0.5,
        comm_config: CommConfig | None = None,
        replay_path: Path | None = None,
    ) -> None:
        super().__init__(
            reward_mode=reward_mode,
            reward_alpha=reward_alpha,
            comm_config=comm_config,
            replay_path=replay_path,
        )
        self._gen = _ToyScenarioGen()
        self._scorer = _ToyScorer()
        self._counts: dict[AgentID, int] = {}
        self._inbox: dict[AgentID, list[Message]] = {}
        self._obs_space = gym.spaces.Box(low=0.0, high=100.0, shape=(3,), dtype=np.float32)
        self._act_space = gym.spaces.Discrete(3)  # 0=wait, 1=+1, 2=+2

    def _get_scenario_generator(self) -> ScenarioGenerator:
        return self._gen

    def _get_scorer(self) -> Scorer:
        return self._scorer

    def _reset_engine(
        self, scenario: Scenario, rng: np.random.Generator, options: dict[str, Any] | None
    ) -> None:
        self._counts = {aid: 0 for aid in self._agent_ids}
        self._inbox = {aid: [] for aid in self._agent_ids}

    def _validate_action(self, agent_id: AgentID, action: Any) -> int:
        if isinstance(action, bool) or not isinstance(action, int | np.integer):
            raise InvalidActionError(f"Expected int action, got {action!r}")
        val = int(action)
        if not (0 <= val <= 2):
            raise InvalidActionError(f"Action {val} out of bounds [0, 2]")
        return val

    def _apply_actions(
        self, actions: dict[AgentID, Any]
    ) -> tuple[dict[AgentID, float], float, float]:
        r_ind: dict[AgentID, float] = {}
        total_delta = 0.0
        for aid in self._agent_ids:
            delta = int(actions[aid])
            self._counts[aid] += delta
            r_ind[aid] = float(delta)
            total_delta += float(delta)
        return r_ind, total_delta, total_delta - float(len(self._agent_ids))

    def _check_terminations(self) -> tuple[dict[AgentID, bool], dict[AgentID, bool]]:
        target = int(self.scenario.spec["target"])
        done = sum(self._counts.values()) >= target
        return {aid: done for aid in self._agent_ids}, {aid: False for aid in self._agent_ids}

    def _build_observations(
        self, incoming_messages: dict[AgentID, list[Message]]
    ) -> dict[AgentID, np.ndarray[Any, np.dtype[np.float32]]]:
        self._inbox = incoming_messages
        return {
            aid: np.array(
                [
                    float(self._counts[aid]),
                    float(self._step_count),
                    float(len(incoming_messages[aid])),
                ],
                dtype=np.float32,
            )
            for aid in self._agent_ids
        }

    def _build_infos(self) -> dict[AgentID, dict[str, Any]]:
        return {
            aid: {"messages": [m.to_dict() for m in self._inbox.get(aid, [])]}
            for aid in self._agent_ids
        }

    def _can_communicate(self, sender: AgentID, recipient: AgentID) -> bool:
        idx_s = int(sender.split("_")[1])
        idx_r = int(recipient.split("_")[1])
        return abs(idx_s - idx_r) <= 1

    def _get_engine_state(self) -> _ToyState:
        return _ToyState(
            counts=dict(self._counts),
            step=self._step_count,
            target=int(self.scenario.spec["target"]),
        )

    def get_public_state(self) -> dict[str, Any]:
        return {"step": self._step_count, "num_agents": len(self._agent_ids)}

    def action_space(self, agent_id: AgentID) -> gym.Space[Any]:
        return self._act_space

    def observation_space(self, agent_id: AgentID) -> gym.Space[Any]:
        return self._obs_space


class _FixedActionPolicy:
    def __init__(self, action: int) -> None:
        self._action = action

    def reset(self, agent_id: AgentID, scenario_public: dict[str, Any]) -> None:
        return None

    def act(self, observation: Any, action_space: gym.Space[Any], info: dict[str, Any]) -> int:
        return self._action


def test_agent_id_bounds_and_canonical_order() -> None:
    assert canonical_agent_ids(2) == ("agent_00", "agent_01")
    assert len(canonical_agent_ids(16)) == 16
    for bad in (1, 17, 0, -2, True):
        with pytest.raises(ScenarioError):
            canonical_agent_ids(bad)  # type: ignore[arg-type]


def test_lifecycle_guards_and_parallel_isolation() -> None:
    env = _ToyEnv()
    with pytest.raises(LifecycleError):
        env.step({"agent_00": 1, "agent_01": 1})
    with pytest.raises(LifecycleError):
        env.get_score()

    env.reset(seed=42, difficulty=1, num_agents=2)
    with pytest.raises(InvalidActionError):
        env.step({"agent_00": 99, "agent_01": 1})
    with pytest.raises(InvalidActionError):
        env.step({"agent_00": 1})  # missing agent

    # Parallel instance isolation
    env_a = _ToyEnv()
    env_b = _ToyEnv()
    env_a.reset(seed=7, difficulty=2, num_agents=3)
    env_b.reset(seed=99, difficulty=4, num_agents=3)
    env_a.step({"agent_00": 2, "agent_01": 2, "agent_02": 2})
    env_b.step({"agent_00": 0, "agent_01": 0, "agent_02": 0})
    assert env_a.get_score().team_score == 6.0
    assert env_b.get_score().team_score == 0.0

    # Run env_a to done, then verify step after done raises LifecycleError
    while not env_a.is_done:
        env_a.step({"agent_00": 2, "agent_01": 2, "agent_02": 2})
    with pytest.raises(LifecycleError):
        env_a.step({"agent_00": 1, "agent_01": 1, "agent_02": 1})

    # Repeated close is idempotent; step after close raises LifecycleError
    env_a.close()
    env_a.close()
    with pytest.raises(LifecycleError):
        env_a.step({"agent_00": 1, "agent_01": 1, "agent_02": 1})
    env_b.close()


def test_reward_modes_separate_from_authoritative_score() -> None:
    actions = {"agent_00": 2, "agent_01": 0}

    env_team = _ToyEnv(reward_mode=RewardMode.TEAM)
    env_ind = _ToyEnv(reward_mode=RewardMode.INDIVIDUAL)
    env_mix = _ToyEnv(reward_mode=RewardMode.MIXED, reward_alpha=0.25)

    for e in (env_team, env_ind, env_mix):
        e.reset(seed=10, difficulty=1, num_agents=2)

    out_team = env_team.step(actions)
    out_ind = env_ind.step(actions)
    out_mix = env_mix.step(actions)

    assert out_team.rewards == {"agent_00": 2.0, "agent_01": 2.0}
    assert out_ind.rewards == {"agent_00": 2.0, "agent_01": 0.0}
    assert out_mix.rewards == {"agent_00": 2.0, "agent_01": 1.5}

    # Authoritative score must be identical regardless of RewardMode
    assert env_team.get_score().team_score == 2.0
    assert env_ind.get_score().team_score == 2.0
    assert env_mix.get_score().team_score == 2.0


def test_comm_channel_limits_topology_noise_and_ablation() -> None:
    rng = make_rng(123, "comm_test")
    # Disabled channel rejects everything and delivers nothing
    ch_off = CommChannel(CommConfig(enabled=False))
    ch_off.reset(["agent_00", "agent_01"], rng)
    assert ch_off.submit("agent_00", "agent_01", "hi", step=0) is False
    assert ch_off.deliver(1) == {"agent_00": [], "agent_01": []}

    # Neighbor topology + rate limit + byte cap + noise
    cfg = CommConfig(
        enabled=True,
        max_messages_per_step=1,
        max_bytes_per_message=5,
        topology=CommTopology.NEIGHBORS,
        noise_prob=1.0,
        drop_on_noise=False,
        latency_steps=1,
    )
    ch = CommChannel(cfg)
    ch.reset(
        ["agent_00", "agent_01", "agent_02"],
        rng,
        can_communicate_fn=lambda a, b: abs(int(a[-2:]) - int(b[-2:])) <= 1,
    )
    assert ch.submit("agent_00", "agent_01", "hello", step=0) is True
    # Exceeds per-step message rate limit
    assert ch.submit("agent_00", "agent_01", "hi", step=0) is False
    # Exceeds byte cap
    assert ch.submit("agent_01", "agent_02", "too_long_msg", step=0) is False
    # Non-neighbor broadcast dropped for agent_02
    assert ch.submit("agent_02", "agent_00", "hey", step=0) is True

    delivered = ch.deliver(1)
    assert len(delivered["agent_01"]) == 1
    assert delivered["agent_01"][0].corrupted is True
    assert len(delivered["agent_01"][0].payload.encode("utf-8")) <= 5
    assert delivered["agent_00"] == []  # dropped due to non-neighbor


@given(
    seed=st.integers(min_value=0, max_value=10_000),
    difficulty=st.integers(min_value=1, max_value=5),
    num_agents=st.integers(min_value=2, max_value=16),
    payload=st.text(max_size=40),
)
@settings(max_examples=30)
def test_property_scenario_and_comm_determinism(
    seed: int, difficulty: int, num_agents: int, payload: str
) -> None:
    gen = _ToyScenarioGen()
    s1 = gen.generate(seed, difficulty, num_agents)
    s2 = gen.generate(seed, difficulty, num_agents)
    assert s1 == s2

    ch1 = CommChannel(CommConfig(max_bytes_per_message=16))
    ch2 = CommChannel(CommConfig(max_bytes_per_message=16))
    agents = canonical_agent_ids(num_agents)
    ch1.reset(agents, make_rng(seed, "c"))
    ch2.reset(agents, make_rng(seed, "c"))
    ok1 = ch1.submit(agents[0], "broadcast", payload, step=0)
    ok2 = ch2.submit(agents[0], "broadcast", payload, step=0)
    assert ok1 == ok2
    assert ok1 == (len(payload.encode("utf-8")) <= 16)
    assert ch1.deliver(1) == ch2.deliver(1)


def test_deterministic_replay_across_fresh_subprocesses(tmp_path: Path) -> None:
    replay_file = tmp_path / "traj.jsonl"
    env = _ToyEnv(
        comm_config=CommConfig(topology=CommTopology.NEIGHBORS, max_bytes_per_message=32),
        replay_path=replay_file,
    )
    env.reset(seed=77, difficulty=3, num_agents=3)
    while not env.is_done:
        env.step(
            {
                "agent_00": {"action": 1, "comm": {"recipient": "agent_01", "payload": "go"}},
                "agent_01": 1,
                "agent_02": 2,
            }
        )
    env.close()

    def factory(_cfg: dict[str, Any]) -> BaseMultiAgentEnv:
        return _ToyEnv(
            comm_config=CommConfig(topology=CommTopology.NEIGHBORS, max_bytes_per_message=32)
        )

    expected_digest = ReplayPlayer.verify(factory, replay_file)

    # Verify in fresh subprocesses with completely different PYTHONHASHSEED values
    script = (
        "from pathlib import Path\n"
        "from tests.unit.test_core_framework import _ToyEnv\n"
        "from quorum_arena.core import CommConfig, CommTopology, ReplayPlayer\n"
        f"digest = ReplayPlayer.verify(lambda _c: _ToyEnv(comm_config=CommConfig(topology=CommTopology.NEIGHBORS, max_bytes_per_message=32)), Path({str(replay_file)!r}))\n"
        "print(digest)\n"
    )
    repo_root = Path(__file__).resolve().parents[2]
    for hash_seed in ("1", "424242"):
        sub_env = dict(os.environ, PYTHONHASHSEED=hash_seed, PYTHONPATH=str(repo_root))
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=repo_root,
            env=sub_env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip() == expected_digest

    # Tampering with replay file must raise ReplayMismatchError
    lines = replay_file.read_text(encoding="utf-8").splitlines()
    tampered = tmp_path / "tampered.jsonl"
    lines[-2] = lines[-2].replace('"team_score":', '"team_score":999.0,"_x":')
    tampered.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises((ReplayMismatchError, ValueError)):
        ReplayPlayer.verify(factory, tampered)


def test_evaluator_runs_policies_and_computes_cis(tmp_path: Path) -> None:
    evaluator = Evaluator()
    report = evaluator.evaluate(
        env_factory=lambda rp: _ToyEnv(replay_path=rp),
        policies_factory=lambda aids: {
            aid: _FixedActionPolicy(2 if aid == "agent_00" else 1) for aid in aids
        },
        seeds=[1, 2, 3],
        difficulties=[1, 2],
        num_agents=3,
        replay_dir=tmp_path / "replays",
    )
    assert report.num_episodes == 6
    assert set(report.by_difficulty.keys()) == {1, 2}
    assert report.team_score.mean >= 3.0
    assert report.team_score.ci95_low <= report.team_score.mean <= report.team_score.ci95_high
    for ep in report.episodes:
        assert ep.replay_digest is not None
        assert (tmp_path / "replays" / f"d{ep.difficulty}_s{ep.seed}_n3.jsonl").exists()
