"""GridLockEnv: Cooperative multi-agent traffic signal control environment."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from quorum_arena.core.base_env import BaseMultiAgentEnv
from quorum_arena.core.comm import CommConfig, CommTopology, Message
from quorum_arena.core.scenario import Scenario, ScenarioGenerator
from quorum_arena.core.scorer import Scorer
from quorum_arena.core.types import AgentID, InvalidActionError, RewardMode
from quorum_arena.envs.gridlock.baseline import run_donothing_baseline, run_fixed_time_baseline
from quorum_arena.envs.gridlock.engine import TrafficEngine, TrafficEngineState
from quorum_arena.envs.gridlock.scenario import DIRS, GridLockScenarioGenerator
from quorum_arena.envs.gridlock.scorer import GridLockScorer


class GridLockEnv(BaseMultiAgentEnv):
    """Cooperative traffic intersection control with partial observability and neighbor comms."""

    env_name = "gridlock"

    def __init__(
        self,
        *,
        reward_mode: RewardMode = RewardMode.TEAM,
        reward_alpha: float = 0.5,
        comm_config: CommConfig | None = None,
        replay_path: Path | None = None,
    ) -> None:
        effective_comm = comm_config or CommConfig(
            enabled=True,
            max_messages_per_step=1,
            max_bytes_per_message=64,
            topology=CommTopology.NEIGHBORS,
            latency_steps=1,
        )
        super().__init__(
            reward_mode=reward_mode,
            reward_alpha=reward_alpha,
            comm_config=effective_comm,
            replay_path=replay_path,
        )
        self._gen = GridLockScenarioGenerator()
        self._scorer = GridLockScorer()
        self._engine: TrafficEngine | None = None
        self._inbox: dict[AgentID, list[Message]] = {}
        self._fixed_baseline: dict[str, float] = {}
        self._donothing_baseline: dict[str, float] = {}
        self._act_space = gym.spaces.Discrete(2)
        self._obs_space = gym.spaces.Box(
            low=-1000.0, high=1000.0, shape=(14,), dtype=np.float32
        )

    def _get_scenario_generator(self) -> ScenarioGenerator:
        return self._gen

    def _get_scorer(self) -> Scorer:
        return self._scorer

    def _reset_engine(
        self,
        scenario: Scenario,
        rng: np.random.Generator,
        options: dict[str, Any] | None,
    ) -> None:
        self._engine = TrafficEngine(scenario)
        self._fixed_baseline = run_fixed_time_baseline(scenario)
        self._donothing_baseline = run_donothing_baseline(scenario)
        self._engine.state.fixed_baseline_cache = self._fixed_baseline
        self._engine.state.donothing_baseline_cache = self._donothing_baseline
        self._inbox = {aid: [] for aid in self._agent_ids}

    def _validate_action(self, agent_id: AgentID, action: Any) -> int:
        if isinstance(action, bool) or not isinstance(action, int | np.integer):
            raise InvalidActionError(f"{agent_id}: expected int action in {{0, 1}}, got {action!r}")
        val = int(action)
        if val not in (0, 1):
            raise InvalidActionError(f"{agent_id}: action {val} out of bounds {{0, 1}}")
        return val

    def _apply_actions(
        self, actions: dict[AgentID, Any]
    ) -> tuple[dict[AgentID, float], float, float]:
        assert self._engine is not None
        r_ind, r_team = self._engine.step({aid: int(actions[aid]) for aid in self._agent_ids})
        fixed_step_avg = self._fixed_baseline["total_reward"] / float(self.scenario.max_steps)
        return r_ind, r_team, r_team - fixed_step_avg

    def _check_terminations(self) -> tuple[dict[AgentID, bool], dict[AgentID, bool]]:
        return (
            {aid: False for aid in self._agent_ids},
            {aid: False for aid in self._agent_ids},
        )

    def _build_observations(
        self, incoming_messages: dict[AgentID, list[Message]]
    ) -> dict[AgentID, np.ndarray[Any, np.dtype[np.float32]]]:
        assert self._engine is not None
        self._inbox = incoming_messages
        st = self._engine.state
        cap = float(max(1, self._engine.link_capacity))
        obs: dict[AgentID, np.ndarray[Any, np.dtype[np.float32]]] = {}

        for aid in self._agent_ids:
            q_local = [float(st.queues[aid][d]) for d in DIRS]
            out_occ: list[float] = []
            for d in DIRS:
                nxt = self._engine.downstream[aid][d]
                out_occ.append(0.0 if nxt is None else float(st.queues[nxt][d]) / cap)

            msgs = incoming_messages.get(aid, [])
            msg_count = float(len(msgs))
            # Parse optional numeric pressure cue if neighbor sent an integer/float payload
            msg_pressure = 0.0
            for m in msgs:
                with contextlib.suppress(ValueError):
                    msg_pressure += float(m.payload.strip())

            vec = np.array(
                [
                    *q_local,
                    *out_occ,
                    float(st.phases[aid]),
                    1.0 if st.clearance_remaining[aid] > 0 else 0.0,
                    float(st.phase_timers[aid]),
                    1.0 if st.active_incidents[aid] else 0.0,
                    msg_count,
                    msg_pressure,
                ],
                dtype=np.float32,
            )
            obs[aid] = vec
        return obs

    def _build_infos(self) -> dict[AgentID, dict[str, Any]]:
        assert self._engine is not None
        st = self._engine.state
        return {
            aid: {
                "messages": [m.to_dict() for m in self._inbox.get(aid, [])],
                "neighbors": list(self._engine.neighbors[aid]),
                "phase": st.phases[aid],
                "phase_timer": st.phase_timers[aid],
                "in_clearance": st.clearance_remaining[aid] > 0,
                "local_incident": st.active_incidents[aid],
                "local_queues": dict(st.queues[aid]),
            }
            for aid in self._agent_ids
        }

    def _can_communicate(self, sender: AgentID, recipient: AgentID) -> bool:
        if self._engine is None:
            return False
        return recipient in self._engine.neighbors.get(sender, [])

    def _get_engine_state(self) -> TrafficEngineState:
        assert self._engine is not None
        return self._engine.state

    def get_public_state(self) -> dict[str, Any]:
        assert self._engine is not None
        return {
            "env_name": self.env_name,
            "step": self._step_count,
            "max_steps": self.scenario.max_steps,
            "num_agents": len(self._agent_ids),
            "difficulty": self.scenario.difficulty,
            "neighbors": dict(self._engine.neighbors),
        }

    def action_space(self, agent_id: AgentID) -> gym.Space[Any]:
        return self._act_space

    def observation_space(self, agent_id: AgentID) -> gym.Space[Any]:
        return self._obs_space
