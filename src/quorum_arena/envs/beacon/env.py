"""BeaconEnv: Cooperative search and delivery under partial observability."""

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
from quorum_arena.envs.beacon.engine import BeaconEngine, BeaconEngineState
from quorum_arena.envs.beacon.scenario import BeaconScenarioGenerator
from quorum_arena.envs.beacon.scorer import BeaconScorer

# 5x5 local crop * 4 channels + 7 self features + 4 comm features = 111
OBS_DIM = 111


class BeaconEnv(BaseMultiAgentEnv):
    """Multi-agent search and delivery with limited sensing and an explicit comm switch."""

    env_name = "beacon"

    def __init__(
        self,
        *,
        reward_mode: RewardMode = RewardMode.TEAM,
        reward_alpha: float = 0.5,
        comm_config: CommConfig | None = None,
        sense_range_override: int | None = None,
        replay_path: Path | None = None,
    ) -> None:
        effective_comm = comm_config or CommConfig(
            enabled=True,
            max_messages_per_step=1,
            max_bytes_per_message=64,
            topology=CommTopology.ALL_TO_ALL,
            latency_steps=1,
        )
        super().__init__(
            reward_mode=reward_mode,
            reward_alpha=reward_alpha,
            comm_config=effective_comm,
            replay_path=replay_path,
        )
        self._sense_range_override = sense_range_override
        self._gen = BeaconScenarioGenerator()
        self._scorer = BeaconScorer()
        self._engine: BeaconEngine | None = None
        self._inbox: dict[AgentID, list[Message]] = {}
        self._act_space = gym.spaces.Discrete(7)
        self._obs_space = gym.spaces.Box(
            low=-10.0, high=50.0, shape=(OBS_DIM,), dtype=np.float32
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
        override = self._sense_range_override
        if options and "sense_range" in options:
            override = int(options["sense_range"])
        self._engine = BeaconEngine(scenario, sense_range_override=override)
        self._inbox = {aid: [] for aid in self._agent_ids}

    def _validate_action(self, agent_id: AgentID, action: Any) -> int:
        if isinstance(action, bool) or not isinstance(action, int | np.integer):
            raise InvalidActionError(f"{agent_id}: expected int action in [0, 6], got {action!r}")
        val = int(action)
        if not (0 <= val <= 6):
            raise InvalidActionError(f"{agent_id}: action {val} out of bounds [0, 6]")
        return val

    def _apply_actions(
        self, actions: dict[AgentID, Any]
    ) -> tuple[dict[AgentID, float], float, float]:
        assert self._engine is not None
        r_ind, r_team = self._engine.step({aid: int(actions[aid]) for aid in self._agent_ids})
        donothing_step = -float(self.scenario.spec["time_cost_per_step"])
        return r_ind, r_team, r_team - donothing_step

    def _check_terminations(self) -> tuple[dict[AgentID, bool], dict[AgentID, bool]]:
        assert self._engine is not None
        done = self._engine.all_delivered() or self._engine.all_out_of_energy()
        return {aid: done for aid in self._agent_ids}, {aid: False for aid in self._agent_ids}

    def _can_communicate(self, sender: AgentID, recipient: AgentID) -> bool:
        if self._engine is None:
            return False
        if self._comm_config.topology == CommTopology.SPATIAL_RANGE:
            r1, c1 = self._engine.state.agent_positions[sender]
            r2, c2 = self._engine.state.agent_positions[recipient]
            dist = float(abs(r1 - r2) + abs(c1 - c2))
            limit = self._comm_config.comm_range if self._comm_config.comm_range is not None else 0.0
            return dist <= limit
        return True

    def _build_observations(
        self, incoming_messages: dict[AgentID, list[Message]]
    ) -> dict[AgentID, np.ndarray[Any, np.dtype[np.float32]]]:
        assert self._engine is not None
        self._inbox = incoming_messages
        st = self._engine.state
        s_range = self._engine.sense_range
        h, w = float(self._engine.grid_h), float(self._engine.grid_w)
        active_beacons = {
            b.pos: b
            for b in st.beacons
            if not b.delivered and b.carrier is None
        }
        obs: dict[AgentID, np.ndarray[Any, np.dtype[np.float32]]] = {}

        for aid in self._agent_ids:
            ar, ac = st.agent_positions[aid]
            patch: list[float] = []
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    if max(abs(dr), abs(dc)) > s_range:
                        patch.extend([-1.0, -1.0, -1.0, -1.0])
                        continue
                    nr, nc = ar + dr, ac + dc
                    if not (0 <= nr < self._engine.grid_h and 0 <= nc < self._engine.grid_w):
                        patch.extend([1.0, 0.0, 0.0, 0.0])
                    else:
                        is_wall = 1.0 if (nr, nc) in self._engine.walls else 0.0
                        is_depot = 1.0 if (nr, nc) == self._engine.depot else 0.0
                        beacon = active_beacons.get((nr, nc))
                        b_val = float(beacon.required_agents) if beacon is not None else 0.0
                        other_cnt = sum(
                            1.0
                            for o_aid in self._agent_ids
                            if o_aid != aid and st.agent_positions[o_aid] == (nr, nc)
                        )
                        patch.extend([is_wall, is_depot, b_val, other_cnt])

            carrying = 1.0 if st.agent_carrying[aid] is not None else 0.0
            depot_dr = float(self._engine.depot[0] - ar) / h
            depot_dc = float(self._engine.depot[1] - ac) / w

            # Parse first valid "B:<r>,<c>" beacon coordinate message in inbox
            msgs = incoming_messages.get(aid, [])
            has_msg = 0.0
            msg_dr = 0.0
            msg_dc = 0.0
            for m in msgs:
                if m.payload.startswith("B:"):
                    with contextlib.suppress(ValueError, IndexError):
                        parts = m.payload[2:].split(",")
                        tr, tc = int(parts[0]), int(parts[1])
                        has_msg = 1.0
                        msg_dr = float(tr - ar) / h
                        msg_dc = float(tc - ac) / w
                        break

            vec = np.array(
                [
                    *patch,
                    float(ar) / h,
                    float(ac) / w,
                    float(st.agent_energy[aid]) / float(self._engine.max_energy),
                    carrying,
                    depot_dr,
                    depot_dc,
                    float(self._step_count) / float(self.scenario.max_steps),
                    has_msg,
                    msg_dr,
                    msg_dc,
                    float(len(msgs)),
                ],
                dtype=np.float32,
            )
            obs[aid] = vec
        return obs

    def _build_infos(self) -> dict[AgentID, dict[str, Any]]:
        assert self._engine is not None
        st = self._engine.state
        s_range = self._engine.sense_range
        infos: dict[AgentID, dict[str, Any]] = {}
        for aid in self._agent_ids:
            ar, ac = st.agent_positions[aid]
            visible_beacons = [
                {
                    "id": b.beacon_id,
                    "pos": list(b.pos),
                    "required_agents": b.required_agents,
                }
                for b in st.beacons
                if not b.delivered
                and b.carrier is None
                and max(abs(b.pos[0] - ar), abs(b.pos[1] - ac)) <= s_range
            ]
            infos[aid] = {
                "messages": [m.to_dict() for m in self._inbox.get(aid, [])],
                "pos": [ar, ac],
                "depot": list(self._engine.depot),
                "grid_shape": [self._engine.grid_h, self._engine.grid_w],
                "energy": st.agent_energy[aid],
                "carrying": st.agent_carrying[aid],
                "sense_range": s_range,
                "visible_beacons": visible_beacons,
                "comm_enabled": self._comm_config.enabled,
            }
        return infos

    def _get_engine_state(self) -> BeaconEngineState:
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
            "grid_shape": [self._engine.grid_h, self._engine.grid_w],
            "depot": list(self._engine.depot),
            "comm_enabled": self._comm_config.enabled,
        }

    def action_space(self, agent_id: AgentID) -> gym.Space[Any]:
        return self._act_space

    def observation_space(self, agent_id: AgentID) -> gym.Space[Any]:
        return self._obs_space
