"""Public-observation-only heuristic / oracle baseline policies for all three environments."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from quorum_arena.core.scenario import make_rng
from quorum_arena.core.types import AgentID
from quorum_arena.envs.bazaar.solver import myopic_best_response_action


class GridLockHeuristicPolicy:
    """Adaptive max-pressure signal controller using ONLY local public observations."""

    def __init__(self, use_comm: bool = True) -> None:
        self._use_comm = use_comm
        self._agent_id: AgentID = "agent_00"

    def reset(self, agent_id: AgentID, scenario_public: dict[str, Any]) -> None:
        self._agent_id = agent_id

    def act(
        self,
        observation: Any,
        action_space: gym.Space[Any],
        info: dict[str, Any],
    ) -> Any:
        vec = np.asarray(observation, dtype=np.float32)
        cur_phase = round(float(vec[8]))
        ns_q = float(vec[0] + vec[1]) * (1.0 - 0.25 * float(vec[4] + vec[5]))
        ew_q = float(vec[2] + vec[3]) * (1.0 - 0.25 * float(vec[6] + vec[7]))

        # Incorporate neighbor pressure message nudge if available
        msg_pressure = float(vec[13]) * 0.1
        if cur_phase == 0:
            action = 1 if (ns_q < 1.0 and ew_q >= 1.0) or (ew_q > ns_q + 3.0 + msg_pressure) else 0
        else:
            action = 0 if (ew_q < 1.0 and ns_q >= 1.0) or (ns_q > ew_q + 3.0 + msg_pressure) else 1

        if self._use_comm:
            total_q = float(np.sum(vec[:4]))
            return {
                "action": action,
                "comm": {"recipient": "broadcast", "payload": f"{total_q:.1f}"},
            }
        return action


class BazaarHeuristicPolicy:
    """Myopic utility-maximizing trader using ONLY own valuation and public order book."""

    def __init__(self, seed: int = 0) -> None:
        self._seed = seed
        self._agent_id: AgentID = "agent_00"
        self._rng = make_rng(seed, "bazaar_heuristic")

    def reset(self, agent_id: AgentID, scenario_public: dict[str, Any]) -> None:
        self._agent_id = agent_id
        self._rng = make_rng(self._seed, agent_id, int(scenario_public.get("difficulty", 1)))

    def act(
        self,
        observation: Any,
        action_space: gym.Space[Any],
        info: dict[str, Any],
    ) -> int:
        return myopic_best_response_action(
            agent_id=self._agent_id,
            inventory=info["inventory"],
            cash=int(info["cash"]),
            marginal_values=info["marginal_values"],
            synergy=info.get("synergy"),
            visible_orders=info["visible_orders"],
            rng=self._rng,
        )


def _move_toward(cur: list[int], target: list[int]) -> int:
    dr = target[0] - cur[0]
    dc = target[1] - cur[1]
    if abs(dr) + abs(dc) == 0:
        return 0
    if abs(dr) >= abs(dc):
        return 2 if dr > 0 else 1
    return 3 if dc > 0 else 4


class BeaconHeuristicPolicy:
    """Public-observation-only search, quorum coordination, and delivery policy."""

    def __init__(self, seed: int = 0, use_comm: bool = True) -> None:
        self._seed = seed
        self._use_comm = use_comm
        self._agent_id: AgentID = "agent_00"
        self._rng = make_rng(seed, "beacon_heuristic")
        self._goal: list[int] = [1, 1]
        self._shared_target: list[int] | None = None
        self._prev_pos: list[int] | None = None
        self._step = 0

    def reset(self, agent_id: AgentID, scenario_public: dict[str, Any]) -> None:
        self._agent_id = agent_id
        self._rng = make_rng(self._seed, agent_id, int(scenario_public.get("difficulty", 1)))
        gh, gw = scenario_public.get("grid_shape", [8, 8])
        idx = int(agent_id.split("_")[1])
        corners = [[1, 1], [1, gw - 2], [gh - 2, 1], [gh - 2, gw - 2]]
        self._goal = list(corners[idx % len(corners)])
        self._shared_target = None
        self._prev_pos = None
        self._step = 0

    def act(
        self,
        observation: Any,
        action_space: gym.Space[Any],
        info: dict[str, Any],
    ) -> Any:
        self._step += 1
        pos: list[int] = list(info["pos"])
        depot: list[int] = list(info["depot"])
        gh, gw = info["grid_shape"]
        vis: list[dict[str, Any]] = info.get("visible_beacons", [])

        if self._use_comm:
            for m in info.get("messages", []):
                payload = str(m.get("payload", ""))
                if payload.startswith("B:"):
                    parts = payload[2:].split(",")
                    if len(parts) == 2:
                        self._shared_target = [int(parts[0]), int(parts[1])]

        if info.get("carrying") is not None:
            if max(abs(pos[0] - depot[0]), abs(pos[1] - depot[1])) <= 1:
                act = 6
            else:
                act = _move_toward(pos, depot)
                if self._prev_pos == pos and self._step > 1:
                    act = int(self._rng.integers(1, 5))
            self._prev_pos = pos
            return act

        if vis:
            b = vis[0]
            bpos = list(b["pos"])
            dist = max(abs(pos[0] - bpos[0]), abs(pos[1] - bpos[1]))
            act = 5 if dist <= 1 else _move_toward(pos, bpos)
            self._prev_pos = pos
            if self._use_comm and int(b.get("required_agents", 1)) >= 2:
                return {
                    "action": act,
                    "comm": {"recipient": "broadcast", "payload": f"B:{bpos[0]},{bpos[1]}"},
                }
            return act

        target = (
            self._shared_target
            if (self._use_comm and self._shared_target is not None)
            else self._goal
        )
        if max(abs(pos[0] - target[0]), abs(pos[1] - target[1])) <= 1:
            self._goal = [int(self._rng.integers(0, gh)), int(self._rng.integers(0, gw))]
            if self._shared_target == target:
                self._shared_target = None
            target = self._goal

        act = _move_toward(pos, target)
        if self._prev_pos == pos and self._step > 1:
            act = int(self._rng.integers(1, 5))
        self._prev_pos = pos
        return act
