"""Microscopic queue and signal-phase traffic simulator for GridLockEnv."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from quorum_arena.core.scenario import Scenario, canonical_digest
from quorum_arena.core.types import AgentID, canonical_agent_ids
from quorum_arena.envs.gridlock.scenario import DIRS


@dataclass
class TrafficEngineState:
    """Authoritative internal simulator state read by GridLockScorer."""

    queues: dict[AgentID, dict[str, int]]
    phases: dict[AgentID, int]
    phase_timers: dict[AgentID, int]
    clearance_remaining: dict[AgentID, int]
    active_incidents: dict[AgentID, bool]
    total_spawned: int
    total_exited: int
    total_wait_ticks: int
    spillback_events: int
    discharged_per_agent: dict[AgentID, int]
    step_count: int
    step_discharged: int = 0
    step_queue_sum: int = 0
    fixed_baseline_cache: dict[str, float] = field(default_factory=dict)
    donothing_baseline_cache: dict[str, float] = field(default_factory=dict)

    def digest(self) -> str:
        return canonical_digest(
            {
                "queues": self.queues,
                "phases": self.phases,
                "total_spawned": self.total_spawned,
                "total_exited": self.total_exited,
                "total_wait_ticks": self.total_wait_ticks,
                "spillback_events": self.spillback_events,
                "step_count": self.step_count,
            }
        )


class TrafficEngine:
    """Deterministic queue-based multi-intersection traffic simulator."""

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario
        self.agent_ids = canonical_agent_ids(scenario.num_agents)
        spec = scenario.spec
        self.downstream: dict[AgentID, dict[str, str | None]] = spec["downstream"]
        self.neighbors: dict[AgentID, list[AgentID]] = spec["neighbors"]
        self.link_capacity = int(spec["link_capacity"])
        self.discharge_rate = int(spec["discharge_rate"])
        self.min_green_steps = int(spec["min_green_steps"])
        self.clearance_steps = int(spec["clearance_steps"])
        self.arrivals: list[list[list[int]]] = spec["arrivals"]
        self.incidents: list[dict[str, Any]] = spec["incidents"]

        self.state = TrafficEngineState(
            queues={aid: {d: 0 for d in DIRS} for aid in self.agent_ids},
            phases={aid: 0 for aid in self.agent_ids},  # 0=NS_GREEN, 1=EW_GREEN
            phase_timers={aid: 0 for aid in self.agent_ids},
            clearance_remaining={aid: 0 for aid in self.agent_ids},
            active_incidents={aid: False for aid in self.agent_ids},
            total_spawned=0,
            total_exited=0,
            total_wait_ticks=0,
            spillback_events=0,
            discharged_per_agent={aid: 0 for aid in self.agent_ids},
            step_count=0,
        )

    def step(self, actions: dict[AgentID, int]) -> tuple[dict[AgentID, float], float]:
        """Advance traffic simulator by one discrete tick."""
        t = self.state.step_count
        if t >= self.scenario.max_steps:
            return {aid: 0.0 for aid in self.agent_ids}, 0.0

        # 1. Update active incidents for step t
        for aid in self.agent_ids:
            self.state.active_incidents[aid] = False
        inc_divisors: dict[AgentID, int] = {aid: 1 for aid in self.agent_ids}
        for inc in self.incidents:
            if int(inc["start_step"]) <= t < int(inc["end_step"]):
                aid = str(inc["agent_id"])
                self.state.active_incidents[aid] = True
                inc_divisors[aid] = max(1, int(inc["capacity_divisor"]))

        # 2. Spawn boundary arrivals into incoming queues.
        # Boundary entry approaches admit all scenario demand (never silently drop
        # vehicles from total_spawned), while internal links enforce link_capacity spillback.
        step_arr = self.arrivals[t]
        for idx, aid in enumerate(self.agent_ids):
            for d_idx, d in enumerate(DIRS):
                arr = int(step_arr[idx][d_idx])
                if arr > 0:
                    if self.state.queues[aid][d] >= self.link_capacity:
                        self.state.spillback_events += 1
                    self.state.queues[aid][d] += arr
                    self.state.total_spawned += arr

        # 3. Apply signal phase transitions with min-green and clearance constraints
        for aid in self.agent_ids:
            target_phase = int(actions[aid])
            if self.state.clearance_remaining[aid] > 0:
                self.state.clearance_remaining[aid] -= 1
            elif target_phase != self.state.phases[aid]:
                if self.state.phase_timers[aid] >= self.min_green_steps:
                    self.state.phases[aid] = target_phase
                    self.state.phase_timers[aid] = 0
                    self.state.clearance_remaining[aid] = self.clearance_steps
                else:
                    self.state.phase_timers[aid] += 1
            else:
                self.state.phase_timers[aid] += 1

        # 4. Compute discharges synchronously into downstream links or exits
        transfers: list[tuple[AgentID, str, int]] = []
        step_discharged_map: dict[AgentID, int] = {aid: 0 for aid in self.agent_ids}

        for aid in self.agent_ids:
            if self.state.clearance_remaining[aid] > 0:
                continue
            green_dirs = ("N", "S") if self.state.phases[aid] == 0 else ("E", "W")
            cap = max(1, self.discharge_rate // inc_divisors[aid])
            for d in green_dirs:
                avail = self.state.queues[aid][d]
                want = min(avail, cap)
                if want <= 0:
                    continue
                nxt = self.downstream[aid][d]
                if nxt is None:
                    self.state.queues[aid][d] -= want
                    self.state.total_exited += want
                    self.state.discharged_per_agent[aid] += want
                    step_discharged_map[aid] += want
                else:
                    # Check downstream free capacity
                    room = max(0, self.link_capacity - self.state.queues[nxt][d])
                    moved = min(want, room)
                    if moved < want:
                        self.state.spillback_events += 1
                    if moved > 0:
                        self.state.queues[aid][d] -= moved
                        transfers.append((nxt, d, moved))
                        self.state.discharged_per_agent[aid] += moved
                        step_discharged_map[aid] += moved

        for dst, d, moved in transfers:
            self.state.queues[dst][d] += moved

        # 5. Accumulate vehicle delay ticks for remaining queued vehicles
        step_queue_sum = 0
        reward_ind: dict[AgentID, float] = {}
        for aid in self.agent_ids:
            q_sum = sum(self.state.queues[aid].values())
            step_queue_sum += q_sum
            reward_ind[aid] = float(step_discharged_map[aid]) - 0.05 * float(q_sum)

        self.state.total_wait_ticks += step_queue_sum
        self.state.step_discharged = sum(step_discharged_map.values())
        self.state.step_queue_sum = step_queue_sum
        self.state.step_count += 1

        reward_team = float(self.state.step_discharged) - 0.05 * float(step_queue_sum)
        return reward_ind, reward_team
