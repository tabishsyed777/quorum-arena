"""Grid search, sensing, energy, and quorum-pickup engine for BeaconEnv."""

from __future__ import annotations

from dataclasses import dataclass, field

from quorum_arena.core.scenario import Scenario, canonical_digest
from quorum_arena.core.types import AgentID, canonical_agent_ids

ACTION_DELTAS: dict[int, tuple[int, int]] = {
    0: (0, 0),   # STAY
    1: (-1, 0),  # MOVE_N
    2: (1, 0),   # MOVE_S
    3: (0, 1),   # MOVE_E
    4: (0, -1),  # MOVE_W
}


@dataclass
class BeaconItem:
    """Internal state of a single beacon target."""

    beacon_id: int
    pos: tuple[int, int]
    required_agents: int
    value: float
    carrier: AgentID | None = None
    delivered: bool = False


@dataclass
class BeaconEngineState:
    """Authoritative internal engine state read by BeaconScorer."""

    agent_positions: dict[AgentID, tuple[int, int]]
    agent_energy: dict[AgentID, int]
    agent_carrying: dict[AgentID, int | None]
    beacons: list[BeaconItem]
    total_energy_used: int
    delivered_value: float
    delivered_count: int
    delivered_by_agent: dict[AgentID, float]
    step_count: int
    discovered_beacons: set[int] = field(default_factory=set)

    def digest(self) -> str:
        return canonical_digest(
            {
                "agent_positions": {k: list(v) for k, v in sorted(self.agent_positions.items())},
                "agent_energy": self.agent_energy,
                "agent_carrying": self.agent_carrying,
                "beacons": [
                    {
                        "id": b.beacon_id,
                        "pos": list(b.pos),
                        "carrier": b.carrier,
                        "delivered": b.delivered,
                    }
                    for b in self.beacons
                ],
                "total_energy_used": self.total_energy_used,
                "delivered_value": self.delivered_value,
                "step_count": self.step_count,
            }
        )


class BeaconEngine:
    """Deterministic grid exploration, quorum extraction, and delivery simulator."""

    def __init__(self, scenario: Scenario, sense_range_override: int | None = None) -> None:
        self.scenario = scenario
        self.agent_ids = canonical_agent_ids(scenario.num_agents)
        spec = scenario.spec
        self.grid_h = int(spec["grid_h"])
        self.grid_w = int(spec["grid_w"])
        self.depot: tuple[int, int] = (int(spec["depot"][0]), int(spec["depot"][1]))
        self.walls: set[tuple[int, int]] = {(int(w[0]), int(w[1])) for w in spec["walls"]}
        self.sense_range = (
            int(sense_range_override)
            if sense_range_override is not None
            else int(spec["sense_range"])
        )
        self.max_energy = int(spec["max_energy"])

        beacons = [
            BeaconItem(
                beacon_id=int(b["id"]),
                pos=(int(b["pos"][0]), int(b["pos"][1])),
                required_agents=int(b["required_agents"]),
                value=float(b["value"]),
            )
            for b in spec["beacons"]
        ]
        self.state = BeaconEngineState(
            agent_positions={
                aid: (int(spec["agent_spawns"][aid][0]), int(spec["agent_spawns"][aid][1]))
                for aid in self.agent_ids
            },
            agent_energy={aid: self.max_energy for aid in self.agent_ids},
            agent_carrying={aid: None for aid in self.agent_ids},
            beacons=beacons,
            total_energy_used=0,
            delivered_value=0.0,
            delivered_count=0,
            delivered_by_agent={aid: 0.0 for aid in self.agent_ids},
            step_count=0,
        )
        self._mark_visible_discoveries()

    def _mark_visible_discoveries(self) -> list[int]:
        newly_discovered: list[int] = []
        for b in self.state.beacons:
            if b.delivered or b.carrier is not None or b.beacon_id in self.state.discovered_beacons:
                continue
            for aid in self.agent_ids:
                ar, ac = self.state.agent_positions[aid]
                if max(abs(ar - b.pos[0]), abs(ac - b.pos[1])) <= self.sense_range:
                    self.state.discovered_beacons.add(b.beacon_id)
                    newly_discovered.append(b.beacon_id)
                    break
        return newly_discovered

    def step(self, actions: dict[AgentID, int]) -> tuple[dict[AgentID, float], float]:
        """Advance positions, energy, pickups, and deliveries by one step."""
        r_ind: dict[AgentID, float] = {aid: 0.0 for aid in self.agent_ids}
        r_team = 0.0

        # 1. Movement & energy consumption
        for aid in self.agent_ids:
            act = int(actions[aid])
            if act == 0 or self.state.agent_energy[aid] <= 0:
                continue

            self.state.agent_energy[aid] -= 1
            self.state.total_energy_used += 1
            r_ind[aid] -= 0.05
            r_team -= 0.05

            if act in ACTION_DELTAS:
                dr, dc = ACTION_DELTAS[act]
                r, c = self.state.agent_positions[aid]
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.grid_h and 0 <= nc < self.grid_w and (nr, nc) not in self.walls:
                    self.state.agent_positions[aid] = (nr, nc)
                    carried_id = self.state.agent_carrying[aid]
                    if carried_id is not None:
                        self.state.beacons[carried_id].pos = (nr, nc)

        # 2. Pickups (action == 5): light beacons require 1 agent; quorum beacons require >= req
        pickup_agents = [
            aid
            for aid in self.agent_ids
            if int(actions[aid]) == 5
            and self.state.agent_carrying[aid] is None
            and self.state.agent_energy[aid] >= 0
        ]
        for b in self.state.beacons:
            if b.delivered or b.carrier is not None:
                continue
            # Count all agents currently adjacent/co-located (dist <= 1) and attempting or supporting
            co_located = [
                aid
                for aid in self.agent_ids
                if max(
                    abs(self.state.agent_positions[aid][0] - b.pos[0]),
                    abs(self.state.agent_positions[aid][1] - b.pos[1]),
                )
                <= 1
            ]
            active_pickers = [aid for aid in pickup_agents if aid in co_located]
            if active_pickers and len(co_located) >= b.required_agents:
                carrier = active_pickers[0]
                b.carrier = carrier
                b.pos = self.state.agent_positions[carrier]
                self.state.agent_carrying[carrier] = b.beacon_id
                pickup_agents.remove(carrier)
                r_ind[carrier] += 2.0
                r_team += 2.0

        # 3. Drop-offs (action == 6) on depot cell
        for aid in self.agent_ids:
            if int(actions[aid]) == 6 and self.state.agent_carrying[aid] is not None:
                ar, ac = self.state.agent_positions[aid]
                if max(abs(ar - self.depot[0]), abs(ac - self.depot[1])) <= 1:
                    bid = self.state.agent_carrying[aid]
                    assert bid is not None
                    b = self.state.beacons[bid]
                    b.delivered = True
                    b.carrier = None
                    b.pos = self.depot
                    self.state.agent_carrying[aid] = None
                    self.state.delivered_value += b.value
                    self.state.delivered_count += 1
                    self.state.delivered_by_agent[aid] += b.value
                    r_ind[aid] += b.value
                    r_team += b.value

        # 4. Discovery reward & step time penalty
        newly = self._mark_visible_discoveries()
        if newly:
            r_team += 0.5 * float(len(newly))

        self.state.step_count += 1
        time_pen = float(self.scenario.spec["time_cost_per_step"])
        r_team -= time_pen
        for aid in self.agent_ids:
            r_ind[aid] -= time_pen / float(len(self.agent_ids))

        return r_ind, r_team

    def all_delivered(self) -> bool:
        return all(b.delivered for b in self.state.beacons)

    def all_out_of_energy(self) -> bool:
        return all(self.state.agent_energy[aid] <= 0 for aid in self.agent_ids)
