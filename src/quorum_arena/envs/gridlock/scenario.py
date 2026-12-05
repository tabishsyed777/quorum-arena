"""Procedural road layout, demand trace, and incident generator for GridLockEnv."""

from __future__ import annotations

import math
from typing import Any

from quorum_arena.core.scenario import Scenario, ScenarioGenerator, make_rng
from quorum_arena.core.types import canonical_agent_ids

DIRS: tuple[str, ...] = ("N", "S", "E", "W")
DIR_OFFSETS: dict[str, tuple[int, int]] = {
    "N": (-1, 0),
    "S": (1, 0),
    "E": (0, 1),
    "W": (0, -1),
}


class GridLockScenarioGenerator(ScenarioGenerator):
    """Generates procedural traffic grids, demand waves, and timed incidents."""

    def generate(self, seed: int, difficulty: int, num_agents: int) -> Scenario:
        rng = make_rng(seed, "gridlock", difficulty, num_agents)
        agent_ids = canonical_agent_ids(num_agents)

        cols = math.ceil(math.sqrt(num_agents))
        rows = math.ceil(num_agents / cols)
        coords: dict[str, tuple[int, int]] = {}
        coord_to_agent: dict[tuple[int, int], str] = {}
        for idx, aid in enumerate(agent_ids):
            r, c = divmod(idx, cols)
            coords[aid] = (r, c)
            coord_to_agent[(r, c)] = aid

        # Build directed adjacency: neighbor[aid][dir] = upstream/downstream neighbor or None
        downstream: dict[str, dict[str, str | None]] = {}
        neighbors_map: dict[str, list[str]] = {}
        for aid in agent_ids:
            r, c = coords[aid]
            adj: dict[str, str | None] = {}
            nbrs: list[str] = []
            # Vehicle entering from North moves South toward (r+1, c)
            move_map = {"N": (1, 0), "S": (-1, 0), "E": (0, -1), "W": (0, 1)}
            for d, (dr, dc) in move_map.items():
                nxt = coord_to_agent.get((r + dr, c + dc))
                adj[d] = nxt
                if nxt is not None and nxt not in nbrs:
                    nbrs.append(nxt)
            # Also add undirected graph adjacency for CommChannel
            for _d, (dr, dc) in DIR_OFFSETS.items():
                nbr = coord_to_agent.get((r + dr, c + dc))
                if nbr is not None and nbr not in nbrs:
                    nbrs.append(nbr)
            downstream[aid] = adj
            neighbors_map[aid] = sorted(nbrs)

        max_steps = 35 + difficulty * 5
        link_capacity = max(6, 18 - difficulty * 2)
        discharge_rate = 3 if difficulty <= 2 else 2

        # Procedural demand arrivals: shape [max_steps, num_agents, 4]
        # Only boundary approaches (where no upstream intersection feeds them) spawn vehicles.
        has_upstream: dict[str, dict[str, bool]] = {
            aid: {d: False for d in DIRS} for aid in agent_ids
        }
        for src in agent_ids:
            for d in DIRS:
                dst = downstream[src][d]
                if dst is not None:
                    has_upstream[dst][d] = True

        base_rate = 0.45 + 0.16 * difficulty
        arrivals: list[list[list[int]]] = []
        for t in range(max_steps):
            step_arrivals: list[list[int]] = []
            # Directional tidal wave that shifts from NS to EW mid-episode on difficulty >= 2
            wave_ns = 1.0 + (0.6 if (difficulty >= 2 and t < max_steps // 2) else 0.0)
            wave_ew = 1.0 + (0.7 if (difficulty >= 2 and t >= max_steps // 2) else 0.0)
            for aid in agent_ids:
                agent_arr: list[int] = []
                for d in DIRS:
                    if has_upstream[aid][d]:
                        agent_arr.append(0)
                    else:
                        lam = base_rate * (wave_ns if d in ("N", "S") else wave_ew)
                        count = int(rng.poisson(lam))
                        agent_arr.append(min(count, 4))
                step_arrivals.append(agent_arr)
            arrivals.append(step_arrivals)

        # Incidents: timed intersection capacity reductions on difficulty >= 3
        num_incidents = 0 if difficulty <= 2 else min(num_agents, difficulty - 2)
        incidents: list[dict[str, Any]] = []
        if num_incidents > 0:
            chosen = rng.choice(len(agent_ids), size=num_incidents, replace=False)
            for idx in sorted(int(x) for x in chosen):
                start_t = int(rng.integers(5, max(6, max_steps // 2)))
                dur = int(rng.integers(6, 12))
                incidents.append(
                    {
                        "agent_id": agent_ids[idx],
                        "start_step": start_t,
                        "end_step": min(max_steps, start_t + dur),
                        "capacity_divisor": 2,
                    }
                )

        spec: dict[str, Any] = {
            "rows": rows,
            "cols": cols,
            "coords": coords,
            "downstream": downstream,
            "neighbors": neighbors_map,
            "link_capacity": link_capacity,
            "discharge_rate": discharge_rate,
            "min_green_steps": 2,
            "clearance_steps": 1,
            "arrivals": arrivals,
            "incidents": incidents,
        }
        return Scenario.build(
            env_name="gridlock",
            seed=seed,
            difficulty=difficulty,
            num_agents=num_agents,
            max_steps=max_steps,
            spec=spec,
        )
