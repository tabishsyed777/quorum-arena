"""Procedural obstacle map, beacon, and depot generator for BeaconEnv."""

from __future__ import annotations

from collections import deque
from typing import Any

from quorum_arena.core.scenario import Scenario, ScenarioGenerator, make_rng
from quorum_arena.core.types import canonical_agent_ids


def _reachable_cells(
    grid_h: int, grid_w: int, walls: set[tuple[int, int]], start: tuple[int, int]
) -> set[tuple[int, int]]:
    """BFS returning all walkable cells reachable from ``start``."""
    visited: set[tuple[int, int]] = {start}
    q: deque[tuple[int, int]] = deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if (
                0 <= nr < grid_h
                and 0 <= nc < grid_w
                and (nr, nc) not in walls
                and (nr, nc) not in visited
            ):
                visited.add((nr, nc))
                q.append((nr, nc))
    return visited


class BeaconScenarioGenerator(ScenarioGenerator):
    """Generates connected 2D obstacle grids with hidden beacons and home depots."""

    def generate(self, seed: int, difficulty: int, num_agents: int) -> Scenario:
        rng = make_rng(seed, "beacon", difficulty, num_agents)
        agent_ids = canonical_agent_ids(num_agents)

        # Scale grid size smoothly with N and difficulty
        side = max(8, min(18, 7 + difficulty + (num_agents // 3)))
        grid_h, grid_w = side, side
        depot = (grid_h // 2, grid_w // 2)

        # Place procedural interior walls while preserving full connectivity to depot
        wall_prob = 0.04 * (difficulty - 1)  # 0.0 at diff 1 up to 0.16 at diff 5
        walls: set[tuple[int, int]] = set()
        for r in range(grid_h):
            for c in range(grid_w):
                if (r, c) == depot:
                    continue
                if abs(r - depot[0]) <= 1 and abs(c - depot[1]) <= 1:
                    continue
                if float(rng.random()) < wall_prob:
                    walls.add((r, c))

        reachable = _reachable_cells(grid_h, grid_w, walls, depot)
        # Convert any disconnected pockets to walls so all walkable cells are connected
        for r in range(grid_h):
            for c in range(grid_w):
                if (r, c) not in reachable:
                    walls.add((r, c))

        walkable = sorted(reachable - {depot})
        if len(walkable) < num_agents + 6:
            walls.clear()
            walkable = sorted(
                {(r, c) for r in range(grid_h) for c in range(grid_w)} - {depot}
            )

        # Spawn agents near depot
        near_depot = sorted(
            walkable,
            key=lambda rc: (abs(rc[0] - depot[0]) + abs(rc[1] - depot[1]), rc[0], rc[1]),
        )
        agent_spawns = {
            aid: list(near_depot[idx % len(near_depot)])
            for idx, aid in enumerate(agent_ids)
        }

        # Place beacons away from depot
        far_candidates = [
            rc for rc in walkable if abs(rc[0] - depot[0]) + abs(rc[1] - depot[1]) >= 2
        ]
        if len(far_candidates) < 6:
            far_candidates = list(walkable)

        num_beacons = min(len(far_candidates), 3 + difficulty)
        chosen_idx = rng.choice(len(far_candidates), size=num_beacons, replace=False)
        beacons: list[dict[str, Any]] = []
        num_quorum = 0 if difficulty == 1 else min(num_beacons, 1 + (difficulty >= 4))

        for b_idx, c_idx in enumerate(sorted(int(x) for x in chosen_idx)):
            r, c = far_candidates[c_idx]
            is_quorum = b_idx < num_quorum
            beacons.append(
                {
                    "id": b_idx,
                    "pos": [r, c],
                    "required_agents": 2 if is_quorum else 1,
                    "value": 20.0 if is_quorum else 10.0,
                }
            )

        sense_range = 2 if difficulty <= 3 else 1
        max_energy = 40 + difficulty * 10 + side * 2
        max_steps = 45 + difficulty * 10

        spec: dict[str, Any] = {
            "grid_h": grid_h,
            "grid_w": grid_w,
            "depot": list(depot),
            "walls": [list(w) for w in sorted(walls)],
            "agent_spawns": agent_spawns,
            "beacons": beacons,
            "sense_range": sense_range,
            "max_energy": max_energy,
            "time_cost_per_step": 0.25,
            "energy_cost_per_unit": 0.05,
        }
        return Scenario.build(
            env_name="beacon",
            seed=seed,
            difficulty=difficulty,
            num_agents=num_agents,
            max_steps=max_steps,
            spec=spec,
        )
