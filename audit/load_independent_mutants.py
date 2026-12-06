#!/usr/bin/env python3
"""Load externally authored mutants from audit/mutants_independent/ and compute scorer FA/FR."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from quorum_arena.envs.bazaar import (
    BazaarScenarioGenerator,
    BazaarScorer,
    SettledTrade,
    SettlementLedger,
)
from quorum_arena.envs.beacon import (
    BeaconEngineState,
    BeaconItem,
    BeaconScenarioGenerator,
    BeaconScorer,
)
from quorum_arena.envs.gridlock import GridLockScenarioGenerator, GridLockScorer
from quorum_arena.envs.gridlock.engine import TrafficEngineState


def eval_gridlock(item: dict[str, Any]) -> bool:
    scen = GridLockScenarioGenerator().generate(
        seed=int(item["scenario_seed"]),
        difficulty=int(item["difficulty"]),
        num_agents=int(item["num_agents"]),
    )
    st_d = item["state"]
    state = TrafficEngineState(**st_d)
    bd = GridLockScorer().score(state, scen)
    return bd.team_score > bd.baseline_score


def eval_bazaar(item: dict[str, Any]) -> bool:
    scen = BazaarScenarioGenerator().generate(
        seed=int(item["scenario_seed"]),
        difficulty=int(item["difficulty"]),
        num_agents=int(item["num_agents"]),
    )
    st_d = dict(item["state"])
    st_d["trades"] = [SettledTrade(**t) for t in st_d.get("trades", [])]
    ledger = SettlementLedger(**st_d)
    bd = BazaarScorer().score(ledger, scen)
    return bd.team_score > 0.0


def eval_beacon(item: dict[str, Any]) -> bool:
    scen = BeaconScenarioGenerator().generate(
        seed=int(item["scenario_seed"]),
        difficulty=int(item["difficulty"]),
        num_agents=int(item["num_agents"]),
    )
    st_d = dict(item["state"])
    st_d["beacons"] = [BeaconItem(**b) for b in st_d["beacons"]]
    st_d["agent_positions"] = {k: tuple(v) for k, v in st_d["agent_positions"].items()}
    state = BeaconEngineState(**st_d)
    bd = BeaconScorer().score(state, scen)
    return bd.team_score > 0.0


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    mut_dir = repo / "audit" / "mutants_independent"
    out_path = repo / "audit" / "qa" / "independent_mutants_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    evaluators = {"gridlock": eval_gridlock, "bazaar": eval_bazaar, "beacon": eval_beacon}
    if not mut_dir.exists() or not any(mut_dir.glob("*.json")):
        report = {
            "status": "NOT RUN",
            "reason": "No external mutant JSON files present under audit/mutants_independent/",
            "expected_files": [f"audit/mutants_independent/{e}.json" for e in evaluators],
        }
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0

    summary: dict[str, Any] = {"status": "RUN", "envs": {}}
    for ename, fn in evaluators.items():
        fpath = mut_dir / f"{ename}.json"
        if not fpath.exists():
            summary["envs"][ename] = {"status": "NOT RUN", "reason": f"Missing {fpath.name}"}
            continue
        data = json.loads(fpath.read_text(encoding="utf-8"))
        wrong = data.get("wrong_but_plausible", [])
        correct = data.get("correct_but_different", [])
        fa = sum(1 for it in wrong if fn(it))
        fr = sum(1 for it in correct if not fn(it))
        summary["envs"][ename] = {
            "wrong_total": len(wrong),
            "false_accepts": fa,
            "false_accept_rate": fa / max(1, len(wrong)),
            "correct_total": len(correct),
            "false_rejects": fr,
            "false_reject_rate": fr / max(1, len(correct)),
        }
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
