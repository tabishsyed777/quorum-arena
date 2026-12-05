#!/usr/bin/env python3
"""Run Phase 5 baseline benchmark evaluation across all 3 environments and save audit JSON."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from quorum_arena.core.types import AgentID
from quorum_arena.envs import BazaarEnv, BeaconEnv, GridLockEnv
from quorum_arena.eval import (
    compute_exploitability_proxy,
    compute_pairwise_elo,
    evaluate_with_donothing_baseline,
)
from quorum_arena.policies import (
    BazaarHeuristicPolicy,
    BeaconHeuristicPolicy,
    GridLockHeuristicPolicy,
    LLMPolicy,
    NullPolicy,
    RandomPolicy,
    RuleGuidedToolLLMClient,
)


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    out_dir = repo / "audit" / "phase_5"
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = list(range(100, 110))
    difficulties = [1, 2, 3, 4, 5]
    num_agents = 4

    rows: list[dict[str, Any]] = []

    # 1. GridLockEnv
    for pname, pfac in [
        ("null_donothing", lambda aids: {a: NullPolicy(0) for a in aids}),
        ("random", lambda aids: {a: RandomPolicy(42 + i) for i, a in enumerate(aids)}),
        ("heuristic_public", lambda aids: {a: GridLockHeuristicPolicy() for a in aids}),
    ]:
        row = evaluate_with_donothing_baseline(
            env_factory=GridLockEnv,
            policies_factory=pfac,
            policy_name=pname,
            seeds=seeds,
            difficulties=difficulties,
            num_agents=num_agents,
        )
        rows.append(row.to_dict())

    # 2. BazaarEnv
    for pname, pfac in [
        ("null_donothing", lambda aids: {a: NullPolicy(0) for a in aids}),
        ("random", lambda aids: {a: RandomPolicy(42 + i) for i, a in enumerate(aids)}),
        ("heuristic_public", lambda aids: {a: BazaarHeuristicPolicy(seed=i) for i, a in enumerate(aids)}),
    ]:
        row = evaluate_with_donothing_baseline(
            env_factory=BazaarEnv,
            policies_factory=pfac,
            policy_name=pname,
            seeds=seeds,
            difficulties=difficulties,
            num_agents=num_agents,
        )
        rows.append(row.to_dict())

    # 3. BeaconEnv
    for pname, pfac in [
        ("null_donothing", lambda aids: {a: NullPolicy(0) for a in aids}),
        ("random", lambda aids: {a: RandomPolicy(42 + i) for i, a in enumerate(aids)}),
        ("heuristic_public", lambda aids: {a: BeaconHeuristicPolicy(seed=i) for i, a in enumerate(aids)}),
    ]:
        row = evaluate_with_donothing_baseline(
            env_factory=BeaconEnv,
            policies_factory=pfac,
            policy_name=pname,
            seeds=seeds,
            difficulties=difficulties,
            num_agents=num_agents,
        )
        rows.append(row.to_dict())

    # Also evaluate simulated tool-calling LLM loop on 5 seeds x 5 difficulties per env
    llm_client = RuleGuidedToolLLMClient()
    for env_cls in (GridLockEnv, BazaarEnv, BeaconEnv):
        def _llm_factory(aids: tuple[AgentID, ...], cls: type[Any] = env_cls) -> dict[AgentID, Any]:
            shared_env = cls()
            return {a: LLMPolicy(shared_env, llm_client) for a in aids}

        row = evaluate_with_donothing_baseline(
            env_factory=env_cls,
            policies_factory=_llm_factory,
            policy_name="llm_tool_loop_sim",
            seeds=seeds[:5],
            difficulties=difficulties,
            num_agents=num_agents,
        )
        rows.append(row.to_dict())

    elo, win_rates = compute_pairwise_elo(
        policy_factories={
            "null": lambda _s: NullPolicy(0),
            "random": lambda s: RandomPolicy(s),
            "heuristic": lambda s: BazaarHeuristicPolicy(seed=s),
        },
        seeds=seeds[:5],
        difficulty=2,
        num_agents=num_agents,
    )
    exploit_random = compute_exploitability_proxy(
        target_factory=lambda s: RandomPolicy(s),
        seeds=seeds[:5],
        difficulty=2,
        num_agents=num_agents,
    )
    exploit_heuristic = compute_exploitability_proxy(
        target_factory=lambda s: BazaarHeuristicPolicy(seed=s),
        seeds=seeds[:5],
        difficulty=2,
        num_agents=num_agents,
    )

    report = {
        "benchmark_rows": rows,
        "bazaar_competitive": {
            "elo": elo,
            "win_rates": win_rates,
            "exploitability_proxy_random": asdict(exploit_random),
            "exploitability_proxy_heuristic": asdict(exploit_heuristic),
        },
    }
    (out_dir / "eval_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} benchmark rows to {out_dir / 'eval_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
