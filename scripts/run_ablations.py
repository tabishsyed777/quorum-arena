#!/usr/bin/env python3
"""Run Phase 7 ablations (a-e) and trained-policy exploit audit, saving artifacts under audit/phase_7/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from quorum_arena.envs import BazaarEnv, BeaconEnv, GridLockEnv
from quorum_arena.eval import audit_policy_exploits, run_all_ablations
from quorum_arena.training import load_checkpoint


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    out_dir = repo / "audit" / "phase_7"
    out_dir.mkdir(parents=True, exist_ok=True)

    ablation_data = run_all_ablations(
        out_dir=out_dir / "ablation_runs",
        train_seeds=(0, 1, 2),
        eval_seeds=(600, 601, 602, 603, 604),
        total_updates=12,
    )
    (out_dir / "ablations_results.json").write_text(
        json.dumps(ablation_data, indent=2) + "\n", encoding="utf-8"
    )

    # Exploit audit of Phase 6 trained checkpoints
    ckpt_dir = repo / "audit" / "phase_6" / "checkpoints"
    audits: list[dict[str, Any]] = []

    gl_pol, _ = load_checkpoint(ckpt_dir / "gridlock_mappo_seed0_after.pt", deterministic=True)
    audits.append(
        audit_policy_exploits(
            env_factory=GridLockEnv,
            policies_factory=lambda aids: {a: gl_pol for a in aids},
            policy_label="gridlock_mappo_after",
            seeds=[700, 701, 702, 703, 704],
            difficulty=3,
            num_agents=4,
        ).to_dict()
    )

    bc_pol, _ = load_checkpoint(ckpt_dir / "beacon_mappo_seed0_after.pt", deterministic=True)
    audits.append(
        audit_policy_exploits(
            env_factory=BeaconEnv,
            policies_factory=lambda aids: {a: bc_pol for a in aids},
            policy_label="beacon_mappo_after",
            seeds=[700, 701, 702, 703, 704],
            difficulty=3,
            num_agents=4,
        ).to_dict()
    )

    bz_pol, _ = load_checkpoint(ckpt_dir / "bazaar_selfplay_seed0_after.pt", deterministic=True)
    audits.append(
        audit_policy_exploits(
            env_factory=BazaarEnv,
            policies_factory=lambda aids: {a: bz_pol for a in aids},
            policy_label="bazaar_selfplay_after",
            seeds=[700, 701, 702, 703, 704],
            difficulty=3,
            num_agents=4,
        ).to_dict()
    )

    (out_dir / "exploit_audit.json").write_text(
        json.dumps({"audits": audits}, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"audits": [{"label": a["policy_label"], "flags": a["flags"]} for a in audits]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
