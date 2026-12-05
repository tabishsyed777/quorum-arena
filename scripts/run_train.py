#!/usr/bin/env python3
"""Run Phase 6 training pipelines (MAPPO + self-play + curriculum) and before/after eval."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from quorum_arena.core.types import RewardMode
from quorum_arena.envs import BeaconEnv, GridLockEnv
from quorum_arena.training import (
    PPOTrainConfig,
    SelfPlayConfig,
    train_bazaar_selfplay,
    train_mappo,
)


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    out_dir = repo / "audit" / "phase_6"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)

    gl_raw: dict[str, Any] = yaml.safe_load(
        (repo / "configs/train/mappo_gridlock.yaml").read_text(encoding="utf-8")
    )
    bc_raw: dict[str, Any] = yaml.safe_load(
        (repo / "configs/train/mappo_beacon.yaml").read_text(encoding="utf-8")
    )
    bz_raw: dict[str, Any] = yaml.safe_load(
        (repo / "configs/train/selfplay_bazaar.yaml").read_text(encoding="utf-8")
    )

    gl_cfg = PPOTrainConfig(
        env_name="gridlock",
        algo=str(gl_raw["algo"]),
        num_agents=int(gl_raw["num_agents"]),
        reward_mode=RewardMode(gl_raw["reward_mode"]),
        seed=int(gl_raw["seed"]),
        total_updates=int(gl_raw["total_updates"]),
        episodes_per_update=int(gl_raw["episodes_per_update"]),
        lr=float(gl_raw["lr"]),
        ent_coef=float(gl_raw["ent_coef"]),
        curriculum=bool(gl_raw["curriculum"]),
        fixed_difficulty=int(gl_raw["fixed_difficulty"]),
        device=str(gl_raw["device"]),
        use_wandb=bool(gl_raw["use_wandb"]),
    )
    gl_res = train_mappo(
        GridLockEnv,
        gl_cfg,
        out_dir=ckpt_dir,
        eval_seeds=gl_raw["eval_seeds"],
        eval_difficulties=gl_raw["eval_difficulties"],
    )

    bc_cfg = PPOTrainConfig(
        env_name="beacon",
        algo=str(bc_raw["algo"]),
        num_agents=int(bc_raw["num_agents"]),
        reward_mode=RewardMode(bc_raw["reward_mode"]),
        seed=int(bc_raw["seed"]),
        total_updates=int(bc_raw["total_updates"]),
        episodes_per_update=int(bc_raw["episodes_per_update"]),
        lr=float(bc_raw["lr"]),
        ent_coef=float(bc_raw["ent_coef"]),
        curriculum=bool(bc_raw["curriculum"]),
        fixed_difficulty=int(bc_raw["fixed_difficulty"]),
        device=str(bc_raw["device"]),
        use_wandb=bool(bc_raw["use_wandb"]),
    )
    bc_res = train_mappo(
        BeaconEnv,
        bc_cfg,
        out_dir=ckpt_dir,
        eval_seeds=bc_raw["eval_seeds"],
        eval_difficulties=bc_raw["eval_difficulties"],
    )

    bz_cfg = SelfPlayConfig(
        num_agents=int(bz_raw["num_agents"]),
        population_size=int(bz_raw["population_size"]),
        seed=int(bz_raw["seed"]),
        total_generations=int(bz_raw["total_generations"]),
        episodes_per_gen=int(bz_raw["episodes_per_gen"]),
        lr=float(bz_raw["lr"]),
        ent_coef=float(bz_raw["ent_coef"]),
        curriculum=bool(bz_raw["curriculum"]),
        fixed_difficulty=int(bz_raw["fixed_difficulty"]),
        device=str(bz_raw["device"]),
        use_wandb=bool(bz_raw["use_wandb"]),
    )
    bz_res = train_bazaar_selfplay(
        bz_cfg,
        out_dir=ckpt_dir,
        eval_seeds=bz_raw["eval_seeds"],
        eval_difficulties=bz_raw["eval_difficulties"],
    )

    summary = {
        "gridlock_mappo": asdict(gl_res),
        "beacon_mappo": asdict(bc_res),
        "bazaar_selfplay": asdict(bz_res),
    }
    (out_dir / "training_results.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: {
                    "before": v["before_score_mean"],
                    "after": v["after_score_mean"],
                    "delta": v["delta_after_minus_before"],
                }
                for k, v in summary.items()
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
