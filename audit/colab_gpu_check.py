#!/usr/bin/env python3
"""Colab / CUDA GPU verification script for QuorumArena.

Installs the repository if needed, runs a MAPPO training smoke test on CUDA GPU,
verifies CPU vs GPU trajectory & forward-pass determinism hashes, and writes
`audit/colab_gpu_results.json`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from quorum_arena.core import ReplayPlayer
from quorum_arena.envs import GridLockEnv
from quorum_arena.policies import ActorCriticNet, PPOPolicy
from quorum_arena.training import PPOTrainConfig, select_device, train_mappo


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    if not torch.cuda.is_available():
        out = {
            "status": "NOT RUN",
            "reason": "torch.cuda.is_available() is False on this machine",
            "cuda_device_count": 0,
        }
        (repo / "audit" / "colab_gpu_results.json").write_text(
            json.dumps(out, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(out, indent=2))
        return 1

    # Install editable if running in fresh Colab runtime
    subprocess.run([sys.executable, "-m", "pip", "install", "-e", ".[dev]"], cwd=repo, check=True)

    device_name = torch.cuda.get_device_name(0)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        cfg = PPOTrainConfig(
            env_name="gridlock",
            algo="mappo",
            num_agents=4,
            seed=0,
            total_updates=5,
            episodes_per_update=2,
            hidden_dim=64,
            device="cuda",
        )
        res = train_mappo(
            GridLockEnv,
            cfg,
            out_dir=tmp / "gpu_smoke",
            eval_seeds=(1, 2),
            eval_difficulties=(1, 2),
        )

        # Determinism hash check on CPU vs CUDA policy rollouts
        digests: dict[str, str] = {}
        for dev in ("cpu", "cuda"):
            torch.manual_seed(123)
            net = ActorCriticNet(obs_dim=14, act_dim=2, critic_dim=28, hidden_dim=32)
            pol = PPOPolicy(net, deterministic=True, device=dev)
            rpath = tmp / f"traj_{dev}.jsonl"
            env = GridLockEnv(replay_path=rpath)
            obs, infos = env.reset(seed=42, difficulty=2, num_agents=4)
            while not env.is_done:
                acts = {a: pol.act(obs[a], env.action_space(a), infos[a]) for a in env.agent_ids}
                out = env.step(acts)
                obs, infos = out.observations, out.infos
            env.close()
            digests[dev] = ReplayPlayer.verify(lambda _c: GridLockEnv(), rpath)

    out_data: dict[str, Any] = {
        "status": "PASSED" if digests["cpu"] == digests["cuda"] else "FAILED",
        "gpu_name": device_name,
        "selected_auto_device": str(select_device("auto")),
        "train_smoke": {
            "before_score_mean": res.before_score_mean,
            "after_score_mean": res.after_score_mean,
            "delta": res.delta_after_minus_before,
        },
        "determinism_digests": digests,
        "cpu_cuda_match": digests["cpu"] == digests["cuda"],
    }
    (repo / "audit" / "colab_gpu_results.json").write_text(
        json.dumps(out_data, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(out_data, indent=2))
    _ = np
    return 0 if out_data["cpu_cuda_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
