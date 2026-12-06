#!/usr/bin/env python3
"""Run Task 2 local hardware/service checks and save raw evidence under audit/qa/."""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from quorum_arena.core import ReplayPlayer
from quorum_arena.core.evaluator import summarize_values
from quorum_arena.envs import BazaarEnv, BeaconEnv, GridLockEnv
from quorum_arena.policies import (
    ActorCriticNet,
    LLMPolicy,
    NullPolicy,
    OpenAICompatibleLLMClient,
    PPOPolicy,
)
from quorum_arena.training import PPOTrainConfig, select_device, train_mappo


def run_device_smoke(repo: Path) -> dict[str, Any]:
    """Task 2.1: Run training smoke test on MPS (if available) and CPU; check determinism."""
    auto_dev = str(select_device("auto"))
    devices_tested = ["cpu"]
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices_tested.append("mps")

    smoke_results: dict[str, Any] = {}
    digests: dict[str, str] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for dev in devices_tested:
            t0 = time.perf_counter()
            res = train_mappo(
                GridLockEnv,
                PPOTrainConfig(
                    env_name="gridlock",
                    algo="mappo",
                    num_agents=2,
                    seed=0,
                    total_updates=3,
                    episodes_per_update=2,
                    hidden_dim=32,
                    device=dev,
                ),
                out_dir=tmp / dev,
                eval_seeds=(1, 2),
                eval_difficulties=(1, 2),
            )
            dt = time.perf_counter() - t0
            smoke_results[dev] = {
                "elapsed_seconds": round(dt, 3),
                "before_score_mean": res.before_score_mean,
                "after_score_mean": res.after_score_mean,
                "delta": res.delta_after_minus_before,
            }

            torch.manual_seed(7)
            net = ActorCriticNet(obs_dim=14, act_dim=2, critic_dim=28, hidden_dim=32)
            pol = PPOPolicy(net, deterministic=True, device=dev)
            rpath = tmp / f"traj_{dev}.jsonl"
            env = GridLockEnv(replay_path=rpath)
            obs, infos = env.reset(seed=42, difficulty=2, num_agents=2)
            while not env.is_done:
                acts = {a: pol.act(obs[a], env.action_space(a), infos[a]) for a in env.agent_ids}
                out = env.step(acts)
                obs, infos = out.observations, out.infos
            env.close()
            digests[dev] = ReplayPlayer.verify(lambda _c: GridLockEnv(), rpath)

    return {
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "auto_selected_device": auto_dev,
        "devices_tested": smoke_results,
        "determinism_digests": digests,
        "cpu_mps_match": (digests.get("cpu") == digests.get("mps")) if "mps" in digests else None,
        "cuda_colab_status": "NOT RUN (no CUDA device on arm64 macOS host; run `python audit/colab_gpu_check.py` on CUDA/Colab)",
    }


def run_real_llm_ollama_eval(out_path: Path | None = None) -> dict[str, Any]:
    """Task 2.2: Run real local Ollama LLM (qwen2.5:3b, temp=0.0) on 3 seeds x 3 diffs per env."""
    model = "qwen2.5:3b"
    temperature = 0.0
    seeds = [1, 2, 3]
    difficulties = [1, 3, 5]
    num_agents = 2
    base_url = "http://localhost:11434/v1/chat/completions"

    # Quick reachability check
    try:
        probe = OpenAICompatibleLLMClient(
            model=model,
            base_url=base_url,
            temperature=temperature,
            max_tokens=16,
            json_mode=True,
            timeout_s=15.0,
        )
        probe.complete(
            system_prompt="Reply JSON.",
            user_prompt='Reply {"action": 0}',
            tools=[],
        )
    except Exception as exc:
        return {
            "status": "NOT RUN",
            "reason": f"Ollama endpoint unreachable: {exc}",
            "command": f"QUORUM_LLM_BASE_URL={base_url} QUORUM_LLM_MODEL={model} .venv/bin/python scripts/run_task2.py",
        }

    client = OpenAICompatibleLLMClient(
        model=model,
        base_url=base_url,
        temperature=temperature,
        max_tokens=24,
        json_mode=True,
        timeout_s=60.0,
    )

    env_results: dict[str, Any] = {}
    t_all = time.perf_counter()

    for env_cls in (GridLockEnv, BazaarEnv, BeaconEnv):
        t_env = time.perf_counter()
        scores: list[float] = []
        null_scores: list[float] = []
        episodes: list[dict[str, Any]] = []
        total_calls = 0
        invalid_calls = 0
        timeout_calls = 0

        for diff in difficulties:
            for seed in seeds:
                env = env_cls()
                env_null = env_cls()
                try:
                    obs, infos = env.reset(seed=seed, difficulty=diff, num_agents=num_agents)
                    policies = {
                        a: LLMPolicy(env, client, max_retries=0, compact=True)
                        for a in env.agent_ids
                    }
                    pub = env.get_public_state()
                    for a, p in policies.items():
                        p.reset(a, pub)

                    while not env.is_done:
                        acts = {
                            a: policies[a].act(obs[a], env.action_space(a), infos[a])
                            for a in env.agent_ids
                        }
                        out = env.step(acts)
                        obs, infos = out.observations, out.infos

                    sc = env.get_score()
                    scores.append(sc.team_score)
                    ep_calls = sum(p.total_calls for p in policies.values())
                    ep_bad = sum(p.invalid_calls for p in policies.values())
                    ep_to = sum(p.timeout_calls for p in policies.values())
                    total_calls += ep_calls
                    invalid_calls += ep_bad
                    timeout_calls += ep_to

                    # Matched Do-Nothing baseline on identical seed/diff/N
                    env_null.reset(seed=seed, difficulty=diff, num_agents=num_agents)
                    while not env_null.is_done:
                        env_null.step({a: NullPolicy(0).act(None, env_null.action_space(a), {}) for a in env_null.agent_ids})
                    dn_score = env_null.get_score().team_score
                    null_scores.append(dn_score)

                    episodes.append(
                        {
                            "difficulty": diff,
                            "seed": seed,
                            "score": sc.team_score,
                            "donothing_score": dn_score,
                            "delta_over_donothing": sc.team_score - dn_score,
                            "llm_calls": ep_calls,
                            "invalid_calls": ep_bad,
                            "timeout_calls": ep_to,
                        }
                    )
                finally:
                    env.close()
                    env_null.close()
            print(f"  [Ollama {model}] {env_cls.env_name} diff={diff} done ({len(episodes)}/9 eps, {time.perf_counter()-t_env:.1f}s)", flush=True)

        summary_sc = summarize_values(scores)
        summary_delta = summarize_values(
            [s - n for s, n in zip(scores, null_scores, strict=True)]
        )
        env_results[env_cls.env_name] = {
            "episodes": len(episodes),
            "elapsed_seconds": round(time.perf_counter() - t_env, 2),
            "score_mean": summary_sc.mean,
            "score_ci95": [summary_sc.ci95_low, summary_sc.ci95_high],
            "donothing_mean": float(np.mean(null_scores)),
            "delta_over_donothing_mean": summary_delta.mean,
            "delta_over_donothing_ci95": [summary_delta.ci95_low, summary_delta.ci95_high],
            "total_calls": total_calls,
            "invalid_calls": invalid_calls,
            "timeout_calls": timeout_calls,
            "invalid_call_rate": invalid_calls / max(1, total_calls),
            "per_episode": episodes,
        }
        if out_path is not None:
            partial = {
                "status": "IN_PROGRESS",
                "backend": "ollama_local",
                "model": model,
                "temperature": temperature,
                "base_url": base_url,
                "seeds": seeds,
                "difficulties": difficulties,
                "num_agents": num_agents,
                "elapsed_seconds": round(time.perf_counter() - t_all, 2),
                "envs": env_results,
            }
            out_path.write_text(json.dumps(partial, indent=2) + "\n", encoding="utf-8")

    return {
        "status": "PASSED",
        "backend": "ollama_local",
        "model": model,
        "temperature": temperature,
        "base_url": base_url,
        "seeds": seeds,
        "difficulties": difficulties,
        "num_agents": num_agents,
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "envs": env_results,
    }


def check_wandb_status(repo: Path) -> dict[str, Any]:
    """Task 2.3: Confirm offline W&B runs and emit exact sync commands."""
    wandb_dir = repo / "wandb"
    runs = sorted(p.name for p in wandb_dir.glob("offline-run-*") if p.is_dir()) if wandb_dir.exists() else []
    return {
        "offline_runs_found": len(runs),
        "offline_run_dirs": [f"wandb/{r}" for r in runs],
        "sync_commands": [f"wandb sync wandb/{r}" for r in runs],
        "online_sync_status": "NOT RUN (offline environment / no WANDB_API_KEY; run `wandb sync wandb/offline-run-*` when logged in)",
    }


def check_docker_status(repo: Path) -> dict[str, Any]:
    """Task 2.4: Check docker daemon & verify CI workflow contains build + test jobs."""
    ci_text = (repo / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    has_build = "docker build" in ci_text
    has_run_test = "docker run" in ci_text and "pytest" in ci_text

    proc = subprocess.run(["docker", "info"], capture_output=True, text=True, check=False)
    daemon_ok = proc.returncode == 0
    return {
        "docker_daemon_available": daemon_ok,
        "docker_info_stderr": proc.stderr.strip()[:300],
        "ci_has_docker_build": has_build,
        "ci_has_docker_test_job": has_run_test,
        "docker_check_script": "audit/docker_check.sh",
        "status": "PASSED" if daemon_ok else "NOT RUN (Docker daemon is not running on host; run `bash audit/docker_check.sh` once Docker Desktop is started)",
    }


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    qa_dir = repo / "audit" / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)

    print("[Task 2.1] Running device smoke test (CPU + MPS)...")
    dev_res = run_device_smoke(repo)
    (qa_dir / "device_smoke.json").write_text(json.dumps(dev_res, indent=2) + "\n", encoding="utf-8")

    print("[Task 2.3] Checking offline W&B runs...")
    wb_res = check_wandb_status(repo)
    (qa_dir / "wandb_status.json").write_text(json.dumps(wb_res, indent=2) + "\n", encoding="utf-8")

    print("[Task 2.4] Checking Docker daemon & CI workflow...")
    dk_res = check_docker_status(repo)
    (qa_dir / "docker_status.json").write_text(json.dumps(dk_res, indent=2) + "\n", encoding="utf-8")

    print("[Task 2.2] Running real Ollama qwen2.5:3b benchmark (3 seeds x 3 diffs x 3 envs)...")
    llm_res = run_real_llm_ollama_eval(qa_dir / "llm_real_results.json")
    (qa_dir / "llm_real_results.json").write_text(json.dumps(llm_res, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "device_auto": dev_res["auto_selected_device"],
                "cpu_mps_match": dev_res["cpu_mps_match"],
                "wandb_offline_runs": wb_res["offline_runs_found"],
                "docker_status": dk_res["status"],
                "llm_status": llm_res["status"],
                "llm_elapsed_s": llm_res.get("elapsed_seconds"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
