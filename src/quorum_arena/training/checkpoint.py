"""Checkpointing and W&B / JSONL training telemetry logger."""

from __future__ import annotations

import json
import os
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import torch

from quorum_arena.policies.ppo_networks import ActorCriticNet, PPOPolicy


def select_device(requested: str = "auto") -> torch.device:
    """Select compute device cleanly in priority order: cuda -> mps -> cpu."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def _sanitize_meta(obj: Any) -> Any:
    """Convert Enums and non-primitive containers into weights_only-safe primitives."""
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, dict):
        return {str(k): _sanitize_meta(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_sanitize_meta(v) for v in obj]
    return obj


def save_checkpoint(
    net: ActorCriticNet,
    path: Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save network weights and architecture metadata deterministically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "obs_dim": net.obs_dim,
            "act_dim": net.act_dim,
            "critic_dim": net.critic_dim,
            "hidden_dim": net.hidden_dim,
            "state_dict": net.state_dict(),
            "metadata": _sanitize_meta(metadata or {}),
        },
        path,
    )
    return path


def load_checkpoint(
    path: Path, *, deterministic: bool = True, device: str | torch.device = "cpu"
) -> tuple[PPOPolicy, dict[str, Any]]:
    """Reload a PPOPolicy and its metadata from disk."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    net = ActorCriticNet(
        obs_dim=int(ckpt["obs_dim"]),
        act_dim=int(ckpt["act_dim"]),
        critic_dim=int(ckpt["critic_dim"]),
        hidden_dim=int(ckpt.get("hidden_dim", 128)),
    )
    net.load_state_dict(ckpt["state_dict"])
    policy = PPOPolicy(net, deterministic=deterministic, device=device)
    meta = dict(ckpt.get("metadata", {}))
    return policy, meta


class MetricLogger:
    """Logs training curves to local JSONL and optionally Weights & Biases."""

    def __init__(
        self,
        log_path: Path,
        *,
        project: str = "quorum-arena",
        run_name: str = "train",
        config: dict[str, Any] | None = None,
        use_wandb: bool = False,
    ) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.log_path.open("w", encoding="utf-8")
        self._wandb_run: Any = None

        if use_wandb:
            try:
                import wandb

                mode: Literal["online", "offline"] = (
                    "online" if os.environ.get("WANDB_API_KEY") else "offline"
                )
                self._wandb_run = wandb.init(
                    project=project,
                    name=run_name,
                    config=config or {},
                    mode=mode,
                    reinit=True,
                )
            except Exception:
                self._wandb_run = None

    def log(self, step: int, metrics: dict[str, float]) -> None:
        record = {"step": int(step), **{k: float(v) for k, v in metrics.items()}}
        self._fp.write(json.dumps(record, sort_keys=True) + "\n")
        self._fp.flush()
        if self._wandb_run is not None:
            self._wandb_run.log(record, step=step)

    def close(self) -> None:
        self._fp.close()
        if self._wandb_run is not None:
            self._wandb_run.finish()
            self._wandb_run = None
