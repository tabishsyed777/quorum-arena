"""Deterministic JSONL trajectory replay logger and cross-process verifier."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from quorum_arena.core.comm import Message
from quorum_arena.core.scenario import Scenario, canonical_digest, canonical_json
from quorum_arena.core.types import AgentID, ReplayMismatchError, ScoreBreakdown, StepOutput

if TYPE_CHECKING:
    from quorum_arena.core.base_env import BaseMultiAgentEnv


class ReplayLogger:
    """Records full trajectories as canonical JSONL with an incremental SHA-256 digest."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._fp: Any = None
        self._hasher = hashlib.sha256()
        self._finalized = False
        self._trajectory_digest = ""

    def open(
        self,
        scenario: Scenario,
        env_config: dict[str, Any],
        reset_options: dict[str, Any] | None = None,
    ) -> None:
        """Open replay file and write canonical header record."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open("w", encoding="utf-8")
        self._hasher = hashlib.sha256()
        self._finalized = False
        self._trajectory_digest = ""
        self._write_record(
            {
                "type": "header",
                "scenario": scenario.to_dict(),
                "env_config": env_config,
                "reset_options": reset_options or {},
            }
        )

    def log_reset(self, observations: dict[AgentID, Any]) -> None:
        """Log initial observation digest after reset."""
        self._write_record(
            {
                "type": "reset",
                "obs_digest": canonical_digest(observations),
            }
        )

    def log_step(
        self,
        step: int,
        actions: dict[AgentID, Any],
        comm_out: list[Message],
        output: StepOutput,
    ) -> None:
        """Log a single synchronous step transition."""
        self._write_record(
            {
                "type": "step",
                "step": int(step),
                "actions": actions,
                "comm_out": [m.to_dict() for m in comm_out],
                "rewards": output.rewards,
                "reward_individual": output.reward_individual,
                "reward_team": float(output.reward_team),
                "terminations": output.terminations,
                "truncations": output.truncations,
                "obs_digest": canonical_digest(output.observations),
            }
        )

    def finalize(self, score: ScoreBreakdown) -> str:
        """Write terminal score record, compute final SHA-256 trajectory digest, and close."""
        if self._finalized:
            return self._trajectory_digest
        self._write_record({"type": "score", "score": score.to_dict()}, update_hash=True)
        digest = self._hasher.hexdigest()
        footer = canonical_json({"type": "footer", "trajectory_digest": digest})
        self._fp.write(footer + "\n")
        self._fp.flush()
        self._fp.close()
        self._fp = None
        self._finalized = True
        self._trajectory_digest = digest
        return digest

    def close(self) -> None:
        """Close the underlying file handle if still open."""
        if self._fp is not None:
            self._fp.flush()
            self._fp.close()
            self._fp = None

    def _write_record(self, record: dict[str, Any], update_hash: bool = True) -> None:
        if self._fp is None:
            raise RuntimeError("ReplayLogger is not open")
        line = canonical_json(record)
        if update_hash:
            self._hasher.update((line + "\n").encode("utf-8"))
        self._fp.write(line + "\n")


class ReplayPlayer:
    """Loads and deterministically verifies saved JSONL trajectories."""

    @staticmethod
    def load(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        """Parse a replay JSONL file into (header, steps_and_reset, score_rec, footer)."""
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        if len(lines) < 4:
            raise ReplayMismatchError(f"Replay file too short ({len(lines)} lines): {path}")

        records = [json.loads(line) for line in lines]
        header = records[0]
        if header.get("type") != "header":
            raise ReplayMismatchError("Missing replay header record")
        footer = records[-1]
        if footer.get("type") != "footer":
            raise ReplayMismatchError("Missing replay footer record")
        score_rec = records[-2]
        if score_rec.get("type") != "score":
            raise ReplayMismatchError("Missing replay score record")
        return header, records[1:-2], score_rec, footer

    @staticmethod
    def verify(
        env_factory: Callable[[dict[str, Any]], BaseMultiAgentEnv],
        path: Path,
    ) -> str:
        """Re-execute logged actions and verify identical observations, rewards, scores, and digest.

        Returns the verified SHA-256 trajectory digest on success.
        """
        header, body, score_rec, footer = ReplayPlayer.load(path)
        scenario_dict = header["scenario"]
        env_config = header["env_config"]
        reset_options = header.get("reset_options") or {}

        env = env_factory(env_config)
        try:
            obs, _ = env.reset(
                seed=int(scenario_dict["seed"]),
                difficulty=int(scenario_dict["difficulty"]),
                num_agents=int(scenario_dict["num_agents"]),
                options=reset_options or None,
            )

            hasher = hashlib.sha256()
            hasher.update((canonical_json(header) + "\n").encode("utf-8"))

            reset_rec = body[0]
            if reset_rec.get("type") != "reset":
                raise ReplayMismatchError("Expected reset record after header")
            actual_reset_digest = canonical_digest(obs)
            if actual_reset_digest != reset_rec["obs_digest"]:
                raise ReplayMismatchError(
                    f"Initial observation digest mismatch: {actual_reset_digest} != {reset_rec['obs_digest']}"
                )
            hasher.update((canonical_json(reset_rec) + "\n").encode("utf-8"))

            for step_rec in body[1:]:
                if step_rec.get("type") != "step":
                    raise ReplayMismatchError(f"Unexpected record type: {step_rec.get('type')}")
                actions = step_rec["actions"]
                out = env.step(actions)
                actual_step = {
                    "type": "step",
                    "step": int(step_rec["step"]),
                    "actions": actions,
                    "comm_out": step_rec["comm_out"],
                    "rewards": out.rewards,
                    "reward_individual": out.reward_individual,
                    "reward_team": float(out.reward_team),
                    "terminations": out.terminations,
                    "truncations": out.truncations,
                    "obs_digest": canonical_digest(out.observations),
                }
                actual_line = canonical_json(actual_step)
                expected_line = canonical_json(step_rec)
                if actual_line != expected_line:
                    raise ReplayMismatchError(
                        f"Step {step_rec['step']} mismatch:\nactual:   {actual_line}\nexpected: {expected_line}"
                    )
                hasher.update((actual_line + "\n").encode("utf-8"))

            actual_score = env.get_score().to_dict()
            expected_score = score_rec["score"]
            if canonical_json(actual_score) != canonical_json(expected_score):
                raise ReplayMismatchError(
                    f"Score mismatch:\nactual:   {actual_score}\nexpected: {expected_score}"
                )
            hasher.update((canonical_json({"type": "score", "score": actual_score}) + "\n").encode("utf-8"))

            actual_digest = hasher.hexdigest()
            expected_digest = footer["trajectory_digest"]
            if actual_digest != expected_digest:
                raise ReplayMismatchError(
                    f"Trajectory digest mismatch: {actual_digest} != {expected_digest}"
                )
            return actual_digest
        finally:
            env.close()
