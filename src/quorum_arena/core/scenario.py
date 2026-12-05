"""Deterministic scenario generation, seed streams, and canonical hashing."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from quorum_arena.core.types import (
    MAX_AGENTS,
    MAX_DIFFICULTY,
    MIN_AGENTS,
    MIN_DIFFICULTY,
    ScenarioError,
)


def _normalize_for_json(obj: Any) -> Any:
    """Convert Python/NumPy objects into canonical JSON-serializable primitives."""
    if obj is None or isinstance(obj, bool | str):
        return obj
    if isinstance(obj, Enum):
        return _normalize_for_json(obj.value)
    if isinstance(obj, int | np.integer):
        return int(obj)
    if isinstance(obj, float | np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float cannot be canonically serialized: {val}")
        # Normalize -0.0 to 0.0 and round to 12 sig digits to avoid cross-backend noise
        if val == 0.0:
            return 0.0
        return float(f"{val:.12g}")
    if isinstance(obj, np.ndarray):
        return [_normalize_for_json(x) for x in obj.tolist()]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _normalize_for_json(dataclasses.asdict(obj))
    if isinstance(obj, Mapping):
        return {
            str(k): _normalize_for_json(v)
            for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(obj, list | tuple):
        return [_normalize_for_json(x) for x in obj]
    if isinstance(obj, bytes):
        return {"__bytes_hex__": obj.hex()}
    raise TypeError(f"Object of type {type(obj).__name__} is not canonically serializable")


def canonical_json(obj: Any) -> str:
    """Serialize any supported structure to canonical deterministic JSON."""
    normalized = _normalize_for_json(obj)
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_digest(obj: Any) -> str:
    """Return SHA-256 hex digest of canonical JSON representation."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def make_rng(seed: int, *salt: int | str) -> np.random.Generator:
    """Create an isolated PCG64 RNG immune to PYTHONHASHSEED."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ScenarioError(f"seed must be an int, got {type(seed).__name__}")
    payload = canonical_json({"seed": int(seed), "salt": [str(s) for s in salt]})
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    int_seed = int.from_bytes(digest[:16], byteorder="big", signed=False)
    return np.random.Generator(np.random.PCG64(int_seed))


@dataclass(frozen=True)
class Scenario:
    """Immutable procedural scenario specification generated from (seed, difficulty, num_agents)."""

    env_name: str
    seed: int
    difficulty: int
    num_agents: int
    max_steps: int
    spec: Mapping[str, Any]
    spec_digest: str

    def __post_init__(self) -> None:
        validate_scenario_args(self.seed, self.difficulty, self.num_agents)
        if self.max_steps < 1:
            raise ScenarioError(f"max_steps must be >= 1, got {self.max_steps}")
        expected = canonical_digest(
            {
                "env_name": self.env_name,
                "seed": self.seed,
                "difficulty": self.difficulty,
                "num_agents": self.num_agents,
                "max_steps": self.max_steps,
                "spec": self.spec,
            }
        )
        if self.spec_digest != expected:
            raise ScenarioError(
                f"Scenario spec_digest mismatch: expected {expected}, got {self.spec_digest}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize scenario to a canonical dictionary."""
        return {
            "env_name": self.env_name,
            "seed": self.seed,
            "difficulty": self.difficulty,
            "num_agents": self.num_agents,
            "max_steps": self.max_steps,
            "spec": _normalize_for_json(self.spec),
            "spec_digest": self.spec_digest,
        }

    @classmethod
    def build(
        cls,
        *,
        env_name: str,
        seed: int,
        difficulty: int,
        num_agents: int,
        max_steps: int,
        spec: Mapping[str, Any],
    ) -> Scenario:
        """Construct a Scenario and compute its canonical spec_digest."""
        validate_scenario_args(seed, difficulty, num_agents)
        digest = canonical_digest(
            {
                "env_name": env_name,
                "seed": seed,
                "difficulty": difficulty,
                "num_agents": num_agents,
                "max_steps": max_steps,
                "spec": spec,
            }
        )
        return cls(
            env_name=env_name,
            seed=seed,
            difficulty=difficulty,
            num_agents=num_agents,
            max_steps=max_steps,
            spec=spec,
            spec_digest=digest,
        )


def validate_scenario_args(seed: int, difficulty: int, num_agents: int) -> None:
    """Validate common procedural scenario arguments."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ScenarioError(f"seed must be an int, got {type(seed).__name__}")
    if isinstance(difficulty, bool) or not isinstance(difficulty, int):
        raise ScenarioError(f"difficulty must be an int, got {type(difficulty).__name__}")
    if not (MIN_DIFFICULTY <= difficulty <= MAX_DIFFICULTY):
        raise ScenarioError(
            f"difficulty must be in [{MIN_DIFFICULTY}, {MAX_DIFFICULTY}], got {difficulty}"
        )
    if isinstance(num_agents, bool) or not isinstance(num_agents, int):
        raise ScenarioError(f"num_agents must be an int, got {type(num_agents).__name__}")
    if not (MIN_AGENTS <= num_agents <= MAX_AGENTS):
        raise ScenarioError(
            f"num_agents must be in [{MIN_AGENTS}, {MAX_AGENTS}], got {num_agents}"
        )


class ScenarioGenerator(ABC):
    """Abstract procedural scenario generator parameterized by (seed, difficulty, num_agents)."""

    @abstractmethod
    def generate(self, seed: int, difficulty: int, num_agents: int) -> Scenario:
        """Deterministically produce a valid Scenario."""
