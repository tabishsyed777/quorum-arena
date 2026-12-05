"""Bandwidth-limited, topology-aware, optionally noisy communication channel."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

import numpy as np

from quorum_arena.core.types import AgentID


class CommTopology(StrEnum):
    """Connectivity rule governing who can receive messages from whom."""

    ALL_TO_ALL = "all"
    NEIGHBORS = "neighbors"
    SPATIAL_RANGE = "range"


@dataclass(frozen=True)
class CommConfig:
    """Configuration for the inter-agent communication channel."""

    enabled: bool = True
    max_messages_per_step: int = 1
    max_bytes_per_message: int = 128
    topology: CommTopology = CommTopology.ALL_TO_ALL
    comm_range: float | None = None
    noise_prob: float = 0.0
    drop_on_noise: bool = False
    latency_steps: int = 1

    def __post_init__(self) -> None:
        if self.max_messages_per_step < 0:
            raise ValueError("max_messages_per_step must be >= 0")
        if self.max_bytes_per_message < 0:
            raise ValueError("max_bytes_per_message must be >= 0")
        if not (0.0 <= self.noise_prob <= 1.0):
            raise ValueError(f"noise_prob must be in [0.0, 1.0], got {self.noise_prob}")
        if self.latency_steps < 1:
            raise ValueError(f"latency_steps must be >= 1, got {self.latency_steps}")
        if self.topology == CommTopology.SPATIAL_RANGE and (
            self.comm_range is None or self.comm_range < 0.0
        ):
            raise ValueError("SPATIAL_RANGE topology requires comm_range >= 0.0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "max_messages_per_step": self.max_messages_per_step,
            "max_bytes_per_message": self.max_bytes_per_message,
            "topology": self.topology.value,
            "comm_range": self.comm_range,
            "noise_prob": self.noise_prob,
            "drop_on_noise": self.drop_on_noise,
            "latency_steps": self.latency_steps,
        }


@dataclass(frozen=True)
class Message:
    """Single message transmitted over ``CommChannel``."""

    sender: AgentID
    recipient: AgentID | Literal["broadcast"]
    step_sent: int
    payload: str
    corrupted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "sender": self.sender,
            "recipient": self.recipient,
            "step_sent": self.step_sent,
            "payload": self.payload,
            "corrupted": self.corrupted,
        }


def _corrupt_payload(payload: str, rng: np.random.Generator, max_bytes: int) -> str:
    """Deterministically corrupt a text payload while staying within byte limit."""
    if not payload:
        return "?" if max_bytes >= 1 else ""
    raw = bytearray(payload.encode("utf-8", errors="replace"))
    idx = int(rng.integers(0, len(raw)))
    # Replace selected byte with deterministic printable ASCII character
    raw[idx] = ord("a") + int(rng.integers(0, 26))
    corrupted = raw.decode("utf-8", errors="replace")
    while len(corrupted.encode("utf-8")) > max_bytes and len(corrupted) > 0:
        corrupted = corrupted[:-1]
    return corrupted


class CommChannel:
    """Causal, bandwidth-limited communication channel with deterministic delivery.

    Messages are purely observational payloads; ``CommChannel`` cannot mutate game
    state or scores.
    """

    def __init__(self, config: CommConfig | None = None) -> None:
        self.config = config or CommConfig()
        self._agent_ids: tuple[AgentID, ...] = ()
        self._rng: np.random.Generator | None = None
        self._can_reach: Callable[[AgentID, AgentID], bool] = lambda _a, _b: True
        self._queue: dict[int, list[tuple[int, Message]]] = defaultdict(list)
        self._sent_per_step: dict[tuple[int, AgentID], int] = defaultdict(int)
        self._seq: int = 0
        self._stats: dict[str, int] = {
            "submitted": 0,
            "rejected": 0,
            "delivered": 0,
            "dropped": 0,
            "corrupted": 0,
            "bytes_sent": 0,
        }

    def reset(
        self,
        agent_ids: Iterable[AgentID],
        rng: np.random.Generator,
        can_communicate_fn: Callable[[AgentID, AgentID], bool] | None = None,
    ) -> None:
        """Reset queues and delivery state for a new episode."""
        self._agent_ids = tuple(sorted(agent_ids))
        self._rng = rng
        self._can_reach = can_communicate_fn or (lambda _a, _b: True)
        self._queue.clear()
        self._sent_per_step.clear()
        self._seq = 0
        for k in self._stats:
            self._stats[k] = 0

    def submit(
        self,
        sender: AgentID,
        recipient: AgentID | Literal["broadcast"],
        payload: str | bytes,
        step: int,
    ) -> bool:
        """Attempt to enqueue a message for future delivery.

        Returns True if accepted under enabled, rate-limit, and byte-cap rules.
        """
        if not self.config.enabled:
            self._stats["rejected"] += 1
            return False
        if sender not in self._agent_ids:
            self._stats["rejected"] += 1
            return False
        if recipient != "broadcast" and recipient not in self._agent_ids:
            self._stats["rejected"] += 1
            return False
        if self._sent_per_step[(step, sender)] >= self.config.max_messages_per_step:
            self._stats["rejected"] += 1
            return False

        text = payload.decode("utf-8", errors="replace") if isinstance(payload, bytes) else str(payload)
        byte_len = len(text.encode("utf-8"))
        if byte_len > self.config.max_bytes_per_message:
            self._stats["rejected"] += 1
            return False

        self._sent_per_step[(step, sender)] += 1
        deliver_step = step + self.config.latency_steps
        msg = Message(
            sender=sender,
            recipient=recipient,
            step_sent=step,
            payload=text,
            corrupted=False,
        )
        self._queue[deliver_step].append((self._seq, msg))
        self._seq += 1
        self._stats["submitted"] += 1
        self._stats["bytes_sent"] += byte_len
        return True

    def deliver(self, step: int) -> dict[AgentID, list[Message]]:
        """Deliver all messages scheduled for ``step`` in canonical deterministic order."""
        inbox: dict[AgentID, list[Message]] = {aid: [] for aid in self._agent_ids}
        if not self.config.enabled:
            self._queue.pop(step, None)
            return inbox

        queued = self._queue.pop(step, [])
        # Sort canonically by sender ID, then sequence index
        queued.sort(key=lambda item: (item[1].sender, item[0]))

        rng = self._rng
        for _seq, msg in queued:
            targets = (
                [aid for aid in self._agent_ids if aid != msg.sender]
                if msg.recipient == "broadcast"
                else [msg.recipient]
            )
            for target in targets:
                if self.config.topology != CommTopology.ALL_TO_ALL and not self._can_reach(
                    msg.sender, target
                ):
                    self._stats["dropped"] += 1
                    continue

                delivered_msg = msg
                if (
                    self.config.noise_prob > 0.0
                    and rng is not None
                    and float(rng.random()) < self.config.noise_prob
                ):
                    if self.config.drop_on_noise:
                        self._stats["dropped"] += 1
                        continue
                    delivered_msg = Message(
                        sender=msg.sender,
                        recipient=msg.recipient,
                        step_sent=msg.step_sent,
                        payload=_corrupt_payload(
                            msg.payload, rng, self.config.max_bytes_per_message
                        ),
                        corrupted=True,
                    )
                    self._stats["corrupted"] += 1

                inbox[target].append(delivered_msg)
                self._stats["delivered"] += 1

        return inbox

    def stats(self) -> dict[str, int]:
        """Return a copy of channel delivery statistics."""
        return dict(self._stats)
