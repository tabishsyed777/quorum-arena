"""Abstract base multi-agent environment with strict lifecycle and reward/score separation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from quorum_arena.core.comm import CommChannel, CommConfig, Message
from quorum_arena.core.replay import ReplayLogger
from quorum_arena.core.scenario import Scenario, ScenarioGenerator, make_rng
from quorum_arena.core.scorer import Scorer, verify_score_breakdown
from quorum_arena.core.types import (
    AgentID,
    InvalidActionError,
    LifecycleError,
    RewardMode,
    ScoreBreakdown,
    StepOutput,
    canonical_agent_ids,
    mix_rewards,
)


class BaseMultiAgentEnv(ABC):
    """Shared base class for all QuorumArena multi-agent environments.

    Enforces:
    - Strict lifecycle state machine (reset before step, no step after done, idempotent close)
    - Isolated per-instance PCG64 RNGs
    - Bandwidth-limited CommChannel with explicit enabled ablation switch
    - Strict separation between RL rewards and engine-authoritative ScoreBreakdown
    - Deterministic JSONL trajectory replay logging
    """

    env_name: str = "base"

    def __init__(
        self,
        *,
        reward_mode: RewardMode = RewardMode.TEAM,
        reward_alpha: float = 0.5,
        comm_config: CommConfig | None = None,
        replay_path: Path | None = None,
    ) -> None:
        self._reward_mode = reward_mode
        self._reward_alpha = reward_alpha
        self._comm_config = comm_config or CommConfig()
        self._comm = CommChannel(self._comm_config)
        self._replay_path = replay_path
        self._replay: ReplayLogger | None = None

        self._scenario: Scenario | None = None
        self._agent_ids: tuple[AgentID, ...] = ()
        self._rng: np.random.Generator | None = None
        self._step_count: int = 0
        self._initialized: bool = False
        self._done: bool = False
        self._closed: bool = False
        self._last_comm_out: list[Message] = []

    @property
    def agent_ids(self) -> tuple[AgentID, ...]:
        """Return canonical sorted tuple of agent IDs in the current episode."""
        return self._agent_ids

    @property
    def scenario(self) -> Scenario:
        """Return the active episode's immutable Scenario."""
        if self._scenario is None:
            raise LifecycleError("Environment has not been reset.")
        return self._scenario

    @property
    def step_count(self) -> int:
        """Return number of elapsed steps in current episode."""
        return self._step_count

    @property
    def comm_channel(self) -> CommChannel:
        """Return the episode's communication channel."""
        return self._comm

    @property
    def is_done(self) -> bool:
        """Return whether the current episode has terminated or truncated."""
        return self._done

    def env_config(self) -> dict[str, Any]:
        """Return serializable environment configuration for replay reproduction."""
        return {
            "env_name": self.env_name,
            "reward_mode": self._reward_mode.value,
            "reward_alpha": self._reward_alpha,
            "comm_config": self._comm_config.to_dict(),
        }

    def reset(
        self,
        *,
        seed: int,
        difficulty: int = 1,
        num_agents: int = 4,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[AgentID, Any], dict[AgentID, dict[str, Any]]]:
        """Reset the environment to a deterministic initial state."""
        if self._replay is not None:
            self._replay.close()
            self._replay = None

        self._closed = False
        self._done = False
        self._step_count = 0
        self._last_comm_out = []

        self._agent_ids = canonical_agent_ids(num_agents)
        self._scenario = self._get_scenario_generator().generate(seed, difficulty, num_agents)
        self._rng = make_rng(seed, self.env_name, difficulty, num_agents)
        comm_rng = make_rng(seed, self.env_name, "comm", difficulty, num_agents)

        self._reset_engine(self._scenario, self._rng, options)
        self._comm.reset(self._agent_ids, comm_rng, self._can_communicate)
        self._initialized = True

        empty_inbox: dict[AgentID, list[Message]] = {aid: [] for aid in self._agent_ids}
        observations = self._build_observations(empty_inbox)
        infos = self._build_infos()

        if self._replay_path is not None:
            self._replay = ReplayLogger(self._replay_path)
            self._replay.open(self._scenario, self.env_config(), options)
            self._replay.log_reset(observations)

        return observations, infos

    def step(self, actions: dict[AgentID, Any]) -> StepOutput:
        """Advance the environment by one synchronous multi-agent step."""
        if self._closed:
            raise LifecycleError("Cannot step a closed environment.")
        if not self._initialized or self._scenario is None:
            raise LifecycleError("Cannot call step() before reset().")
        if self._done:
            raise LifecycleError("Cannot call step() after episode has ended.")
        if not isinstance(actions, dict):
            raise InvalidActionError(f"actions must be a dict, got {type(actions).__name__}")

        expected_keys = set(self._agent_ids)
        provided_keys = set(actions.keys())
        if provided_keys != expected_keys:
            missing = sorted(expected_keys - provided_keys)
            extra = sorted(provided_keys - expected_keys)
            raise InvalidActionError(
                f"Action keys mismatch. Missing={missing}, Extra={extra}"
            )

        validated_actions: dict[AgentID, Any] = {}
        comm_out: list[Message] = []
        raw_step = self._step_count

        for aid in self._agent_ids:
            primary_action, outgoing_msgs = self._extract_action_and_comm(aid, actions[aid])
            validated_actions[aid] = self._validate_action(aid, primary_action)
            for recipient, payload in outgoing_msgs:
                accepted = self._comm.submit(aid, recipient, payload, step=raw_step)
                if accepted:
                    comm_out.append(
                        Message(
                            sender=aid,
                            recipient=recipient,
                            step_sent=raw_step,
                            payload=payload.decode("utf-8", errors="replace")
                            if isinstance(payload, bytes)
                            else str(payload),
                            corrupted=False,
                        )
                    )

        self._last_comm_out = comm_out
        self._step_count += 1

        reward_ind, reward_team, baseline_delta = self._apply_actions(validated_actions)
        terminations, truncations = self._check_terminations()

        # Enforce scenario horizon truncation
        if self._step_count >= self._scenario.max_steps:
            for aid in self._agent_ids:
                if not terminations[aid]:
                    truncations[aid] = True

        incoming_messages = self._comm.deliver(self._step_count)
        observations = self._build_observations(incoming_messages)
        infos = self._build_infos()
        rewards = mix_rewards(
            agent_ids=self._agent_ids,
            reward_individual=reward_ind,
            reward_team=reward_team,
            baseline_delta=baseline_delta,
            mode=self._reward_mode,
            alpha=self._reward_alpha,
        )

        for aid in self._agent_ids:
            infos[aid]["reward_individual"] = float(reward_ind.get(aid, 0.0))
            infos[aid]["reward_team"] = float(reward_team)
            infos[aid]["comm_stats"] = self._comm.stats()

        self._done = all(terminations[aid] or truncations[aid] for aid in self._agent_ids)

        output = StepOutput(
            observations=observations,
            rewards=rewards,
            reward_individual={aid: float(reward_ind.get(aid, 0.0)) for aid in self._agent_ids},
            reward_team=float(reward_team),
            terminations=terminations,
            truncations=truncations,
            infos=infos,
        )

        if self._replay is not None:
            # Store canonical serialized actions
            serializable_actions = {aid: actions[aid] for aid in self._agent_ids}
            self._replay.log_step(self._step_count, serializable_actions, comm_out, output)
            if self._done:
                score = self.get_score()
                self._replay.finalize(score)

        return output

    def get_score(self) -> ScoreBreakdown:
        """Compute verifiable ScoreBreakdown strictly from internal engine state."""
        if not self._initialized or self._scenario is None:
            raise LifecycleError("Cannot compute score before reset().")
        breakdown = self._get_scorer().score(self._get_engine_state(), self._scenario)
        verify_score_breakdown(breakdown)
        return breakdown

    def close(self) -> None:
        """Idempotently close environment and flush any open replay logger."""
        if self._replay is not None:
            self._replay.close()
            self._replay = None
        self._closed = True

    def _extract_action_and_comm(
        self, agent_id: AgentID, action: Any
    ) -> tuple[Any, list[tuple[AgentID | str, str | bytes]]]:
        """Separate optional communication payloads from primary action."""
        if isinstance(action, dict) and "action" in action:
            msgs: list[tuple[AgentID | str, str | bytes]] = []
            raw_comm = action.get("comm")
            if raw_comm is not None:
                if isinstance(raw_comm, dict):
                    msgs.append(
                        (str(raw_comm.get("recipient", "broadcast")), raw_comm.get("payload", ""))
                    )
                elif isinstance(raw_comm, list | tuple):
                    for item in raw_comm:
                        if isinstance(item, dict):
                            msgs.append(
                                (str(item.get("recipient", "broadcast")), item.get("payload", ""))
                            )
            return action["action"], msgs
        return action, []

    def _can_communicate(self, sender: AgentID, recipient: AgentID) -> bool:
        """Override in spatially/graph-constrained environments for topology checks."""
        return True

    @abstractmethod
    def _get_scenario_generator(self) -> ScenarioGenerator:
        """Return the environment's ScenarioGenerator."""

    @abstractmethod
    def _get_scorer(self) -> Scorer:
        """Return the environment's Scorer."""

    @abstractmethod
    def _reset_engine(
        self,
        scenario: Scenario,
        rng: np.random.Generator,
        options: dict[str, Any] | None,
    ) -> None:
        """Initialize environment-specific internal engine state."""

    @abstractmethod
    def _validate_action(self, agent_id: AgentID, action: Any) -> Any:
        """Validate and normalize an agent's primary action, or raise InvalidActionError."""

    @abstractmethod
    def _apply_actions(
        self, actions: dict[AgentID, Any]
    ) -> tuple[dict[AgentID, float], float, float]:
        """Advance engine state and return (reward_individual, reward_team, baseline_delta)."""

    @abstractmethod
    def _check_terminations(self) -> tuple[dict[AgentID, bool], dict[AgentID, bool]]:
        """Return (terminations, truncations) dicts for all agents."""

    @abstractmethod
    def _build_observations(
        self, incoming_messages: dict[AgentID, list[Message]]
    ) -> dict[AgentID, Any]:
        """Build partial observations for each agent."""

    @abstractmethod
    def _build_infos(self) -> dict[AgentID, dict[str, Any]]:
        """Build auxiliary public per-agent info dicts."""

    @abstractmethod
    def _get_engine_state(self) -> Any:
        """Return internal engine state exclusively for the Scorer."""

    @abstractmethod
    def get_public_state(self) -> dict[str, Any]:
        """Return public observable state (never leaking hidden ground truth)."""

    @abstractmethod
    def action_space(self, agent_id: AgentID) -> gym.Space[Any]:
        """Return Gymnasium action space for ``agent_id``."""

    @abstractmethod
    def observation_space(self, agent_id: AgentID) -> gym.Space[Any]:
        """Return Gymnasium observation space for ``agent_id``."""
