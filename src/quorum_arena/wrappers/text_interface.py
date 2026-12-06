"""Text & tool-call interface adapter allowing LLM agents to play any QuorumArena env."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np

from quorum_arena.core.base_env import BaseMultiAgentEnv
from quorum_arena.core.scenario import canonical_json
from quorum_arena.core.types import AgentID, InvalidActionError


@dataclass(frozen=True)
class ToolCall:
    """Structured tool call emitted by an LLM agent."""

    name: str
    arguments: dict[str, Any]


class TextEnvAdapter:
    """Converts observations to structured prompts and parses LLM tool calls into env actions."""

    def __init__(self, env: BaseMultiAgentEnv) -> None:
        self.env = env

    def tool_schemas(self, agent_id: AgentID) -> list[dict[str, Any]]:
        """Return OpenAI/Anthropic-compatible JSON tool schemas for ``agent_id``."""
        space = self.env.action_space(agent_id)
        action_prop = self._space_to_json_schema(space)

        schemas: list[dict[str, Any]] = [
            {
                "type": "function",
                "function": {
                    "name": "submit_action",
                    "description": (
                        f"Submit the action for {agent_id} in environment {self.env.env_name}."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": action_prop,
                            "comm_recipient": {
                                "type": "string",
                                "description": "Optional agent ID or 'broadcast' to message.",
                            },
                            "comm_payload": {
                                "type": "string",
                                "description": "Optional text message within channel byte cap.",
                            },
                        },
                        "required": ["action"],
                    },
                },
            }
        ]
        return schemas

    def render_observation(
        self,
        agent_id: AgentID,
        observation: Any,
        info: dict[str, Any],
        *,
        compact: bool = False,
    ) -> str:
        """Render a deterministic structured text prompt for an LLM agent."""
        filtered_info = {
            k: self._to_plain(v)
            for k, v in sorted(info.items())
            if k not in ("reward_individual", "reward_team", "comm_stats", "marginal_values")
        }
        if compact:
            space = self.env.action_space(agent_id)
            n_acts = int(space.n) if isinstance(space, gym.spaces.Discrete) else 2
            payload: dict[str, Any] = {
                "env": self.env.env_name,
                "agent": agent_id,
                "step": self.env.step_count,
                "info": filtered_info,
                "valid_action": f"0..{n_acts - 1}",
            }
            return f"Reply JSON {{\"action\": <int>}}.\n{canonical_json(payload)}"

        full_payload = {
            "env_name": self.env.env_name,
            "agent_id": agent_id,
            "step": self.env.step_count,
            "observation": self._to_plain(observation),
            "info": {
                k: self._to_plain(v)
                for k, v in sorted(info.items())
                if k not in ("reward_individual", "reward_team")
            },
            "action_schema": self._space_to_json_schema(self.env.action_space(agent_id)),
        }
        return (
            f"You are {agent_id} in {self.env.env_name} (step {self.env.step_count}).\n"
            f"Choose a valid action by calling `submit_action`.\n"
            f"STATE:\n{canonical_json(full_payload)}"
        )

    def parse_tool_call(self, agent_id: AgentID, call: ToolCall | str) -> Any:
        """Parse and validate an LLM ToolCall or JSON string into a valid engine action."""
        if isinstance(call, str):
            try:
                parsed = json.loads(call)
            except json.JSONDecodeError as exc:
                raise InvalidActionError(f"Invalid JSON tool call for {agent_id}: {exc}") from exc
            if isinstance(parsed, dict) and "name" in parsed and "arguments" in parsed:
                call = ToolCall(name=str(parsed["name"]), arguments=dict(parsed["arguments"]))
            elif isinstance(parsed, dict) and "action" in parsed:
                call = ToolCall(name="submit_action", arguments=parsed)
            else:
                raise InvalidActionError(f"Malformed tool payload for {agent_id}: {parsed}")

        if call.name != "submit_action":
            raise InvalidActionError(f"Unknown tool name '{call.name}' for {agent_id}")
        if "action" not in call.arguments:
            raise InvalidActionError(f"Missing 'action' argument for {agent_id}")

        raw_action = call.arguments["action"]
        space = self.env.action_space(agent_id)
        coerced = self._coerce_to_space(raw_action, space, agent_id)

        if "comm_payload" in call.arguments and call.arguments["comm_payload"] is not None:
            return {
                "action": coerced,
                "comm": {
                    "recipient": str(call.arguments.get("comm_recipient", "broadcast")),
                    "payload": str(call.arguments["comm_payload"]),
                },
            }
        return coerced

    def _space_to_json_schema(self, space: gym.Space[Any]) -> dict[str, Any]:
        if isinstance(space, gym.spaces.Discrete):
            return {
                "type": "integer",
                "minimum": int(space.start),
                "maximum": int(space.start + space.n - 1),
            }
        if isinstance(space, gym.spaces.MultiDiscrete):
            return {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": len(space.nvec),
                "maxItems": len(space.nvec),
                "description": f"MultiDiscrete bounds: {space.nvec.tolist()}",
            }
        if isinstance(space, gym.spaces.Box):
            return {
                "type": "array",
                "items": {"type": "number"},
                "description": f"Box shape={space.shape}",
            }
        if isinstance(space, gym.spaces.Dict):
            return {
                "type": "object",
                "properties": {k: self._space_to_json_schema(v) for k, v in space.spaces.items()},
                "required": list(space.spaces.keys()),
            }
        return {"description": repr(space)}

    def _coerce_to_space(self, raw: Any, space: gym.Space[Any], agent_id: AgentID) -> Any:
        if isinstance(space, gym.spaces.Discrete):
            if isinstance(raw, bool) or not isinstance(raw, int):
                raise InvalidActionError(f"Expected int action for {agent_id}, got {raw!r}")
            if not space.contains(raw):
                raise InvalidActionError(f"Action {raw} out of bounds for {agent_id} ({space})")
            return int(raw)
        if isinstance(space, gym.spaces.MultiDiscrete):
            if not isinstance(raw, list | tuple):
                raise InvalidActionError(f"Expected sequence for {agent_id}, got {raw!r}")
            arr = np.asarray(raw, dtype=np.int64)
            if not space.contains(arr):
                raise InvalidActionError(f"Action {raw} outside MultiDiscrete {space}")
            return arr.tolist()
        if isinstance(space, gym.spaces.Box):
            if not isinstance(raw, list | tuple):
                raise InvalidActionError(f"Expected float list for {agent_id}, got {raw!r}")
            arr = np.asarray(raw, dtype=space.dtype)
            if not space.contains(arr):
                raise InvalidActionError(f"Action {raw} outside Box {space}")
            return arr.tolist()
        if isinstance(space, gym.spaces.Dict):
            if not isinstance(raw, dict):
                raise InvalidActionError(f"Expected dict action for {agent_id}, got {raw!r}")
            out: dict[str, Any] = {}
            for key, sub_space in space.spaces.items():
                if key not in raw:
                    raise InvalidActionError(f"Missing key '{key}' in dict action for {agent_id}")
                out[key] = self._coerce_to_space(raw[key], sub_space, agent_id)
            return out
        return raw

    def _to_plain(self, obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, dict):
            return {str(k): self._to_plain(v) for k, v in obj.items()}
        if isinstance(obj, list | tuple):
            return [self._to_plain(x) for x in obj]
        return obj
