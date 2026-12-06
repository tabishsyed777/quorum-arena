"""LLM agent policy running via TextEnvAdapter message and tool-call loop."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Protocol, runtime_checkable

import gymnasium as gym

from quorum_arena.core.base_env import BaseMultiAgentEnv
from quorum_arena.core.types import AgentID, InvalidActionError
from quorum_arena.wrappers.text_interface import TextEnvAdapter, ToolCall


@runtime_checkable
class LLMClient(Protocol):
    """Protocol for an LLM backend returning a tool call or JSON action payload."""

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]],
    ) -> ToolCall | str: ...


class RuleGuidedToolLLMClient:
    """Deterministic local tool-calling LLM simulator for offline CI and harness verification.

    Reads ONLY the rendered text prompt (JSON STATE block) emitted by TextEnvAdapter
    and emits a structured ToolCall without accessing any hidden engine fields.
    """

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]],
    ) -> ToolCall:
        marker = "STATE:\n"
        idx = user_prompt.find(marker)
        if idx == -1:
            return ToolCall(name="submit_action", arguments={"action": 0})
        state = json.loads(user_prompt[idx + len(marker) :])
        env_name = state.get("env_name", "")
        obs = state.get("observation", [])
        info = state.get("info", {})

        if env_name == "gridlock" and isinstance(obs, list) and len(obs) >= 9:
            ns_q = float(obs[0]) + float(obs[1])
            ew_q = float(obs[2]) + float(obs[3])
            cur_phase = round(float(obs[8]))
            if cur_phase == 0:
                act = 1 if (ns_q < 1.0 and ew_q >= 1.0) or (ew_q > ns_q + 3.0) else 0
            else:
                act = 0 if (ew_q < 1.0 and ns_q >= 1.0) or (ns_q > ew_q + 3.0) else 1
            return ToolCall(
                name="submit_action",
                arguments={
                    "action": act,
                    "comm_recipient": "broadcast",
                    "comm_payload": f"{ns_q + ew_q:.1f}",
                },
            )

        if env_name == "bazaar":
            orders = info.get("visible_orders", [])
            if orders:
                return ToolCall(name="submit_action", arguments={"action": 65})
            return ToolCall(name="submit_action", arguments={"action": 0})

        if env_name == "beacon":
            pos = info.get("pos", [0, 0])
            depot = info.get("depot", [0, 0])
            vis = info.get("visible_beacons", [])
            if info.get("carrying") is not None:
                if max(abs(pos[0] - depot[0]), abs(pos[1] - depot[1])) <= 1:
                    return ToolCall(name="submit_action", arguments={"action": 6})
                dr, dc = depot[0] - pos[0], depot[1] - pos[1]
                act = (2 if dr > 0 else 1) if abs(dr) >= abs(dc) else (3 if dc > 0 else 4)
                return ToolCall(name="submit_action", arguments={"action": act})
            if vis:
                bpos = vis[0]["pos"]
                if max(abs(pos[0] - bpos[0]), abs(pos[1] - bpos[1])) <= 1:
                    return ToolCall(name="submit_action", arguments={"action": 5})
                dr, dc = bpos[0] - pos[0], bpos[1] - pos[1]
                act = (2 if dr > 0 else 1) if abs(dr) >= abs(dc) else (3 if dc > 0 else 4)
                return ToolCall(
                    name="submit_action",
                    arguments={
                        "action": act,
                        "comm_recipient": "broadcast",
                        "comm_payload": f"B:{bpos[0]},{bpos[1]}",
                    },
                )
            # Move toward step-based exploration direction
            step = int(state.get("step", 0))
            return ToolCall(name="submit_action", arguments={"action": (step % 4) + 1})

        return ToolCall(name="submit_action", arguments={"action": 0})


class OpenAICompatibleLLMClient:
    """HTTP tool-calling LLM client supporting local Ollama and OpenAI-compatible endpoints."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 32,
        json_mode: bool = False,
        timeout_s: float = 30.0,
    ) -> None:
        self.model = model or os.environ.get("QUORUM_LLM_MODEL") or os.environ.get("OPENAI_MODEL") or "qwen2.5:3b"
        self.base_url = (
            base_url
            or os.environ.get("QUORUM_LLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or "http://localhost:11434/v1/chat/completions"
        )
        self.api_key = os.environ.get("QUORUM_LLM_API_KEY") or os.environ.get(api_key_env, "")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.json_mode = json_mode
        self.timeout_s = timeout_s

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]],
    ) -> ToolCall | str:
        is_local = "localhost" in self.base_url or "127.0.0.1" in self.base_url
        if not self.api_key and not is_local:
            raise RuntimeError(
                "API key environment variable is not set for non-local OpenAICompatibleLLMClient"
            )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        else:
            payload["tools"] = tools
            payload["tool_choice"] = {"type": "function", "function": {"name": "submit_action"}}

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            self.base_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = data["choices"][0]["message"]
        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            tc = tool_calls[0]["function"]
            raw_args = tc["arguments"]
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            return ToolCall(name=str(tc["name"]), arguments=args)
        return str(msg.get("content", ""))


class LLMPolicy:
    """Policy running an LLM via ``TextEnvAdapter`` with schema validation & fallback."""

    def __init__(
        self,
        env: BaseMultiAgentEnv,
        client: LLMClient,
        *,
        max_retries: int = 1,
        fallback_action: int = 0,
        compact: bool = False,
    ) -> None:
        self._adapter = TextEnvAdapter(env)
        self._client = client
        self._max_retries = max_retries
        self._fallback_action = fallback_action
        self._compact = compact
        self._agent_id: AgentID = "agent_00"
        self.invalid_calls = 0
        self.timeout_calls = 0
        self.total_calls = 0

    def reset(self, agent_id: AgentID, scenario_public: dict[str, Any]) -> None:
        self._agent_id = agent_id

    def act(
        self,
        observation: Any,
        action_space: gym.Space[Any],
        info: dict[str, Any],
    ) -> Any:
        prompt = self._adapter.render_observation(
            self._agent_id, observation, info, compact=self._compact
        )
        tools = [] if self._compact else self._adapter.tool_schemas(self._agent_id)
        sys_prompt = (
            "Reply JSON {\"action\": <int>}."
            if self._compact
            else "You are a rational multi-agent reinforcement learning agent. Call `submit_action` with a valid integer action."
        )
        for _attempt in range(self._max_retries + 1):
            self.total_calls += 1
            try:
                raw = self._client.complete(
                    system_prompt=sys_prompt, user_prompt=prompt, tools=tools
                )
                return self._adapter.parse_tool_call(self._agent_id, raw)
            except (TimeoutError, urllib.error.URLError):
                self.timeout_calls += 1
                self.invalid_calls += 1
            except (InvalidActionError, json.JSONDecodeError, ValueError, KeyError):
                self.invalid_calls += 1
        return (
            int(action_space.start)
            if isinstance(action_space, gym.spaces.Discrete)
            else self._fallback_action
        )
