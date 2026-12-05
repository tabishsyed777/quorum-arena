"""LLM agent policy running via TextEnvAdapter message and tool-call loop."""

from __future__ import annotations

import json
import os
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
    """HTTP tool-calling LLM client using OpenAI-compatible chat completions API."""

    def __init__(
        self,
        *,
        model: str = "gpt-4o-mini",
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str = "https://api.openai.com/v1/chat/completions",
        timeout_s: float = 20.0,
    ) -> None:
        self.model = model
        self.api_key = os.environ.get(api_key_env, "")
        self.base_url = base_url
        self.timeout_s = timeout_s

    def complete(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]],
    ) -> ToolCall:
        if not self.api_key:
            raise RuntimeError("API key environment variable is not set for OpenAICompatibleLLMClient")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": "submit_action"}},
            "temperature": 0.0,
        }
        req = urllib.request.Request(
            self.base_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = data["choices"][0]["message"]
        tc = msg["tool_calls"][0]["function"]
        return ToolCall(name=str(tc["name"]), arguments=json.loads(tc["arguments"]))


class LLMPolicy:
    """Policy running an LLM via ``TextEnvAdapter`` with schema validation & fallback."""

    def __init__(
        self,
        env: BaseMultiAgentEnv,
        client: LLMClient,
        *,
        max_retries: int = 1,
        fallback_action: int = 0,
    ) -> None:
        self._adapter = TextEnvAdapter(env)
        self._client = client
        self._max_retries = max_retries
        self._fallback_action = fallback_action
        self._agent_id: AgentID = "agent_00"
        self.invalid_calls = 0
        self.total_calls = 0

    def reset(self, agent_id: AgentID, scenario_public: dict[str, Any]) -> None:
        self._agent_id = agent_id

    def act(
        self,
        observation: Any,
        action_space: gym.Space[Any],
        info: dict[str, Any],
    ) -> Any:
        prompt = self._adapter.render_observation(self._agent_id, observation, info)
        tools = self._adapter.tool_schemas(self._agent_id)
        sys_prompt = (
            "You are a rational multi-agent reinforcement learning agent. "
            "Call `submit_action` with a valid integer action."
        )
        for _attempt in range(self._max_retries + 1):
            self.total_calls += 1
            raw = self._client.complete(
                system_prompt=sys_prompt, user_prompt=prompt, tools=tools
            )
            try:
                return self._adapter.parse_tool_call(self._agent_id, raw)
            except InvalidActionError:
                self.invalid_calls += 1
        return (
            int(action_space.start)
            if isinstance(action_space, gym.spaces.Discrete)
            else self._fallback_action
        )
