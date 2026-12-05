"""Unit tests for PettingZoo Parallel/AEC adapters and LLM TextEnvAdapter."""

from __future__ import annotations

import pytest
from pettingzoo.test import api_test, parallel_api_test
from tests.unit.test_core_framework import _ToyEnv

from quorum_arena.core import InvalidActionError
from quorum_arena.wrappers import QuorumParallelEnv, TextEnvAdapter, ToolCall, make_aec_env


def test_pettingzoo_parallel_api_compliance() -> None:
    p_env = QuorumParallelEnv(_ToyEnv(), default_seed=5, default_difficulty=1, default_num_agents=3)
    parallel_api_test(p_env, num_cycles=20)
    p_env.close()


def test_pettingzoo_aec_api_compliance() -> None:
    aec_env = make_aec_env(_ToyEnv(), default_seed=5, default_difficulty=1, default_num_agents=3)
    api_test(aec_env, num_cycles=20)
    aec_env.close()


def test_text_interface_prompt_and_tool_call_parsing() -> None:
    env = _ToyEnv()
    obs, infos = env.reset(seed=11, difficulty=2, num_agents=2)
    adapter = TextEnvAdapter(env)

    schemas = adapter.tool_schemas("agent_00")
    assert schemas[0]["function"]["name"] == "submit_action"

    prompt = adapter.render_observation("agent_00", obs["agent_00"], infos["agent_00"])
    assert "agent_00" in prompt
    assert "toy_counter" in prompt

    act0 = adapter.parse_tool_call(
        "agent_00",
        ToolCall(
            name="submit_action",
            arguments={"action": 2, "comm_recipient": "agent_01", "comm_payload": "hi"},
        ),
    )
    act1 = adapter.parse_tool_call("agent_01", '{"action": 1}')
    out = env.step({"agent_00": act0, "agent_01": act1})
    assert out.reward_team == 3.0

    with pytest.raises(InvalidActionError):
        adapter.parse_tool_call("agent_00", ToolCall(name="submit_action", arguments={"action": 99}))
    with pytest.raises(InvalidActionError):
        adapter.parse_tool_call("agent_00", "{not valid json")
    env.close()
