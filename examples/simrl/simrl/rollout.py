# Copyright 2026 Individual Contributor
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Collect multi-turn policy trajectories and score the resulting task state."""

import re
from dataclasses import dataclass, field

from .world import PARAMETERS, apply_changes, execute

_TOOL = re.compile(r"<tool_call>\s*<function=(\w+)>\n(.*?)</function>\s*</tool_call>", re.S)
_PARAMETER = re.compile(r"<parameter=(\w+)>(.*?)</parameter>", re.S)
_TOOL_MARKER = re.compile(r"</?(?:tool_call|function|parameter)\b")


def _parameter_text(text):
    # The Qwen template frames each argument with one newline on each side.
    return text.removeprefix("\n").removesuffix("\n")


def parse_reply(text):
    reasoning, separator, content = text.partition("</think>")
    if not separator:
        reasoning, content = "", text
        if "<think>" in content:
            raise ValueError("Unclosed reasoning block")
    reasoning = reasoning.removeprefix("<think>").strip()
    first_call = content.find("<tool_call>")
    if first_call < 0:
        if _TOOL_MARKER.search(content):
            raise ValueError("Malformed tool call")
        return reasoning, content.strip(), []

    explanation = content[:first_call].strip()
    if _TOOL_MARKER.search(explanation):
        raise ValueError("Malformed tool call prefix")
    remaining = content[first_call:].strip()
    calls = []
    while remaining:
        match = _TOOL.match(remaining)
        if not match:
            raise ValueError("Malformed Qwen tool call")
        name, arguments = match.groups()
        args = {}
        arguments = arguments.strip()
        while arguments:
            parameter = _PARAMETER.match(arguments)
            if not parameter:
                raise ValueError("Malformed Qwen tool argument")
            key, value = parameter.groups()
            if key in args:
                raise ValueError("Duplicate tool argument")
            args[key] = _parameter_text(value)
            arguments = arguments[parameter.end() :].strip()
        if name not in PARAMETERS or set(args) != PARAMETERS[name]:
            raise ValueError("Unknown tool or incorrect arguments")
        calls.append({"name": name, "arguments": args})
        remaining = remaining[match.end() :].strip()
    return reasoning, explanation, calls


@dataclass
class Turn:
    input_ids: list[int]
    output_ids: list[int]


@dataclass
class Episode:
    turns: list[Turn] = field(default_factory=list)
    reward: int = 0
    reward_shadow: int = 0
    end: str = "turn_limit"
    observations: int = 0
    observation_matches: int = 0
    state_matches: int = 0


def collect(task, policy, world, max_turns, reward_source="lwm"):
    """Only simulated observations enter the policy context."""
    if reward_source not in ("lwm", "deterministic"):
        raise ValueError("reward_source must be 'lwm' or 'deterministic'")
    messages = [
        {
            "role": "system",
            "content": "Complete the user's request using the available filesystem tools. The only directory is "
            "/workspace. Finish after the requested changes are complete.",
        },
        {"role": "user", "content": task.instruction},
    ]
    actual = dict(task.initial)
    simulated = dict(task.initial)
    history = []
    episode = Episode()

    for _ in range(max_turns):
        generated = policy.sample(messages)
        if generated is None:
            episode.end = "context_limit"
            break
        turn, text, stopped = generated
        episode.turns.append(turn)
        if not stopped:
            episode.end = "generation_limit"
            break
        try:
            reasoning, content, calls = parse_reply(text)
        except ValueError:
            episode.end = "invalid_tool_call"
            break
        if not calls:
            episode.end = "final"
            break
        if len(calls) > 8:
            episode.end = "too_many_tool_calls"
            break

        messages.append(
            {
                "role": "assistant",
                "content": content,
                "reasoning_content": reasoning,
                "tool_calls": [{"type": "function", "function": call} for call in calls],
            }
        )
        for call in calls:
            simulated_observation, changes = world.observe(task, history, call)
            before = dict(actual)
            oracle = execute(actual, call["name"], call["arguments"])
            episode.observations += 1
            episode.observation_matches += int(simulated_observation == oracle)
            # Score the patch as a state transition: applying the simulator's claim to the
            # true prior state must reproduce the deterministic post-state. Comparing
            # resulting states (not patches) tolerates rewrites that change nothing.
            episode.state_matches += int(apply_changes(dict(before), changes) == actual)
            apply_changes(simulated, changes)
            history.append((call, simulated_observation))
            # Escape framing tokens in the tool role before rendering Qwen's chat template.
            text = "\n".join(block["text"] for block in simulated_observation["content"])
            text = text.replace("<", "\\u003c") if "<|" in text else text
            if simulated_observation["isError"] and not text.startswith("Error:"):
                text = "Error: " + text
            messages.append({"role": "tool", "content": text})

    reward_shadow = int(episode.end == "final" and actual == task.expected)
    reward_simulated = int(episode.end == "final" and simulated == task.expected)
    episode.reward_shadow = reward_shadow
    episode.reward = reward_simulated if reward_source == "lwm" else reward_shadow
    return episode


def leave_one_out(rewards):
    if len(rewards) < 2:
        raise ValueError("Leave-one-out requires at least two rollouts")
    total = sum(rewards)
    return [reward - (total - reward) / (len(rewards) - 1) for reward in rewards]
