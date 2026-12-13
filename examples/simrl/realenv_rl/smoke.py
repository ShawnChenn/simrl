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

"""Check AppWorld, simulated rollout wiring, or the GSPO objective."""

import argparse
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .paths import APPWORLD_DATA, APPWORLD_PYTHON
from .rollout import Turn, Worker, collect, parse_action, prepare_root


def check_objective():
    import torch

    from .gspo import clipped_loss, group_advantages, loss_and_slope

    advantages = group_advantages([0.0, 1.0])
    assert advantages == [-1.0, 1.0]
    assert group_advantages([0.25, 0.25]) == [0.0, 0.0]
    assert loss_and_slope(0.0, 0.0, 1.0, 0.0003, 0.0004) == (-1.0, -1.0, 1.0)
    assert loss_and_slope(math.log(1.001), 0.0, 1.0, 0.0003, 0.0004)[1] == 0.0
    assert loss_and_slope(math.log(0.999), 0.0, -1.0, 0.0003, 0.0004)[1] == 0.0

    turns = [torch.tensor([-1.0, -2.0], requires_grad=True), torch.tensor([-3.0], requires_grad=True)]
    current = torch.cat(turns).mean()
    old = current.detach() - 0.0002
    clip_low, clip_high = 0.0003, 0.0004
    direct = clipped_loss(current - old, 1.0, clip_low, clip_high)
    expected = torch.autograd.grad(direct, turns)
    _, slope, _ = loss_and_slope(current.item(), old.item(), 1.0, clip_low, clip_high)
    for turn, gradient in zip(turns, expected, strict=True):
        (turn.sum() * (slope / 3)).backward()
        torch.testing.assert_close(turn.grad, gradient)
    print("GSPO smoke passed: group normalization, both clipping directions, multi-turn gradient.")


def check_appworld(output, appworld_python, data, timeout):
    output.mkdir(parents=True, exist_ok=False)
    root = prepare_root(output, data, 0)
    with Worker(appworld_python, root, output, 0, timeout) as worker:
        task = worker.request("tasks", split="train")[0]
        states = []
        for trial in (1, 2):
            info = worker.request("start", task_id=task, experiment=f"smoke/episode-{trial}", seed=42)
            assert info["instruction"] and "supervisor" in info["apps"]
            names = worker.request("call", tool="list_apis", arguments={"app": "supervisor"})
            assert "supervisor__show_profile" in names["apis"]
            spec = worker.request("call", tool="describe_api", arguments={"name": "supervisor__show_profile"})
            assert spec["name"] == "supervisor__show_profile"
            profile = worker.request("call", tool="supervisor__show_profile", arguments={})
            assert isinstance(profile, dict) and "error" not in profile
            invalid = worker.request("call", tool="supervisor__show_profile", arguments={"track": False})
            assert "error" in invalid
            score = worker.request("score")
            assert isinstance(score["success"], bool) and score["tests"] > 0
            states.append((profile, score))
            worker.request("close")
        assert states[0] == states[1]
    print(f"AppWorld smoke passed: {task}, API discovery, real read, reset and official evaluator.")


def check_lwm():
    from .lwm_env import AppWorldLWM, SimulatorError, parse_observation

    name = "simple_note__show_note"
    context = {"instruction": "Read the note.", "apps": {"simple_note": "Notes"}}
    snapshot = {
        "context": context,
        "initial_state": {"simple_note": {"notes": [{"note_id": 7, "title": "Grounded"}]}},
        "tools": {
            name: {
                "name": name,
                "parameters": {
                    "properties": {"note_id": {"type": "integer"}},
                    "required": ["note_id"],
                },
            }
        },
        "response_schemas": {},
    }
    requests = []

    def mock_endpoint(request, timeout):
        assert request.full_url == "http://127.0.0.1:8000/v1/chat/completions"
        messages = json.loads(request.data)["messages"]
        assert "Grounded" in messages[0]["content"]
        assert "note_id" in messages[-1]["content"]
        requests.append(messages)
        simulated = {"note_id": 7, "title": "Grounded"}
        return io.StringIO(
            json.dumps(
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": (
                                    "<predicted_observation>" + json.dumps(simulated) + "</predicted_observation>"
                                )
                            },
                        }
                    ]
                }
            )
        )

    class Policy:
        def __init__(self):
            self.schedule = iter(
                [
                    {"tool": "list_apis", "arguments": {"app": "simple_note"}},
                    {"tool": name, "arguments": {"note_id": 7}},
                    {"tool": name, "arguments": {"note_id": 7}},
                    {"tool": "finish", "arguments": {}},
                ]
            )
            self.prompts = []

        def prompt(self, messages):
            self.prompts.append(messages[-1]["content"])
            return [1]

        def any_active(self, active):
            return active

        def sample(self, prompt):
            return Turn(prompt, [2]), json.dumps(next(self.schedule)), True

    simulator = AppWorldLWM(
        {"train-id": snapshot},
        42,
        "http://127.0.0.1:8000/v1",
        "mock-model",
        "{tool_definitions}{demonstrations}",
        5,
        100,
    )
    args = SimpleNamespace(max_turns=8, max_new_tokens=16, max_context=100, observation_chars=4000)
    with patch("realenv_rl.lwm_env.urlopen", mock_endpoint):
        for trial in (1, 2):
            policy = Policy()
            episode = collect(simulator, policy, "train-id", f"smoke-{trial}", 42, args, score=False, record=True)
            assert episode.end == "finish" and episode.score == {} and len(episode.trace) == 3
            assert name in policy.prompts[1]
            assert "Grounded" in policy.prompts[2]
        assert [len(messages) for messages in requests] == [2, 4, 2, 4]
        assert "**Environment Observation:**" in requests[1][2]["content"]
    try:
        parse_observation("<predicted_observation>NaN</predicted_observation>")
    except SimulatorError:
        pass
    else:
        raise AssertionError("Malformed LWM observations must be rejected")
    print("LWM smoke passed: grounded prompt, local discovery, multi-turn observations and reset.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--appworld-python", type=Path, default=APPWORLD_PYTHON)
    parser.add_argument("--appworld-data", type=Path, default=APPWORLD_DATA)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--objective", action="store_true")
    parser.add_argument("--lwm", action="store_true")
    args = parser.parse_args()
    if not (args.output or args.objective or args.lwm):
        parser.error("Pass --output for real AppWorld, --objective for GSPO, or --lwm for simulator wiring")
    assert parse_action('think</think>\n{"tool":"finish","arguments":{}}') == {
        "tool": "finish",
        "arguments": {},
    }
    if args.objective:
        check_objective()
    if args.lwm:
        check_lwm()
    if args.output:
        check_appworld(
            args.output.resolve(), args.appworld_python.absolute(), args.appworld_data.resolve(), args.timeout
        )


if __name__ == "__main__":
    main()
