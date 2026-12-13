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

"""Roll out a 9B policy against an AppWorld environment backend."""

import json
import os
import queue
import subprocess
import threading
from dataclasses import dataclass, field

from .paths import APPWORLD_DIR, ROOT

SYSTEM = """Solve the task inside AppWorld with the provided apps. Each reply after any reasoning
must contain a single JSON object with exactly "tool" and "arguments".
Use {"tool":"list_apis","arguments":{"app":"APP"}} to discover API names and
{"tool":"describe_api","arguments":{"name":"APP__API"}} for parameter schemas.
Call a real API as {"tool":"APP__API","arguments":{...}}. Tool results follow as observations.
Use the supervisor APIs to learn about the active user.
After completing the requested work, submit the result with supervisor__complete_task.
If the user asked for an answer, pass the concise answer you found. For example, if the
requested count is 10, call {"tool":"supervisor__complete_task","arguments":{"answer":10}}.
If the user requested only an action, call {"tool":"supervisor__complete_task","arguments":{}}.
Wait for the supervisor to confirm completion. Then call {"tool":"finish","arguments":{}}
on the next turn. Calling finish only ends the episode."""


class WorkerError(RuntimeError):
    """An environment RPC failed before returning its result."""


class Worker:
    def __init__(self, python, root, directory, rank, timeout):
        self.timeout = timeout
        self.log = directory / f"appworld-rank-{rank}.log"
        env = os.environ.copy()
        # The child may use a distinct Python environment. Do not inherit trainer module paths.
        env["PYTHONPATH"] = os.pathsep.join((str(ROOT), str(APPWORLD_DIR)))
        env["APPWORLD_ROOT"] = str(root)
        env["APPWORLD_CACHE"] = str(root / "cache")
        env["PYTHONUNBUFFERED"] = "1"
        with self.log.open("ab") as log:
            self.process = subprocess.Popen(
                [str(python), "-B", "-m", "realenv_rl.aw_worker"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                text=True,
                encoding="utf-8",
                env=env,
            )
        self.responses = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            for line in self.process.stdout:
                self.responses.put(line)
        finally:
            self.responses.put(None)

    def request(self, method, **kwargs):
        try:
            self.process.stdin.write(json.dumps({"method": method, "kwargs": kwargs}) + "\n")
            self.process.stdin.flush()
            line = self.responses.get(timeout=self.timeout)
        except (OSError, queue.Empty) as exc:
            raise WorkerError(f"AppWorld {method} failed or timed out: see {self.log}") from exc
        if line is None:
            raise WorkerError(f"AppWorld exited during {method}: see {self.log}")
        response = json.loads(line)
        if "error" in response:
            raise WorkerError(f"AppWorld {method}: {response['error']}; see {self.log}")
        return response["result"]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.reader.join(timeout=2)
        self.process.stdout.close()


def prepare_root(output, data, rank):
    data = data.resolve(strict=True)
    if not (data / "datasets/train.txt").is_file():
        raise ValueError(f"AppWorld data missing under {data}")
    root = output / "appworld" / f"rank-{rank}"
    root.mkdir(parents=True, exist_ok=True)
    link = root / "data"
    if not link.is_symlink():
        link.symlink_to(data, target_is_directory=True)
    if link.resolve() != data:
        raise ValueError(f"Existing AppWorld data link points to another dataset: {link}")
    return root


def json_text(value):
    # Do not allow environment text to introduce chat-template special tokens.
    return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")


def parse_action(text):
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    text = text.strip()
    if text.startswith("\x60\x60\x60") and text.endswith("\x60\x60\x60"):
        _, _, text = text[3:-3].partition("\n")
    value = json.loads(text, parse_constant=_invalid_constant)
    if not isinstance(value, dict) or value.keys() != {"tool", "arguments"}:
        raise ValueError("Expected an object containing tool and arguments")
    if not isinstance(value["tool"], str) or not isinstance(value["arguments"], dict):
        raise ValueError("Expected a tool name and an arguments object")
    if value["tool"] == "finish" and value["arguments"]:
        raise ValueError("finish takes no arguments")
    return value


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON constant {value}")


@dataclass
class Turn:
    prompt: list[int]
    tokens: list[int]


@dataclass
class Episode:
    turns: list[Turn] = field(default_factory=list)
    score: dict = field(default_factory=dict)
    end: str = "turn_limit"
    trace: list[dict] = field(default_factory=list)

    def reward(self, shaping):
        return float(self.score["success"]) + shaping * self.score["goal_fraction"]

    def stats(self):
        return {
            **self.score,
            "turns": len(self.turns),
            "tokens": sum(len(turn.tokens) for turn in self.turns),
            "end": self.end,
        }


def collect(worker, policy, task, experiment, seed, args, *, score=True, record=False):
    context = worker.request("start", task_id=task, experiment=experiment, seed=seed)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": json_text(context)},
    ]
    episode = Episode()
    active = True
    try:
        for _ in range(args.max_turns):
            prompt = policy.prompt(messages) if active else None
            if active and len(prompt) + args.max_new_tokens > args.max_context:
                episode.end = "context_limit"
                active, prompt = False, None
            # All FSDP ranks must take part in the same generate calls.
            if not policy.any_active(active):
                break
            turn, text, stopped = policy.sample(prompt)
            if not active:
                continue
            episode.turns.append(turn)
            if not stopped:
                episode.end = "generation_limit"
                active = False
                continue
            action_text = text.rsplit("</think>", 1)[-1].strip()
            try:
                action = parse_action(text)
            except ValueError:
                observation = {"error": "Return one JSON object with tool and arguments."}
            else:
                if action["tool"] == "finish":
                    episode.end = "finish"
                    active = False
                    continue
                observation = worker.request("call", **action)
                if record:
                    episode.trace.append({"action": action, "observation": observation})
            encoded = json_text(observation)
            if len(encoded) > args.observation_chars:
                encoded = json_text({"truncated_observation": encoded[: args.observation_chars]})
            messages += [
                {"role": "assistant", "content": action_text.replace("<", "\\u003c")},
                {"role": "user", "content": "AppWorld observation:\n" + encoded},
            ]
        if score:
            episode.score = worker.request("score")
    except Exception as exc:
        exc.add_note(f"AppWorld task {task}, episode {experiment}")
        raise
    else:
        worker.request("close")
    return episode
