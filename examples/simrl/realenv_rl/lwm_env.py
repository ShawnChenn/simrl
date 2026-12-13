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

"""AppWorld simulator driven by a frozen Qwen-AgentWorld service."""

import hashlib
import json
import os
import random
from http.client import HTTPException, IncompleteRead
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .appworld_tools import local_observation
from .paths import ROOT
from .rollout import collect, json_text

DEFAULT_PROMPT = ROOT / "prompts/mcp/system_prompt.txt"
DEFAULT_MODEL = "Qwen/Qwen-AgentWorld-35B-A3B"
OPEN = "<predicted_observation>"
CLOSE = "</predicted_observation>"


class SimulatorError(RuntimeError):
    pass


class TransientSimulatorError(SimulatorError):
    """The simulator service may be able to serve the same request again."""


class ObservationError(SimulatorError):
    """The model answered but did not produce a usable observation."""


def http_error_detail(error, api_key):
    try:
        with error:
            detail = error.read(4096).decode("utf-8", errors="replace")
    except (OSError, HTTPException, AttributeError):
        return ""

    try:
        payload = json.loads(detail)
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        detail = payload.get("error", payload)
        if isinstance(detail, dict):
            detail = detail.get("message") or detail.get("detail")
    if not isinstance(detail, str):
        return ""
    if api_key and api_key != "EMPTY":
        detail = detail.replace(api_key, "[redacted]")
    line = " ".join(detail.split())
    line = "".join(char for char in line if char.isprintable())
    return line if len(line) <= 900 else line[:900] + "…"


def complete_chat(url, model, messages, timeout, max_tokens, api_key, **generation):
    request = Request(
        url,
        json.dumps(
            {
                "model": model,
                "messages": messages,
                "temperature": 0,
                "max_tokens": max_tokens,
                **generation,
            }
        ).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    try:
        with urlopen(request, timeout=timeout) as reply:
            choice = json.load(reply)["choices"][0]
        if not isinstance(choice["message"], dict):
            raise ValueError("Expected a chat completion message")
        return choice
    except HTTPError as exc:
        detail = http_error_detail(exc, api_key)
        suffix = f" ({detail})" if detail else ""
        error = TransientSimulatorError if exc.code in {429, 502, 503, 504} else SimulatorError
        raise error(f"LWM returned HTTP {exc.code}{suffix}") from exc
    except (OSError, HTTPException) as exc:
        cause = exc.reason if isinstance(exc, URLError) else exc
        transient = isinstance(cause, TimeoutError | ConnectionError | IncompleteRead)
        error = TransientSimulatorError if transient else SimulatorError
        raise error(f"LWM request failed: {cause} ({type(cause).__name__}, socket timeout {timeout:g}s)") from exc
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise SimulatorError(f"LWM request failed: {exc}") from exc


def load_snapshots(path):
    raw = path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict) or value.get("version") != 1 or type(value.get("seed")) is not int:
        raise ValueError("Expected a version 1 LWM snapshot file with an integer seed")
    tasks = value.get("tasks")
    if not isinstance(tasks, dict) or not tasks:
        raise ValueError("Snapshot file contains no tasks")
    for task_id, task in tasks.items():
        if not isinstance(task, dict) or any(
            not isinstance(task.get(key), dict) for key in ("context", "tools", "initial_state", "response_schemas")
        ):
            raise ValueError(f"{task_id}: incomplete LWM snapshot")
        if not task["tools"] or not task["initial_state"] or not task["context"].get("instruction"):
            raise ValueError(f"{task_id}: empty tools, initial state, or instruction")
    return value, hashlib.sha256(raw).hexdigest()


def _invalid_constant(value):
    raise ValueError(f"Non-JSON value {value}")


def parse_observation(text):
    if not isinstance(text, str):
        raise ObservationError("LWM returned no observation text")
    if text.lstrip().startswith("<think>"):
        text = text.partition("</think>")[2]
    if text.count(OPEN) != 1 or text.count(CLOSE) != 1:
        raise ObservationError("Expected one tagged LWM observation")
    payload, separator, suffix = text.split(OPEN, 1)[1].partition(CLOSE)
    if not separator or suffix.strip():
        raise ObservationError("Malformed LWM observation boundary")
    try:
        result = json.loads(payload, parse_constant=_invalid_constant)
    except ValueError as exc:
        raise ObservationError("LWM observation is not valid JSON") from exc
    if not isinstance(result, dict | list):
        raise ObservationError("Expected an AppWorld response object or list")
    return result


class AppWorldLWM:
    """Per-worker simulator with a fresh action history at every reset."""

    def __init__(self, tasks, seed, url, model, prompt, timeout, max_tokens, api_key="EMPTY"):
        self.tasks, self.seed = tasks, seed
        self.url = url.rstrip("/") + "/chat/completions"
        self.model, self.timeout, self.max_tokens, self.api_key = model, timeout, max_tokens, api_key
        self.template = prompt.replace(
            "{tool_definitions}",
            "The current AppWorld tool schema accompanies each action.",
        ).replace("{demonstrations}", "")
        self.task = None
        self.history = []

    def start(self, task_id, experiment, seed):
        if seed != self.seed:
            raise ValueError("Rollout seed must match the captured AppWorld snapshot seed")
        self.task = self.tasks[task_id]
        self.history = []
        self.system = (
            f"{self.template}\n\n"
            "AppWorld initial state at turn zero:\n"
            f"{json_text(self.task['initial_state'])}\n\n"
            "Use the captured records, IDs and task clock and apply the effects of prior "
            "successful calls. Keep authentication tokens stable within the session. "
            "Create new records only when a valid action creates them. If required initial "
            "state is absent, return an AppWorld-style error object with a message field. "
            "Return the raw AppWorld JSON response (object or array) inside "
            f"{OPEN}{CLOSE}. Return an empty object only if the API returns one. "
            "Give only the API response, with no MCP envelope or text after the closing tag."
        )
        return self.task["context"]

    def call(self, tool, arguments):
        if self.task is None:
            raise RuntimeError("No simulated AppWorld episode is active")
        local = local_observation(self.task["tools"], tool, arguments)
        if local is not None:
            return local
        current = self.action_message(tool, arguments)
        observation = self.predict(current)
        self.record(current, observation)
        return observation

    def action_message(self, tool, arguments):
        action = {"name": tool, "arguments": arguments}
        schema = self.task["tools"][tool]
        response = self.task["response_schemas"].get(tool)
        prompt = (
            f"### Turn {len(self.history) // 2 + 1}\n"
            f"**Action:**\n\x60\x60\x60json\n{json_text(action)}\n\x60\x60\x60\n\n"
            f"API schema: {json_text(schema)}"
        )
        if response is not None:
            prompt += f"\nResponse schema: {json_text(response)}"
        return {"role": "user", "content": prompt}

    def predict(self, current):
        choice = complete_chat(
            self.url,
            self.model,
            [{"role": "system", "content": self.system}, *self.history, current],
            self.timeout,
            self.max_tokens,
            self.api_key,
        )
        if choice.get("finish_reason") == "length":
            raise ObservationError("LWM exhausted its token budget")
        if "content" not in choice["message"]:
            raise SimulatorError("LWM request failed: missing message content")
        return parse_observation(choice["message"]["content"])

    def record(self, current, observation):
        self.history.extend(
            [
                current,
                {"role": "assistant", "content": "**Environment Observation:**\n" + json_text(observation)},
            ]
        )

    def close(self):
        self.task = None
        self.history = []

    def request(self, method, **kwargs):
        methods = {"start": self.start, "call": self.call, "close": self.close}
        return methods[method](**kwargs)


def run_lwm(args, runtime, policy_type):
    """Use the trainer's policy and rollout loop without assigning a reward."""
    import torch

    snapshots, fingerprint = load_snapshots(args.lwm_snapshots)
    if args.seed != snapshots["seed"]:
        raise ValueError("--seed must match the snapshot file's seed")
    tasks = list(snapshots["tasks"])[: args.task_limit]
    template = args.lwm_prompt.read_text()
    simulator = AppWorldLWM(
        snapshots["tasks"],
        snapshots["seed"],
        args.lwm_url,
        args.lwm_model,
        template,
        args.lwm_timeout,
        args.lwm_max_tokens,
        os.environ.get("LWM_API_KEY", "EMPTY"),
    )
    if runtime.rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "config.json").write_text(
            json.dumps(
                {
                    **vars(args),
                    "world_size": runtime.size,
                    "task_ids": tasks,
                    "snapshots_sha256": fingerprint,
                    "policy_updates": 0,
                    "prompt_sha256": hashlib.sha256(template.encode()).hexdigest(),
                },
                default=str,
                indent=2,
            )
            + "\n"
        )
    runtime.barrier()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed + runtime.rank)
    policy = policy_type(args, runtime, training=False)
    local_size = args.group_size // runtime.size
    with (args.output / f"trajectories-rank-{runtime.rank}.jsonl").open("x", buffering=1) as traces:
        for step in range(1, args.steps + 1):
            task = rng.choice(tasks)
            local_stats = []
            for index in range(local_size):
                sample = runtime.rank * local_size + index
                episode = collect(
                    simulator,
                    policy,
                    task,
                    f"step-{step}-sample-{sample}",
                    args.seed,
                    args,
                    score=False,
                    record=True,
                )
                stats = {**episode.stats(), "actions": len(episode.trace)}
                traces.write(
                    json.dumps(
                        {
                            **stats,
                            "task": task,
                            "step": step,
                            "sample": sample,
                            "seed": args.seed,
                            "trace": episode.trace,
                        }
                    )
                    + "\n"
                )
                local_stats.append(stats)
            gathered = runtime.gather(local_stats)
            if runtime.rank == 0:
                row = {
                    "step": step,
                    "task": task,
                    "updates": 0,
                    "episodes": [entry for rank in gathered for entry in rank],
                }
                with (args.output / "metrics.jsonl").open("a") as metrics:
                    metrics.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)
