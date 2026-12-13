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

"""Evaluate frozen AgentWorld on teacher-forced AppWorld API responses."""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from .lwm_env import DEFAULT_MODEL, DEFAULT_PROMPT, AppWorldLWM, ObservationError, SimulatorError

LOGIN = "simple_note__login"
PASSWORDS = "supervisor__show_account_passwords"


def canonical(value):
    # Preserve JSON scalar types and array order except where the API is unordered.
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def compare(tool, expected, predicted):
    if tool == LOGIN and isinstance(expected, dict) and "access_token" in expected:
        # One-step evaluation checks the returned handle's presence and type only.
        # The next action always receives the real prefix, including its real handle.
        if not isinstance(predicted, dict) or not isinstance(predicted.get("access_token"), str):
            return False
        if not predicted["access_token"].strip():
            return False
        predicted = {**predicted, "access_token": expected["access_token"]}
    if tool == PASSWORDS and isinstance(expected, list) and isinstance(predicted, list):
        return Counter(map(canonical, expected)) == Counter(map(canonical, predicted))
    return canonical(expected) == canonical(predicted)


def counts(rows):
    return {
        "correct": sum(row["correct"] for row in rows),
        "total": len(rows),
        "accuracy": sum(row["correct"] for row in rows) / len(rows) if rows else None,
    }


def summarize(rows, planned):
    per_api = defaultdict(list)
    per_source = defaultdict(list)
    for row in rows:
        per_api[row["tool"]].append(row)
        per_source[row["source"]].append(row)
    return {
        "planned": planned,
        "complete": len(rows) == planned,
        **counts(rows),
        "invalid_outputs": sum(row["status"] == "invalid_output" for row in rows),
        "per_api": {key: counts(group) for key, group in sorted(per_api.items())},
        "per_source": {key: counts(group) for key, group in sorted(per_source.items())},
    }


def evaluate(sim, episodes):
    for episode in episodes:
        sim.start(episode["task"], None, sim.seed)
        for turn, call in enumerate(episode["calls"], start=1):
            tool, expected = call["tool"], call["response"]
            current = sim.action_message(tool, call["arguments"])
            row = {
                "task": episode["task"],
                "source": episode["source"],
                "turn": turn,
                "tool": tool,
                "expected": expected,
            }
            try:
                prediction = sim.predict(current)
            except ObservationError as exc:
                row.update(status="invalid_output", correct=False, error=str(exc))
            else:
                correct = compare(tool, expected, prediction)
                row.update(status="match" if correct else "mismatch", correct=correct, predicted=prediction)
            # Append ground truth even after a wrong or malformed prediction.
            sim.record(current, expected)
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New result directory")
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, type=Path)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--max-tokens", type=int, default=8192)
    args = parser.parse_args()
    raw = args.data.read_bytes()
    data = json.loads(raw)
    if data["version"] != 1 or not data["episodes"]:
        parser.error("Expected version 1 one-step pilot data")
    template = args.prompt.read_text()
    tasks = {
        key: {
            "context": {},
            "initial_state": state,
            "tools": data["tools"],
            "response_schemas": data["response_schemas"],
        }
        for key, state in data["tasks"].items()
    }
    sim = AppWorldLWM(
        tasks, 0, args.url, args.model, template, args.timeout, args.max_tokens, os.environ.get("LWM_API_KEY", "EMPTY")
    )
    args.output.mkdir(parents=True, exist_ok=False)
    config = {
        "model": args.model,
        "url": args.url,
        "temperature": 0,
        "max_tokens": args.max_tokens,
        "data_sha256": hashlib.sha256(raw).hexdigest(),
        "prompt_sha256": hashlib.sha256(template.encode()).hexdigest(),
        "protocol": "real history, single-step prediction",
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    planned = sum(len(ep["calls"]) for ep in data["episodes"])
    rows = []
    try:
        with (args.output / "predictions.jsonl").open("x", buffering=1) as stream:
            for row in evaluate(sim, data["episodes"]):
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"{len(rows)}/{planned} {row['task']} {row['tool']} {row['status']}", flush=True)
    except SimulatorError as exc:
        raise SystemExit(f"Stopped after {len(rows)}/{planned} predictions: {exc}") from exc
    finally:
        summary = summarize(rows, planned)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
