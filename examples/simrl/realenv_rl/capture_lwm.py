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

"""Capture initial state for the AppWorld Simple Note pilot from the train split."""

import argparse
import json
import math
from pathlib import Path

from .paths import APPWORLD_DATA, APPWORLD_PYTHON
from .rollout import Worker, prepare_root

META_APPS = {"supervisor", "api_docs", "admin"}


def select_tasks(data, train_ids, selection, limit):
    def supported(task_id):
        source = data / "tasks" / task_id / "ground_truth" / "required_apps.json"
        return set(json.loads(source.read_text())) - META_APPS == {"simple_note"}

    if selection:
        if len(selection) != len(set(selection)) or set(selection) - set(train_ids):
            raise ValueError("Task IDs must be unique and in the official train split")
        if any(not supported(task_id) for task_id in selection):
            raise ValueError("This capture preset supports Simple Note only")
        return selection
    return [task_id for task_id in train_ids if supported(task_id)][:limit]


def response_schemas(data):
    schemas = {}
    for app in ("supervisor", "simple_note"):
        docs = json.loads((data / "api_docs" / "standard" / f"{app}.json").read_text())
        for api, doc in docs.items():
            if doc.get("response_schemas"):
                schemas[f"{app}__{api}"] = doc["response_schemas"]
    return schemas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the snapshot and worker log")
    parser.add_argument("--appworld-python", type=Path, default=APPWORLD_PYTHON)
    parser.add_argument("--appworld-data", type=Path, default=APPWORLD_DATA)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--max-notes", type=int, default=80)
    parser.add_argument("--max-state-chars", type=int, default=100_000)
    args = parser.parse_args()
    if min(args.limit, args.max_notes, args.max_state_chars, args.timeout) <= 0 or not math.isfinite(args.timeout):
        parser.error("Limits and timeout must be positive and finite")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    data = args.appworld_data.resolve()
    root = prepare_root(args.output, data, 0)
    schemas = response_schemas(data)
    payload = {"version": 1, "seed": args.seed, "tasks": {}}
    with Worker(args.appworld_python.absolute(), root, args.output, 0, args.timeout) as worker:
        train_ids = worker.request("tasks", split="train")
        selected = select_tasks(data, train_ids, args.task_id, args.limit)
        if not selected:
            raise ValueError("No Simple Note training tasks found")
        for index, task_id in enumerate(selected):
            snapshot = worker.request(
                "capture_simple_note",
                task_id=task_id,
                experiment=f"capture/task-{index}",
                seed=args.seed,
                max_notes=args.max_notes,
            )
            if len(json.dumps(snapshot["initial_state"], ensure_ascii=False)) > args.max_state_chars:
                raise ValueError(f"{task_id}: initial state exceeds --max-state-chars")
            snapshot["response_schemas"] = {name: value for name, value in schemas.items() if name in snapshot["tools"]}
            payload["tasks"][task_id] = snapshot
            print(f"Captured {task_id}", flush=True)
    path = args.output / "snapshots.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False)
        stream.write("\n")
    print(path)


if __name__ == "__main__":
    main()
