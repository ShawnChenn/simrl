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

"""Build the frozen Simple Note single-step pilot from real AppWorld data."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path

from .capture_lwm import response_schemas
from .paths import APPWORLD_DIR

TASKS = ("cf6abd2_1", "cf6abd2_2", "cf6abd2_3")
TEACHERS = ("claude-opus-5-5_train_remaining", "deepseek-v4-pro_train_remaining")
APPS = ("supervisor", "simple_note")


@contextmanager
def initial_db(data, task, app, *, base_db=None):
    if base_db is None:
        base_db = data / "base_dbs" / f"{app}.db"
    source = base_db.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(":memory:")) as db:
        with closing(sqlite3.connect(source, uri=True)) as base:
            base.backup(db)
        # Apply only AppWorld's task-initial changelog to this private copy.
        for line in (data / "tasks" / task / "dbs" / f"{app}.jsonl").read_text().splitlines():
            sql, parameters, many = json.loads(line)
            (db.executemany if many else db.execute)(sql, parameters)
        db.row_factory = sqlite3.Row
        yield db


def snapshot(data, task):
    spec = json.loads((data / "tasks" / task / "specs.json").read_text())
    email = spec["supervisor"]["email"]
    with initial_db(data, task, "supervisor") as db:
        profile = db.execute(
            "SELECT first_name,last_name,email,phone_number,birthday,sex FROM supervisors WHERE email=?", (email,)
        ).fetchone()
        passwords = db.execute("SELECT account_name,password FROM account_passwords ORDER BY id").fetchall()
        active = dict(db.execute("SELECT instruction,status,answer FROM tasks").fetchone())
        active["answer"] = json.loads(active["answer"])
    with initial_db(data, task, "simple_note") as db:
        user = db.execute("SELECT id FROM users WHERE email=?", (email,)).fetchone()
        notes = [
            dict(row)
            for row in db.execute(
                "SELECT id AS note_id,title,content,tags,created_at,updated_at,pinned FROM notes "
                "WHERE user_id=? ORDER BY id",
                (user["id"],),
            )
        ]
    for note in notes:
        note["tags"] = json.loads(note["tags"])
        for field in ("created_at", "updated_at"):
            note[field] = datetime.fromisoformat(note[field]).isoformat()
        if note["pinned"] is not None:
            note["pinned"] = bool(note["pinned"])
    return {
        "task_time": spec["datetime"],
        "supervisor": {
            "show_profile": dict(profile),
            "show_account_passwords": [dict(p) for p in passwords],
            "show_active_task": active,
        },
        "simple_note": {"login_username": email, "notes": notes},
    }


def build(e4):
    data = e4 / "root/data"
    train = set((data / "datasets/train.txt").read_text().splitlines())
    if set(TASKS) - train:
        raise ValueError("Pilot tasks must belong to AppWorld train")
    tools = {}
    for app in APPS:
        docs = json.loads((data / "api_docs/function_calling" / f"{app}.json").read_text())
        tools.update({item["function"]["name"]: item["function"] for item in docs})
    tasks = {task: snapshot(data, task) for task in TASKS}
    gold = {}
    with (e4 / "results/gold_transitions_sample.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["task_id"] not in tasks:
                continue
            calls = gold.setdefault(row["task_id"], [])
            if row["step"] != len(calls) + 1 or row["error"] is not None:
                raise ValueError("Gold trajectory has a gap or a requester exception")
            calls.append(
                {"tool": row["app"] + "__" + row["api"], "arguments": row["arguments"], "response": row["response"]}
            )
    if not gold:
        raise ValueError("No matching gold trajectories")
    episodes = [{"task": task, "source": "gold", "calls": calls} for task, calls in gold.items()]
    for task in tasks:
        digest = hashlib.sha256()
        for path in sorted((data / "tasks" / task / "dbs").glob("*.jsonl")):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        for source in TEACHERS:
            report = json.loads((e4 / "seeds" / source / task / "episode.json").read_text())
            if report["task_id"] != task or report["initial_state"]["task_dbs_sha256"] != digest.hexdigest():
                raise ValueError(f"{source}/{task}: initial state mismatch")
            calls = []
            for turn in report["turns"]:
                for call in turn["calls"]:
                    if call["harness_error"] or set(call["output"]) != {"response"}:
                        raise ValueError(f"{source}/{task}: invalid MCP observation")
                    calls.append(
                        {"tool": call["tool"], "arguments": call["arguments"], "response": call["output"]["response"]}
                    )
            if not calls or len(calls) != report["num_tool_calls"]:
                raise ValueError(f"{source}/{task}: incomplete recording")
            episodes.append({"task": task, "source": source, "calls": calls})
    for episode in episodes:
        for call in episode["calls"]:
            if call["tool"] not in tools or not isinstance(call["response"], dict | list):
                raise ValueError(f"Unsupported recorded call: {call['tool']}")
    return {
        "version": 1,
        "tasks": tasks,
        "tools": tools,
        "response_schemas": response_schemas(data),
        "episodes": episodes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--e4",
        type=Path,
        default=APPWORLD_DIR,
        help="Directory containing the recorded E4 pilot data, results and seeds",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = build(args.e4)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(data, stream, ensure_ascii=False)
    print(
        f"{len(data['tasks'])} tasks, {len(data['episodes'])} trajectories, "
        f"{sum(len(ep['calls']) for ep in data['episodes'])} API calls -> {args.output}"
    )


if __name__ == "__main__":
    main()
