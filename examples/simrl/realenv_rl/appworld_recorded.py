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

"""Reuse trusted, local AppWorld verifier traces when building a pilot."""

import hashlib
import json
import sqlite3
from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime
from functools import partial

from .appworld_state import TABLES, capture_transitions
from .prepare_one_step import initial_db


def _fingerprint(logs):
    text = "\n".join(f"{app}\t{line}" for app in sorted(logs) for line in logs[app])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def verify_archive(data, path):
    raw = path.read_bytes()
    traces = defaultdict(list)
    for line in raw.splitlines():
        row = json.loads(line)
        traces[row["task_id"]].append(row)
    valid = {}
    for task, rows in traces.items():
        directory = data / "tasks" / task / "dbs"
        if not directory.is_dir() or rows[-1]["app"] != "supervisor" or rows[-1]["api"] != "complete_task":
            continue
        logs = {
            file.stem: [line for line in file.read_text().splitlines() if line.strip()]
            for file in directory.glob("*.jsonl")
        }

        current = _fingerprint(logs)
        for step, row in enumerate(rows, 1):
            if row["step"] != step or row["error"] is not None or row["state_hash_before"] != current:
                break
            for entry in row["delta_sql"]:
                app, statement = entry.split("\t", 1)
                logs.setdefault(app, []).append(statement)
            current = _fingerprint(logs)
            if row["state_hash_after"] != current:
                break
        else:
            valid[task] = rows
    return valid, hashlib.sha256(raw).hexdigest()


def capture_recorded(data, task_id, rows, max_state_chars):
    task = data / "tasks" / task_id
    spec = json.loads((task / "specs.json").read_text())
    apps = set(TABLES) & {path.stem for path in (task / "dbs").glob("*.jsonl")}
    docs = {}
    for app in sorted(apps):
        path = data / "api_docs" / "function_calling" / f"{app}.json"
        docs.update({item["function"]["name"]: item["function"] for item in json.loads(path.read_text())})
    with ExitStack() as stack:
        connections = {}

        def connection_for(app):
            if app not in apps:
                return None
            if app not in connections:
                connection = stack.enter_context(initial_db(data, task_id, app))
                connection.set_authorizer(
                    lambda op, *_: sqlite3.SQLITE_DENY
                    if op in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH)
                    else sqlite3.SQLITE_OK
                )
                connections[app] = connection
            return connections[app]

        def mutate(delta_sql, /, *args, **kwargs):
            for entry in delta_sql:
                app, change = entry.split("\t", 1)
                connection = connection_for(app)
                if connection is not None:
                    sql, parameters, many = json.loads(change)
                    execute = connection.executemany if many else connection.execute
                    execute(sql, parameters)

        def run(capture):
            for row in rows:
                capture(partial(mutate, row["delta_sql"]), row["app"], row["api"], **row["arguments"])

        return capture_transitions(
            task_id,
            datetime.fromisoformat(spec["datetime"]).isoformat(),
            docs,
            spec["supervisor"],
            connection_for,
            run,
            max_state_chars,
        )
