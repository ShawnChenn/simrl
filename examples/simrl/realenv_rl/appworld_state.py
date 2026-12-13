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

"""Projected AppWorld database state and exact row-patch semantics."""

import json
import re
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from functools import partial

from .appworld_response import call_category, response_context
from .nondet_screen import has_unknowable_uuid


@dataclass(frozen=True)
class Table:
    keys: str
    fields: str
    where: str = "user_id = :actor"
    join: str = ""


OWNED_OR_PARTICIPATING = "sender_id = :actor OR receiver_id = :actor"
TABLES = {
    "file_system": {
        "directories": Table("tilde_path", ""),
        "files": Table("tilde_path", "content"),
    },
    "phone": {
        "alarms": Table("id", "time label enabled snooze_minutes vibration repeat_days"),
        "contacts": Table(
            "id", "first_name last_name email phone_number birthday home_address work_address relationships"
        ),
        "user_text_messages": Table(
            "id",
            "sender_id receiver_id message",
            "t.user_id = :actor",
            "JOIN global_text_messages g ON t.global_text_message_id = g.id",
        ),
        "user_voice_messages": Table(
            "id",
            "sender_id receiver_id message",
            "t.user_id = :actor",
            "JOIN global_voice_messages g ON t.global_voice_message_id = g.id",
        ),
    },
    "simple_note": {
        "notes": Table("id", "title content tags pinned"),
    },
    "spotify": {
        "music_players": Table("user_id", "queue_song_ids is_playing is_looping cursor_position played_seconds volume"),
        "playlists": Table("id", "title is_public"),
        "playlist_songs": Table(
            "playlist_id song_id",
            "",
            "playlist_id IN (SELECT id FROM playlists WHERE user_id = :actor)",
        ),
        "playlist_likes": Table("playlist_id", ""),
        "playlist_reviews": Table("id", "playlist_id rating title text"),
        "song_likes": Table("song_id", ""),
        "song_reviews": Table("id", "song_id rating title text"),
        "album_likes": Table("album_id", ""),
        "album_reviews": Table("id", "album_id rating title text"),
        "user_library_albums": Table("album_id", ""),
        "user_library_songs": Table("song_id", ""),
        "user_downloaded_songs": Table("song_id", ""),
        "user_artist_followings": Table("artist_id", ""),
    },
    "supervisor": {
        "tasks": Table("id", "status answer", "supervisor_id = :actor"),
    },
    "venmo": {
        "users": Table("id", "venmo_balance", "id = :actor"),
        "friendships": Table("friend_id", ""),
        "transactions": Table(
            "id", "sender_id receiver_id amount description private like_count", OWNED_OR_PARTICIPATING
        ),
        "payment_requests": Table(
            "id",
            "sender_id receiver_id amount description private approved_at denied_at",
            OWNED_OR_PARTICIPATING,
        ),
        "transaction_comments": Table("id", "transaction_id comment like_count"),
        "transaction_comment_likes": Table("transaction_comment_id", ""),
        "transaction_likes": Table("transaction_id", ""),
        "notifications": Table("id", "type title message read"),
    },
}
JSON_FIELDS = {"answer", "tags", "repeat_days", "relationships", "queue_song_ids"}
BOOL_FIELDS = {"pinned", "enabled", "vibration", "is_playing", "is_looping", "is_public", "private", "read"}
CONTROL_ARGS = {"client", "raise_on_failure", "show", "track"}
EXCLUDED_APIS = {
    "login",
    "logout",
    "signup",
    "verify_account",
    "send_verification_code",
    "send_password_reset_code",
    "reset_password",
    "change_password",
}


def canonical(value):
    """Sort object keys and preserve JSON list order and scalar types."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fields(app):
    return {name: table.fields.split() for name, table in TABLES[app].items()}


def snapshot(connection, app, actor):
    """Read the same actor-scoped projection on both sides of a real API call."""
    state = {}
    for name, table in TABLES[app].items():
        keys, columns = table.keys.split(), table.fields.split()
        select = ", ".join([*(f"t.{column}" for column in keys), *columns])
        query = f"SELECT {select} FROM {name} t {table.join} WHERE {table.where}"
        rows = {}
        for result in connection.execute(query, {"actor": actor}):
            key = "/".join(str(value) for value in result[: len(keys)])
            if key in rows:
                raise ValueError(f"Duplicate projected row key in {app}.{name}: {key}")
            row = {}
            for column, value in zip(columns, result[len(keys) :], strict=True):
                if value is not None:
                    if column in JSON_FIELDS:
                        value = json.loads(value)
                    elif column in BOOL_FIELDS:
                        value = bool(value)
                row[column] = value
            rows[key] = row
        state[name] = rows
    return state


def next_ids(connection, app):
    counters = dict(connection.execute("SELECT name, seq FROM sqlite_sequence"))
    return {name: counters.get(name, 0) + 1 for name, table in TABLES[app].items() if table.keys == "id"}


def row_patch(before, after):
    changes = {}
    for table, current in before.items():
        next_rows = after[table]
        changed = {
            key: next_rows.get(key)
            for key in current.keys() | next_rows.keys()
            if key not in current or key not in next_rows or canonical(current[key]) != canonical(next_rows[key])
        }
        if changed:
            changes[table] = changed
    return changes


def apply_patch(before, changes, schema):
    """Apply data-only replacements to the gold input state."""
    if not isinstance(changes, dict) or changes.keys() - before.keys():
        raise ValueError("changes must be an object keyed by projected table name")
    result = {table: rows.copy() for table, rows in before.items()}
    for table, updates in changes.items():
        if not isinstance(updates, dict):
            raise ValueError(f"{table}: expected an object keyed by row ID")
        for key, row in updates.items():
            if row is None:
                if key not in result[table]:
                    raise ValueError(f"{table}: deletion key does not exist")
                del result[table][key]
            else:
                if not isinstance(row, dict) or row.keys() != set(schema[table]):
                    raise ValueError(f"{table}: expected a full projected row")
                result[table][key] = row
    return result


def actor_id(connection, app, supervisor):
    table = "supervisors" if app == "supervisor" else "users"
    identity = "phone_number" if app == "phone" else "email"
    record = connection.execute(
        f"SELECT id FROM {table} WHERE {identity} = ?",
        (supervisor[identity],),
    ).fetchone()
    return record[0] if record else None


def scope_keys(connection, app, actor):
    """Row keys currently visible in the actor-scoped projection of every table."""
    keys = {}
    for name, table in TABLES[app].items():
        names = table.keys.split()
        select = ", ".join(f"t.{name_}" for name_ in names)
        rows = connection.execute(
            f"SELECT {select} FROM {name} t {table.join} WHERE {table.where}",
            {"actor": actor},
        )
        keys[name] = {"/".join(str(value) for value in row) for row in rows}
    return keys


def _columns(connection, name):
    return {row[1]: row for row in connection.execute(f"PRAGMA table_info({name})")}


def _default(declared):
    declared = (declared or "").upper()
    if "INT" in declared or "BOOL" in declared:
        return 0
    if "FLOAT" in declared or "REAL" in declared or "DOUBLE" in declared:
        return 0.0
    if "JSON" in declared:
        return "[]"
    return ""


def mirror_state(connection, app, actor, state, home_directory=None):
    """Write the simulated projected state into the app database so scoring sees it.

    The projection covers a subset of each table's columns; rows are matched on their
    projected key, only projected columns are updated, and rows that fell out of the
    projection are deleted. Columns the projection does not carry (ownership, counters)
    are taken from an existing row of the same table when one exists and otherwise from
    a type-appropriate default, so an insert does not violate a NOT NULL constraint.
    ``record_hash`` is cleared so the evaluator treats every touched row as changed.

    Return the names of the mirrored tables. Database errors propagate to the caller.
    """
    existing = scope_keys(connection, app, actor)
    touched = []
    for name, table in TABLES[app].items():
        keys = table.keys.split()
        columns = table.fields.split()
        live = _columns(connection, name)
        missing = [column for column in columns if column not in live]
        if missing:
            raise ValueError(f"{app}.{name}: projection references unknown columns {missing}")
        actor_columns = [
            column
            for column in live
            if re.search(
                rf"\b{re.escape(column)}\s*=\s*:actor",
                table.where,
            )
        ]
        template = connection.execute(f"SELECT * FROM {name} LIMIT 1").fetchone()
        template = dict(zip([column[1] for column in live.values()], template, strict=False)) if template else {}
        for key, row in state[name].items():
            parts = key.split("/") if len(keys) > 1 else [key]
            if len(parts) != len(keys):
                raise ValueError(f"{app}.{name}: row key {key!r} does not match {keys}")
            values = {}
            for column in columns:
                value = row[column]
                if value is not None and column in JSON_FIELDS and not isinstance(value, str):
                    value = canonical(value)
                elif value is not None and column in BOOL_FIELDS:
                    value = int(bool(value))
                values[column] = value
            predicate = " AND ".join(f"{column} = :k{i}" for i, column in enumerate(keys))
            params = {f"k{i}": part for i, part in enumerate(parts)}
            if key in existing[name]:
                assignments = [f"{column} = :v_{column}" for column in columns]
                assignments.append("record_hash = NULL")
                params.update({f"v_{column}": value for column, value in values.items()})
                connection.execute(
                    f"UPDATE {name} AS t SET {', '.join(assignments)} WHERE ({table.where}) AND {predicate}",
                    {**params, "actor": actor},
                )
            else:
                insert = dict(zip(keys, parts, strict=True))
                insert.update(values)
                for column, info in live.items():
                    if not info[3] or info[5] or column in insert or info[4] is not None:
                        continue
                    if column in actor_columns:
                        insert[column] = actor
                    elif column == "path" and "tilde_path" in insert and home_directory:
                        insert[column] = home_directory + insert["tilde_path"].removeprefix("~/")
                    elif column in template and template[column] is not None:
                        insert[column] = template[column]
                    else:
                        insert[column] = _default(info[2])
                insert["record_hash"] = None
                names = ", ".join(insert)
                holds = ", ".join(f":v_{column}" for column in insert)
                params.update({f"v_{column}": value for column, value in insert.items()})
                connection.execute(f"INSERT INTO {name} ({names}) VALUES ({holds})", params)
        for key in existing[name] - state[name].keys():
            parts = key.split("/") if len(keys) > 1 else [key]
            predicate = " AND ".join(f"{column} = :k{i}" for i, column in enumerate(keys))
            params = {f"k{i}": part for i, part in enumerate(parts)}
            connection.execute(
                f"DELETE FROM {name} AS t WHERE ({table.where}) AND {predicate}",
                {**params, "actor": actor},
            )
        touched.append(name)
    return touched


def action_context(connection, app, actor, arguments):
    """Supply reference rows selected from the current arguments before execution."""
    context = {}
    identity_args = {
        "phone": {"phone_number": "phone_number"},
        "venmo": {"receiver_email": "email", "user_email": "email"},
    }
    for argument, column in identity_args.get(app, {}).items():
        if isinstance(arguments.get(argument), str):
            ids = connection.execute(f"SELECT id FROM users WHERE {column} = ? ORDER BY id", (arguments[argument],))
            context[f"{argument}_user_ids"] = [row[0] for row in ids]
    if app == "file_system":
        record = connection.execute("SELECT first_name FROM users WHERE id = ?", (actor,)).fetchone()
        if record:
            context["home_directory_path"] = f"/home/{record[0].lower()}/"
    if app == "spotify":
        for name, table in {
            "song_id": "songs",
            "album_id": "albums",
            "artist_id": "artists",
            "playlist_id": "playlists",
        }.items():
            if type(arguments.get(name)) is int:
                record = connection.execute(f"SELECT id FROM {table} WHERE id = ?", (arguments[name],)).fetchone()
                context[f"{name}_exists"] = record is not None
        if type(arguments.get("playlist_id")) is int:
            rows = connection.execute(
                "SELECT song_id FROM playlist_songs WHERE playlist_id = ? ORDER BY id", (arguments["playlist_id"],)
            )
            context["playlist_song_ids"] = [row[0] for row in rows]
        if type(arguments.get("album_id")) is int:
            rows = connection.execute("SELECT id FROM songs WHERE album_id = ? ORDER BY id", (arguments["album_id"],))
            context["album_song_ids"] = [row[0] for row in rows]
    return context


def capture_transitions(
    task_id,
    task_time,
    docs,
    supervisor,
    connection_for,
    run,
    max_state_chars,
    *,
    response_methods=None,
    response_status=None,
):
    rows, excluded, actors = [], Counter(), {}
    step = 0

    def capture(request, /, _app_name, _api_name, *args, **kwargs):
        nonlocal step
        step += 1
        app, api = _app_name, _api_name
        name = f"{app}__{api}"
        connection = connection_for(app) if app in TABLES else None
        if (
            connection is None
            or name not in docs
            or api in EXCLUDED_APIS
            or (app == "supervisor" and api != "complete_task")
        ):
            excluded["outside_scope"] += 1
            return request(app, api, *args, **kwargs)
        if app not in actors:
            actors[app] = actor_id(connection, app, supervisor)
        actor = actors[app]
        if actor is None:
            excluded["actor_not_found"] += 1
            return request(app, api, *args, **kwargs)
        arguments = {
            key: "<session-token>" if key == "access_token" else value
            for key, value in kwargs.items()
            if key not in CONTROL_ARGS
        }
        action = {"name": name, "arguments": arguments}
        before = snapshot(connection, app, actor)
        context = action_context(connection, app, actor, arguments)
        if len(canonical(before)) + len(canonical(context)) > max_state_chars:
            excluded["state_over_budget"] += 1
            return request(app, api, *args, **kwargs)
        counters = next_ids(connection, app)
        if response_methods is not None:
            extra, skip_response = response_context(connection, actor, action, before, context)
        response = request(app, api, *args, **kwargs)
        after = snapshot(connection, app, actor)
        if has_unknowable_uuid({"state_before": before, "state_after": after, "action": action}):
            excluded["unknowable_uuid"] += 1
            return response
        row = {
            "step": step,
            "app": app,
            "actor_id": actor,
            "action": action,
            "next_ids": counters,
            "state_before": before,
            "gold_changes": row_patch(before, after),
            "action_context": context,
        }
        if response_methods is not None:
            method = response_methods[name]
            status = response_status()
            if skip_response is None and status is None:
                skip_response = "missing_http_status"
            if skip_response is None and not isinstance(response, dict | list):
                skip_response = "unsupported_response_type"
            if skip_response is None and has_unknowable_uuid(
                {
                    "state_before": [before, context, extra],
                    "state_after": response,
                    "action": action,
                }
            ):
                skip_response = "unknowable_response_uuid"
            row.update(
                response_context=extra,
                response_skip_reason=skip_response,
                native_status=status,
                call_type=call_category(method, status),
            )
            if skip_response is None:
                row["gold_response"] = deepcopy(response)
        rows.append(row)
        return response

    run(capture)
    return {
        "task_id": task_id,
        "task_time": task_time,
        "total_calls": step,
        "excluded": dict(excluded),
        "rows": rows,
        "tools": {row["action"]["name"]: docs[row["action"]["name"]] for row in rows},
    }


def capture_task(appworld, task_id, seed, experiment, max_state_chars, with_responses=False):
    """Follow the official solution and capture logical state at each API boundary."""
    with appworld(
        task_id=task_id, experiment_name=experiment, random_seed=seed, ground_truth_mode="full", raise_on_failure=False
    ) as world:
        docs = {item["function"]["name"]: item["function"] for item in world.task.api_docs.function_calling()}
        last_status = None
        methods = None
        if with_responses:
            methods = {
                f"{app}__{api}": definition["method"]
                for app, api_docs in world.task.api_docs.items()
                for api, definition in api_docs.items()
            }

        def connection_for(app):
            if app in world.models:
                return world.models[app].SQLModel.db.connection
            return None

        def run(capture):
            request = world.requester.request
            if with_responses:
                original_http = world.requester._request

                def track_http(*args, **kwargs):
                    nonlocal last_status
                    result = original_http(*args, **kwargs)
                    last_status = result.status_code
                    return result

                def request_with_status(*args, **kwargs):
                    nonlocal last_status
                    last_status = None
                    return request(*args, **kwargs)

                world.requester._request = track_http
                world.requester.request = partial(capture, request_with_status)
            else:
                world.requester.request = partial(capture, request)
            try:
                world.task.ground_truth.compiled_solution_module().solution(world.apis, world.requester)
            finally:
                world.requester.request = request
                if with_responses:
                    world.requester._request = original_http
            world.save_state()
            if not world.evaluate().success:
                raise ValueError(f"AppWorld reference solution failed its evaluator for {task_id}")

        return capture_transitions(
            task_id,
            world.task.datetime.isoformat(),
            docs,
            world.task.supervisor,
            connection_for,
            run,
            max_state_chars,
            response_methods=methods,
            response_status=lambda: last_status,
        )
