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

"""Persist a simulated transition in the worker's episode-local AppWorld database."""

from fastapi import HTTPException
from sqlalchemy.exc import DataError, IntegrityError
from sqlmodel import Session

from .appworld_state import TABLES, canonical, snapshot


def _key_values(table, key):
    columns = table.keys.split()
    if columns == ["tilde_path"]:
        if not key.startswith(("~/", "/")):
            raise ValueError("expected a projected file path")
        return {"tilde_path": key}
    parts = key.split("/")
    if len(parts) != len(columns) or any(
        not p.isascii() or not p.isdigit() or len(p) > 19 or not 0 < int(p) < 2**63 or str(int(p)) != p for p in parts
    ):
        raise ValueError("expected positive integer row keys")
    return dict(zip(columns, map(int, parts), strict=True))


def _write(session, model, record, values):
    # Use AppWorld's typed columns, defaults and record hash. A single Session covers
    # the entire predicted transition, including both sides of joined message rows.
    if record is None:
        record = model()
    data = {**record.model_dump(), **values}
    validated = model.validator()(**data)
    for field in values:
        setattr(record, field, getattr(validated, field))
    record._validate_dependents_exist(session)
    record.set_record_hash()
    session.add(record)
    session.flush()
    return record


def _replace(session, models, app, actor, name, key, row, touched):
    table = TABLES[app][name]
    keys = _key_values(table, key)
    predicate = " AND ".join(f"t.{column} = :{column}" for column in keys)
    # Resolve the physical id inside the same ownership scope as the LWM projection.
    # A key such as song_id or tilde_path can occur under many users.
    record_id = (
        session.connection()
        .exec_driver_sql(
            f"SELECT t.id FROM {name} t {table.join} WHERE ({table.where}) AND {predicate}",
            {"actor": actor, **keys},
        )
        .scalar_one_or_none()
    )
    model = models[name]
    record = session.get(model, record_id) if record_id is not None else None
    if app == "supervisor" and (record is None or row is None):
        raise ValueError("the active task must remain in the episode")
    touched.add(model)
    if row is None:
        if record is None:
            raise ValueError("missing projected row")
        session.delete(record)
        session.flush()
        return

    values = {**keys, **row}
    if table.join:
        backing_name = name.replace("user_", "global_", 1)
        foreign_key = backing_name.removesuffix("s") + "_id"
        backing_model = models[backing_name]
        backing = session.get(backing_model, getattr(record, foreign_key)) if record is not None else None
        if actor not in (row["sender_id"], row["receiver_id"]):
            raise ValueError("message does not involve this actor")
        backing = _write(session, backing_model, backing, row)
        touched.add(backing_model)
        values = {**keys, foreign_key: backing.id, "user_id": actor}
    elif table.where == "user_id = :actor":
        values["user_id"] = actor
    if app == "supervisor":
        values["answer"] = canonical(row["answer"])
    if record is None and "tilde_path" in keys:
        home = session.get(models["users"], actor).home_directory_path
        values["path"] = home + key[2:] if key.startswith("~/") else key
    _write(session, model, record, values)


def persist_transition(world, app, actor, changes, expected):
    """Commit exactly the changed projected rows or reject the entire LWM turn."""
    app_models = world.models[app]
    db = app_models.SQLModel.db
    models = {m.table_name: m for m in app_models.values() if m.is_table_model()}
    journal_size = len(db.tracker.changes)
    touched = set()
    try:
        with Session(db.engine) as session, session.begin():
            # Resolve dependent deletions while their owner still exists. A playlist
            # membership, for example, is visible only through its owner's playlist.
            for name in reversed(TABLES[app]):
                for key, row in changes.get(name, {}).items():
                    if row is None:
                        _replace(session, models, app, actor, name, key, row, touched)
            for name in TABLES[app]:
                for key, row in changes.get(name, {}).items():
                    if row is not None:
                        _replace(session, models, app, actor, name, key, row, touched)
            connection = session.connection().connection.driver_connection
            if canonical(snapshot(connection, app, actor)) != canonical(expected):
                raise ValueError("stored rows differ from the predicted projection")
    except Exception as exc:
        # AppWorld journals SQL when it executes, including statements later rolled back.
        # The evaluator reloads that journal when reading the saved terminal state.
        del db.tracker.changes[journal_size:]
        if isinstance(exc, DataError | IntegrityError | HTTPException | OverflowError):
            raise ValueError("invalid relational state in simulator output") from exc
        raise
    for model in touched:
        model.increment_model_hash()
