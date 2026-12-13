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

"""Score AgentWorld on native AppWorld train/dev state transitions and API responses."""

import argparse
import fcntl
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from functools import cache, partial
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from tqdm import tqdm

from . import appworld_file_prompt_v5, appworld_prompt_v5
from .appworld_prompt import (
    ADDRESSED_STATE_GUIDANCE,
    ADDRESSED_WRITE_TABLES,
    APP_RULES,
    CONTRACT_GUIDANCE,
    CONTRACT_RESPONSE_GUIDANCE,
    EMPTY_PATCH_GUIDANCE,
    GUIDANCE,
    MESSAGE_GUIDANCE,
    contract_context,
    external_like_id,
    funding_card_id,
    initial_states,
    prompt_context,
    tool_contracts,
)
from .appworld_recorded import capture_recorded, verify_archive
from .appworld_state import TABLES, apply_patch, canonical, fields
from .lwm_env import DEFAULT_MODEL, SimulatorError, complete_chat
from .paths import APPWORLD_DATA, APPWORLD_PYTHON, DATA_DIR
from .rollout import Worker, prepare_root

DEFAULT_TASKS = DATA_DIR
DEFAULT_DATA = APPWORLD_DATA
SPLITS = {"train": "train.parquet", "dev": "test.parquet"}
VERSION = 1
ARCHIVE_PATH_PROMPT = "appworld-contract-v5-archive-path"
V5_CONTRACT_PROMPTS = ("appworld-contract-v5", ARCHIVE_PATH_PROMPT)
CONTRACT_PROMPTS = ("appworld-contract", *V5_CONTRACT_PROMPTS)
ARCHIVE_RESPONSE_GUIDANCE = (
    "\nOn successful compression return the normalized absolute archive path in response.compressed_file_path. "
    "When current_lookups.file_paths.compressed_file_path.absolute_path is supplied, copy it verbatim. "
    "Use the projected file key in changes.files."
)

SYSTEM = """You are Qwen-AgentWorld simulating a real AppWorld API call.
Given the current projected database state, actor ID, frozen task clock, action context,
and tool call, predict the projected database state immediately after executing that call.
The schema lists each tracked table, row key columns, and all projected row fields.
Row keys are strings. For composite keys, join the values with / in the specified order.
An argument of <session-token> is an authenticated session for the current account.
Use next_row_ids for inserts into tables keyed by the database's integer id.
Report all net changes within the supplied projection, including changes to related
rows in these tables. An unchanged table can be omitted. Omit changes outside the projection.
Return a single JSON object shaped as {"changes": {"table": {"row-key": {"field": "value"}}}}.
Each changed or inserted row value is the complete projected row, with exactly its
listed fields. A deleted row value is null. Use {"changes": {}} for no change.
Do not return the API response or SQL."""

JOINT_SYSTEM = (
    SYSTEM.replace(
        'Return a single JSON object shaped as {"changes": {"table": {"row-key": {"field": "value"}}}}.',
        'Return one JSON object with "response" and "changes". The response is the JSON value '
        "returned to the caller by AppWorld, including an API error body when applicable. The changes field is shaped "
        'as {"table": {"row-key": {"field": "value"}}}.',
    )
    .replace(
        'Use {"changes": {}} for no change.',
        "Use an empty changes object for no change and still include response.",
    )
    .replace(
        "Do not return the API response or SQL.",
        "Use response_context for pre-action lookup facts when supplied. Omit SQL and HTTP wrappers.",
    )
)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_text(canonical(data) + "\n", encoding="utf-8")
        staged.replace(path)


def save_config(path, config):
    if path.exists():
        if load_json(path) != config:
            raise ValueError(f"Settings differ from {path}. Choose a new output directory.")
    else:
        save_json(path, config)


def cohorts(data, parquet_dir):
    official = {split: (data / "datasets" / f"{split}.txt").read_text().split() for split in SPLITS}
    selected = official
    if parquet_dir is not None:
        try:
            from pyarrow.parquet import read_table
        except ImportError as exc:
            raise RuntimeError("Use the verl Python with pyarrow, or pass --official-splits") from exc

        selected = {}
        for split, filename in SPLITS.items():
            values = read_table(parquet_dir / filename, columns=["extra_info"])["extra_info"].to_pylist()
            if any(value["split"] != split for value in values):
                raise ValueError(f"{filename}: expected official {split} tasks")
            selected[split] = [value["task_id"] for value in values]
    for split, ids in selected.items():
        if not ids or len(ids) != len(set(ids)) or set(ids) - set(official[split]):
            raise ValueError(f"Expected unique, nonempty AppWorld {split} tasks from the official split")
    if set(selected["train"]) & set(selected["dev"]):
        raise ValueError("Train and dev must be disjoint")
    return selected


def stage_native_data(data, scratch):
    """Keep SQLite's repeatedly opened base databases on worker-local storage."""
    staged = scratch / "data"
    staged.mkdir()
    for path in data.resolve().iterdir():
        target = staged / path.name
        if path.name == "base_dbs":
            copytree(path, target)
        else:
            target.symlink_to(path, target_is_directory=path.is_dir())
    return staged


def build(args):
    source = None if args.official_splits else args.task_parquet_dir.resolve()
    tasks = cohorts(args.appworld_data, source)
    cohort_sizes = {split: len(ids) for split, ids in tasks.items()}
    archive, trace_sha = None, None
    if args.recorded_gold:
        if args.with_responses:
            raise ValueError("--with-responses requires native replay to capture the API outcome")
        archive, trace_sha = verify_archive(args.appworld_data, args.recorded_gold)
        tasks = {split: [task for task in ids if task in archive] for split, ids in tasks.items()}
        if any(not ids for ids in tasks.values()):
            raise ValueError("The saved trace needs verified tasks from both selected cohorts")
    available = {split: len(ids) for split, ids in tasks.items()}
    tasks = {split: ids[: args.limit_per_split] for split, ids in tasks.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    config = {
        "version": VERSION,
        "source": str(source) if source else "official train/dev task lists",
        "appworld_data": str(args.appworld_data.resolve()),
        "tasks": tasks,
        "seed": args.seed if archive is None else None,
        "max_state_chars": args.max_state_chars,
        "cohort_sizes": cohort_sizes,
        "available_tasks": available,
        "recorded_gold_sha256": trace_sha,
    }
    if args.with_responses:
        config["with_responses"] = True
    save_config(args.output / "manifest.json", config)
    for split in tasks:
        (args.output / split).mkdir(exist_ok=True)

    pending = [
        (split, task)
        for split, ids in tasks.items()
        for task in ids
        if not (args.output / split / f"{task}.json").exists()
    ]

    def store(split, task, episode):
        save_json(args.output / split / f"{task}.json", episode)
        print(f"{split} {task}: {len(episode['rows'])}/{episode['total_calls']} eligible", flush=True)

    if archive is not None:
        for split, task in pending:
            store(split, task, capture_recorded(args.appworld_data, task, archive[task], args.max_state_chars))
    elif pending:
        with TemporaryDirectory(prefix="appworld-state-") as scratch:
            scratch = Path(scratch)
            root = prepare_root(scratch, stage_native_data(args.appworld_data, scratch), "state-eval")
            with Worker(args.appworld_python.absolute(), root, args.output, "state-eval", args.timeout) as worker:
                for split, task in pending:
                    episode = worker.request(
                        "capture_state_transitions",
                        task_id=task,
                        seed=args.seed,
                        experiment=f"state-eval/{task}",
                        max_state_chars=args.max_state_chars,
                        with_responses=args.with_responses,
                    )
                    store(split, task, episode)
    _, coverage = dataset_index(args.output, config, None)
    save_json(args.output / "coverage.json", coverage)
    print(json.dumps(coverage, indent=2))


def dataset_index(path, config, limit):
    digest = hashlib.sha256(canonical(config).encode())
    coverage = {}
    for split in SPLITS:
        totals, exclusions = Counter(), Counter()
        for task_id in config["tasks"][split]:
            raw = (path / split / f"{task_id}.json").read_bytes()
            digest.update(hashlib.sha256(raw).digest())
            episode = json.loads(raw)
            counted_calls = len(episode["rows"]) + sum(episode["excluded"].values())
            if episode["task_id"] != task_id or counted_calls != episode["total_calls"]:
                raise ValueError(f"Malformed AppWorld episode for {split}/{task_id}")
            if episode["rows"] and (limit is None or totals["eligible"] < limit):
                totals["planned_tasks"] += 1
            if config.get("with_responses"):
                selected = episode["rows"] if limit is None else episode["rows"][: max(0, limit - totals["eligible"])]
                totals["response_planned"] += sum(row["response_skip_reason"] is None for row in selected)
            totals.update(
                tasks=1,
                tasks_with_cases=bool(episode["rows"]),
                native_calls=episode["total_calls"],
                eligible=len(episode["rows"]),
                state_changing=sum(bool(row["gold_changes"]) for row in episode["rows"]),
            )
            exclusions.update(episode["excluded"])
        coverage[split] = {
            "cohort_tasks": config.get("cohort_sizes", {}).get(split, totals["tasks"]),
            "available_tasks": config.get("available_tasks", {}).get(split, totals["tasks"]),
            **totals,
            "planned": min(totals["eligible"], limit) if limit else totals["eligible"],
            "excluded": dict(exclusions),
        }
    return digest.hexdigest(), coverage


def episodes(path, config, limit):
    for split in SPLITS:
        remaining = limit
        for task_id in config["tasks"][split]:
            episode = load_json(path / split / f"{task_id}.json")
            rows = episode["rows"][:remaining]
            if rows:
                yield split, episode, rows
            if remaining is not None:
                remaining -= len(rows)
                if not remaining:
                    break


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON object keys")
    return result


def invalid_constant(value):
    raise ValueError(f"Non-JSON number: {value}")


def parse_output(text, *, paired=False):
    if not isinstance(text, str):
        raise ValueError("No assistant message content")
    if text.lstrip().startswith("<think>"):
        text = text.partition("</think>")[2]
    decoder = json.JSONDecoder(object_pairs_hook=unique_fields, parse_constant=invalid_constant)
    matches, position = [], 0
    expected = {"changes", "response"} if paired else {"changes"}
    while (start := text.find("{", position)) >= 0:
        try:
            value, position = decoder.raw_decode(text, start)
        except ValueError:
            position = start + 1
            continue
        if value.keys() and value.keys() <= expected:
            matches.append(value)
    if len(matches) != 1:
        raise ValueError(
            "Expected one JSON object with a response or changes field"
            if paired
            else "Expected one JSON object with a changes field"
        )
    return matches[0]


def parse_changes(text):
    return parse_output(text)["changes"]


def make_messages(
    episode,
    row,
    initial_state=None,
    *,
    paired=False,
    contract=None,
    task_start_visibility=None,
    task_start_card=None,
    contract_variant="appworld-contract",
):
    app = row["app"]
    payload = {
        "app": app,
        "task_time": episode["task_time"],
        "actor_id": row["actor_id"],
        "schema": {
            name: {"key": table.keys.split(), "fields": table.fields.split()} for name, table in TABLES[app].items()
        },
        "next_row_ids": row["next_ids"],
        "state_before": row["state_before"],
        "action": row["action"],
        "action_context": row["action_context"],
        "tool": episode["tools"][row["action"]["name"]] if contract is None else contract,
    }
    system = JOINT_SYSTEM if paired else SYSTEM
    if (paired or contract is not None) and row.get("response_context"):
        payload["response_context"] = row["response_context"]
    if contract is not None:
        system += CONTRACT_GUIDANCE
        if paired:
            system += CONTRACT_RESPONSE_GUIDANCE
            if "message_templates" in contract:
                system += MESSAGE_GUIDANCE
        payload.update(contract_context(row, initial_state))
        writes = contract.get("projected_writes")
        api = row["action"]["name"]
        if api == "venmo__approve_payment_request":
            clock = datetime.fromisoformat(episode["task_time"])
            payload["task_time_sqlite"] = clock.strftime("%Y-%m-%d %H:%M:%S.%f")
        reference = {
            "spotify__like_song": "song_id_exists",
            "phone__send_text_message": "phone_number_user_ids",
        }.get(api)
        has_reference = reference is None or reference in row["action_context"]
        if api == "file_system__move_file":
            paths = payload["current_lookups"].get("file_paths", {})
            has_reference = (
                bool(row["action_context"].get("home_directory_path"))
                and {"source_file_path", "destination_file_path"} <= paths.keys()
            )
        if api in ADDRESSED_WRITE_TABLES and writes is not None and has_reference:
            system += ADDRESSED_STATE_GUIDANCE
            # The lookups supply all addressed current rows, including read-only
            # prerequisites such as the payment request on a reminder.
            del payload["state_before"], payload["state_summary"]
            payload["environment"] = {"summary": payload["environment"]["summary"]}
            payload["schema"] = {name: payload["schema"][name] for name in writes}
            allocates = contract.get("new_id_table")
            payload["next_row_ids"] = {name: value for name, value in row["next_ids"].items() if name == allocates}
            target = external_like_id(row)
            if target is not None and task_start_visibility is not None:
                payload["initial_state"]["external_transaction"] = {
                    "transaction_id": target,
                    "visibility_at_task_start": task_start_visibility,
                }
            if task_start_card is not None and funding_card_id(row["action"]) == task_start_card["payment_card_id"]:
                payload["initial_state"]["funding_card"] = task_start_card
        if writes == []:
            system += EMPTY_PATCH_GUIDANCE
            payload["next_row_ids"] = {}
        # Keep the current lookups and call together at the end of the user message.
        tail = ("current_lookups", "action")
        if api == "file_system__move_file" and writes is not None and has_reference:
            tail = ("action", "current_lookups")
        for key in ("tool", "action_context", "response_context", *tail):
            if key in payload:
                payload[key] = payload.pop(key)
        if contract_variant in V5_CONTRACT_PROMPTS:
            if app == "file_system":
                appworld_file_prompt_v5.refine_file_prompt(payload)
            else:
                appworld_prompt_v5.refine_account_prompt(payload)
        if paired and contract_variant == ARCHIVE_PATH_PROMPT and api == "file_system__compress_directory":
            system += ARCHIVE_RESPONSE_GUIDANCE
        content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    else:
        if initial_state is not None:
            system += "\n" + GUIDANCE
            payload.update(prompt_context(row, initial_state))
        content = canonical(payload)
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def case_id(split, episode, row):
    return f"{split}/{episode['task_id']}/{row['step']}"


@cache
def output_schema(app, paired):
    """Constrain the patch shape using only the public projection schema."""
    tables = {}
    for table, columns in (fields(app) if app is not None else {}).items():
        record = {
            "type": "object",
            "properties": {column: {} for column in columns},
            "required": columns,
            "additionalProperties": False,
        }
        tables[table] = {
            "type": "object",
            "additionalProperties": {"anyOf": [record, {"type": "null"}]},
        }
    properties = {"changes": {"type": "object", "properties": tables, "additionalProperties": False}}
    if paired:
        properties["response"] = {
            "anyOf": [
                {"type": "object", "additionalProperties": True},
                {"type": "array", "items": {}},
                {"type": "null"},
            ],
        }
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def response_format(app, paired):
    return {
        "type": "json_schema",
        "json_schema": {"name": "appworld_turn", "schema": output_schema(app, paired)},
    }


def generation_options(args):
    options = {}
    thinking_budget = getattr(args, "thinking_budget", None)
    if thinking_budget is not None:
        options["thinking_token_budget"] = thinking_budget
    if getattr(args, "no_thinking", False):
        options["chat_template_kwargs"] = {"enable_thinking": False}
    presence_penalty = getattr(args, "presence_penalty", None)
    if presence_penalty is not None:
        options["presence_penalty"] = presence_penalty
    return options


def predict(
    row,
    *,
    split,
    episode,
    args,
    task_initial_states=None,
    contracts=None,
    external_transactions=None,
    funding_cards=None,
):
    initial_state = None
    if task_initial_states is not None:
        initial_state = task_initial_states[row["app"], row["actor_id"]]
    identifier = case_id(split, episode, row)
    api = row["action"]["name"]
    joint = getattr(args, "target", "state") == "both"
    score_response = joint and row["response_skip_reason"] is None
    constrained = getattr(args, "constrained_json", False)
    paired = joint and (contracts is not None or constrained or score_response)
    contract = None if contracts is None else contracts[api]
    visibility = None if not external_transactions else external_transactions.get(external_like_id(row))
    card = (funding_cards or {}).get(row["actor_id"], {}).get(funding_card_id(row["action"]))
    options = generation_options(args)
    if constrained:
        options["response_format"] = response_format(row["app"], paired)
    try:
        choice = complete_chat(
            args.url.rstrip("/") + "/chat/completions",
            args.model,
            make_messages(
                episode,
                row,
                initial_state,
                paired=paired,
                contract=contract,
                task_start_visibility=visibility,
                task_start_card=card,
                contract_variant=getattr(args, "prompt", "appworld-contract"),
            ),
            args.timeout,
            args.max_tokens,
            os.environ.get("LWM_API_KEY", "EMPTY"),
            **options,
        )
    except SimulatorError as exc:
        raise SimulatorError(f"{identifier} ({api}) failed with {exc}") from exc
    record = {
        "case_id": identifier,
        "split": split,
        "task_id": episode["task_id"],
        "step": row["step"],
        "app": row["app"],
        "api": api,
        "state_changed": bool(row["gold_changes"]),
        "gold_changes": row["gold_changes"],
        "raw_message": choice["message"],
        "finish_reason": choice.get("finish_reason"),
    }
    if joint:
        record.update(
            call_type=row["call_type"],
            native_status=row["native_status"],
            response_skip_reason=row["response_skip_reason"],
            response_correct=False if score_response else None,
        )
    if score_response:
        record["gold_response"] = row["gold_response"]
    schema = fields(row["app"])
    gold = apply_patch(row["state_before"], row["gold_changes"], schema)
    try:
        if record["finish_reason"] == "length":
            raise ValueError("Completion exceeded max_tokens")
        payload = parse_output(choice["message"].get("content"), paired=paired)
        if paired and "response" in payload:
            record["predicted_response"] = payload["response"]
            if score_response:
                record["response_correct"] = canonical(payload["response"]) == canonical(row["gold_response"])
        changes = payload.get("changes")
        predicted = apply_patch(row["state_before"], changes, schema)
        correct = canonical(predicted) == canonical(gold)
    except ValueError as exc:
        return {**record, "status": "invalid_output", "correct": False, "error": str(exc)}
    return {**record, "status": "match" if correct else "mismatch", "correct": correct, "predicted_changes": changes}


def metrics(rows):
    n, correct = len(rows), sum(row["correct"] for row in rows)
    return {
        "total": n,
        "correct": correct,
        "exact_match": correct / n if n else None,
        "invalid_outputs": sum(row["status"] == "invalid_output" for row in rows),
        "no_change_baseline": sum(not row["state_changed"] for row in rows) / n if n else None,
    }


def paired_metrics(rows):
    paired = [row for row in rows if row["response_correct"] is not None]
    total = len(paired)

    def score(correct):
        return {"correct": correct, "total": total, "exact_match": correct / total if total else None}

    return {
        "response": score(sum(row["response_correct"] for row in paired)),
        "paired_state": score(sum(row["correct"] for row in paired)),
        "joint": score(sum(row["response_correct"] and row["correct"] for row in paired)),
        "response_excluded": dict(
            Counter(row["response_skip_reason"] for row in rows if row["response_skip_reason"] is not None)
        ),
    }


def summary(predictions, coverage, *, joint=False):
    report = {}
    for split in SPLITS:
        rows = [row for row in predictions if row["split"] == split]
        by_app, by_task = defaultdict(list), defaultdict(list)
        for row in rows:
            by_app[row["app"]].append(row)
            by_task[row["task_id"]].append(row)
        report[split] = {
            "coverage": coverage[split],
            "complete": len(rows) == coverage[split]["planned"],
            **metrics(rows),
            "state_changing": metrics([row for row in rows if row["state_changed"]]),
            "application_state_changing": metrics(
                [row for row in rows if row["state_changed"] and row["app"] != "supervisor"]
            ),
            "unchanged": metrics([row for row in rows if not row["state_changed"]]),
            "per_app": {app: metrics(group) for app, group in sorted(by_app.items())},
            "task_macro_exact_match": (
                sum(metrics(group)["exact_match"] for group in by_task.values()) / len(by_task) if by_task else None
            ),
        }
        if joint:
            report[split]["response_and_state"] = paired_metrics(rows)
            report[split]["response_and_state"]["by_call_type"] = {
                kind: paired_metrics([row for row in rows if row["call_type"] == kind])
                for kind in ("read_success", "write_success", "api_failure")
            }
    return report


def infer(args):
    if args.data.suffix == ".bundle" and args.data.is_file():
        from appworld.common.constants import PASSWORD, SALT
        from appworld.common.crypto import unpack_bundle

        with TemporaryDirectory(prefix="appworld-fidelity-") as scratch:
            unpack_bundle(str(args.data), scratch, PASSWORD, SALT)
            return infer_dataset(args, Path(scratch) / "gold")
    return infer_dataset(args, args.data)


def infer_dataset(args, dataset):
    manifest = load_json(dataset / "manifest.json")
    if manifest["version"] != VERSION:
        raise ValueError("Unsupported state evaluation data version")
    joint = args.target == "both"
    include_messages = getattr(args, "response_messages", False)
    uses_contract = args.prompt in CONTRACT_PROMPTS
    if include_messages and (not joint or not uses_contract):
        raise ValueError("--response-messages requires --target both and an AppWorld contract prompt")
    if joint and not manifest.get("with_responses"):
        raise ValueError("--target both requires a dataset built with --with-responses")
    signature, coverage = dataset_index(dataset, manifest, args.limit_per_split)
    if any(not content["planned"] for content in coverage.values()):
        raise ValueError("Train and dev both need at least one eligible transition")
    config = {
        "version": VERSION,
        "data_sha256": signature,
        "prompt_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
        "url": args.url,
        "model": args.model,
        "temperature": 0,
        "max_tokens": args.max_tokens,
        "limit_per_split": args.limit_per_split,
    }
    if joint:
        config.update(target="both", joint_prompt_sha256=hashlib.sha256(JOINT_SYSTEM.encode()).hexdigest())
    options = generation_options(args)
    if options:
        config["generation"] = options
    if getattr(args, "constrained_json", False):
        schemas = {app: output_schema(app, joint) for app in TABLES}
        config["output_schema_sha256"] = hashlib.sha256(canonical(schemas).encode()).hexdigest()
    initial, contracts = None, None
    external_transactions = {} if uses_contract else None
    funding_cards = {} if uses_contract else None
    if args.prompt != "baseline":
        data = args.appworld_data or Path(manifest.get("appworld_data", DEFAULT_DATA))
        with tqdm(
            episodes(dataset, manifest, args.limit_per_split),
            total=sum(item["planned_tasks"] for item in coverage.values()),
            desc="AppWorld task-start states",
            unit="task",
            dynamic_ncols=True,
        ) as tasks:
            initial = initial_states(
                data,
                tasks,
                on_progress=tasks.set_postfix_str,
                external_transactions=external_transactions,
                funding_cards=funding_cards,
            )
        snapshot_rows = [
            [task_id, app, actor, state]
            for task_id, accounts in sorted(initial.items())
            for (app, actor), state in sorted(accounts.items())
        ]
        prompt_source = {"system": SYSTEM + "\n" + GUIDANCE, "app_rules": APP_RULES}
        if uses_contract:
            contracts = tool_contracts(data, include_messages=include_messages)
            response_guidance = CONTRACT_RESPONSE_GUIDANCE
            if include_messages:
                response_guidance += MESSAGE_GUIDANCE
                config["response_messages"] = True
            prompt_source = {
                "system": SYSTEM + CONTRACT_GUIDANCE,
                "joint_system": JOINT_SYSTEM + CONTRACT_GUIDANCE + response_guidance,
                "addressed_state_guidance": ADDRESSED_STATE_GUIDANCE,
                "empty_patch_guidance": EMPTY_PATCH_GUIDANCE,
                "app_rules": APP_RULES,
                "tools": contracts,
            }
            if args.prompt in V5_CONTRACT_PROMPTS:
                prompt_source["v5_refinements"] = {
                    module.__name__: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                    for module in (appworld_file_prompt_v5, appworld_prompt_v5)
                }
            if args.prompt == ARCHIVE_PATH_PROMPT and joint:
                prompt_source["archive_response_guidance"] = ARCHIVE_RESPONSE_GUIDANCE
            config["task_start_visibility_sha256"] = hashlib.sha256(
                canonical(external_transactions).encode()
            ).hexdigest()
            config["task_start_funding_cards_sha256"] = hashlib.sha256(canonical(funding_cards).encode()).hexdigest()
        config.update(
            prompt_variant=args.prompt,
            prompt_sha256=hashlib.sha256(canonical(prompt_source).encode()).hexdigest(),
            initial_state_sha256=hashlib.sha256(canonical(snapshot_rows).encode()).hexdigest(),
        )
    args.output.mkdir(parents=True, exist_ok=True)
    save_config(args.output / "config.json", config)
    path = args.output / "predictions.jsonl"
    predictions = []
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            predictions = [json.loads(line) for line in stream]
    done = {record["case_id"] for record in predictions}
    if len(done) != len(predictions):
        raise ValueError(f"Duplicate case IDs in {path}")
    planned = sum(item["planned"] for item in coverage.values())
    total, correct = Counter(), Counter()

    def count(record):
        groups = ["state EM", record["split"]]
        if record["split"] == "dev" and record["state_changed"] and record["app"] != "supervisor":
            groups.append("dev app changes")
        total.update(groups)
        if record["correct"]:
            correct.update(groups)
        if joint and record["response_correct"] is not None:
            total.update(["response", "joint"])
            if record["response_correct"]:
                correct["response"] += 1
                correct["joint"] += int(record["correct"])

    def scores():
        groups = (
            ("dev app changes", "state EM", "response", "joint")
            if joint
            else (
                "dev app changes",
                "state EM",
                "train",
                "dev",
            )
        )
        return " | ".join(
            f"{group} {correct[group] / total[group]:.1%}" if total[group] else f"{group} —" for group in groups
        )

    for record in predictions:
        count(record)
    try:
        with (
            path.open("a", encoding="utf-8", buffering=1) as stream,
            ThreadPoolExecutor(args.workers) as pool,
            tqdm(
                total=planned,
                initial=len(predictions),
                desc="AgentWorld inference",
                unit="case",
                dynamic_ncols=True,
                postfix=scores(),
            ) as progress,
        ):
            for split, episode, rows in episodes(dataset, manifest, args.limit_per_split):
                pending = [row for row in rows if case_id(split, episode, row) not in done]
                if not pending:
                    continue
                task_initial = None if initial is None else initial[episode["task_id"]]
                run_case = partial(
                    predict,
                    split=split,
                    episode=episode,
                    args=args,
                    task_initial_states=task_initial,
                    contracts=contracts,
                    external_transactions=(external_transactions or {}).get(episode["task_id"]),
                    funding_cards=(funding_cards or {}).get(episode["task_id"]),
                )
                futures = [pool.submit(run_case, row) for row in pending]
                first_error = None
                for future in as_completed(futures):
                    if future.cancelled():
                        continue
                    try:
                        record = future.result()
                    except SimulatorError as exc:
                        if first_error is None:
                            first_error = exc
                            for waiting in futures:
                                waiting.cancel()
                        continue
                    stream.write(canonical(record) + "\n")
                    predictions.append(record)
                    count(record)
                    progress.set_postfix_str(scores(), refresh=False)
                    progress.update()
                if first_error is not None:
                    raise first_error
    except SimulatorError as exc:
        raise SystemExit(f"Stopped after {len(predictions)}/{planned} requests: {exc}. Rerun to resume.") from exc
    finally:
        report = summary(predictions, coverage, joint=joint)
        save_json(args.output / "summary.json", report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    collect = sub.add_parser("build", help="Replay native AppWorld reference transitions")
    collect.add_argument("--task-parquet-dir", type=Path, default=DEFAULT_TASKS)
    collect.add_argument("--official-splits", action="store_true", help="Use all official train/dev tasks")
    collect.add_argument("--recorded-gold", type=Path, help="Build from verified saved AppWorld traces")
    collect.add_argument(
        "--with-responses", action="store_true", help="Capture native response bodies and API outcomes"
    )
    collect.add_argument("--appworld-data", type=Path, default=DEFAULT_DATA)
    collect.add_argument("--appworld-python", type=Path, default=APPWORLD_PYTHON)
    collect.add_argument("--seed", type=int, default=42)
    collect.add_argument("--max-state-chars", type=int, default=100_000)
    collect.add_argument("--timeout", type=float, default=300, help="Native capture timeout per task in seconds")
    collect.set_defaults(run=build)
    evaluate = sub.add_parser("infer", help="Predict and score state transitions and responses over vLLM")
    evaluate.add_argument(
        "--data", type=Path, required=True, help="Gold dataset directory or AppWorld fidelity .bundle"
    )
    evaluate.add_argument(
        "--appworld-data", type=Path, help="Local AppWorld data directory for task snapshots and API docs"
    )
    evaluate.add_argument("--url", default="http://127.0.0.1:8000/v1")
    evaluate.add_argument("--model", default=DEFAULT_MODEL)
    evaluate.add_argument("--timeout", type=float, default=300)
    evaluate.add_argument("--max-tokens", type=int, default=8192)
    evaluate.add_argument("--workers", type=int, default=4)
    evaluate.add_argument(
        "--target",
        choices=("state", "both"),
        default="state",
        help="Score state deltas alone or also score observable API response bodies",
    )
    evaluate.add_argument(
        "--prompt",
        choices=("baseline", "appworld", *CONTRACT_PROMPTS),
        default="baseline",
        help="Choose the AppWorld context and contract version. The v5 archive-path variant adds "
        "the native absolute path rule for successful compression responses.",
    )
    evaluate.add_argument(
        "--response-messages",
        action="store_true",
        help="Add static native success and error message candidates to the joint contract prompt",
    )
    evaluate.add_argument(
        "--constrained-json", action="store_true", help="Request vLLM JSON Schema decoding for the final answer"
    )
    thinking = evaluate.add_mutually_exclusive_group()
    thinking.add_argument(
        "--thinking-budget", type=int, help="Maximum reasoning tokens per request with vLLM --reasoning-config"
    )
    thinking.add_argument("--no-thinking", action="store_true", help="Disable thinking through the Qwen chat template")
    evaluate.add_argument(
        "--presence-penalty", type=float, help="Override the vLLM presence penalty (defaults to the server setting)"
    )
    evaluate.set_defaults(run=infer)
    for command in (collect, evaluate):
        command.add_argument("--output", type=Path, required=True, help="Experiment directory, reused only on resume")
        command.add_argument("--limit-per-split", type=int, help="Limit tasks for build or transitions for infer")
    args = parser.parse_args()
    numeric_limits = [
        args.timeout,
        getattr(args, "workers", 1),
        getattr(args, "max_tokens", 1),
        getattr(args, "max_state_chars", 1),
    ]
    if any(not math.isfinite(value) or value <= 0 for value in numeric_limits):
        parser.error("Limits and timeout must be positive and finite")
    if args.limit_per_split is not None and args.limit_per_split <= 0:
        parser.error("--limit-per-split must be positive")
    thinking_budget = getattr(args, "thinking_budget", None)
    if thinking_budget is not None and not 0 <= thinking_budget < args.max_tokens:
        parser.error("--thinking-budget must be non-negative and smaller than --max-tokens")
    presence_penalty = getattr(args, "presence_penalty", None)
    if presence_penalty is not None and not -2 <= presence_penalty <= 2:
        parser.error("--presence-penalty must be between -2 and 2")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Another evaluation is writing to {args.output}")
        args.run(args)


if __name__ == "__main__":
    main()
