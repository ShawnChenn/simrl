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

import io
import json
import sqlite3
import unittest
from contextlib import closing, nullcontext
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError

from .appworld_messages import endpoint_templates
from .appworld_prompt import (
    ADDRESSED_WRITE_TABLES,
    EMPTY_PATCH_GUIDANCE,
    MESSAGE_GUIDANCE,
    funding_card_at_start,
    schema_shape,
    transaction_visibility_at_start,
)
from .appworld_state import TABLES, apply_patch, capture_task, fields, mirror_state, snapshot
from .eval_state import JOINT_SYSTEM, SYSTEM, make_messages, paired_metrics, parse_changes, predict
from .lwm_env import SimulatorError


class MirrorStateTest(unittest.TestCase):
    def test_shared_paths_stay_scoped_to_actor(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript("""
                CREATE TABLE directories (user_id INTEGER NOT NULL, tilde_path TEXT, record_hash TEXT);
                CREATE TABLE files (user_id INTEGER NOT NULL, tilde_path TEXT, content TEXT, record_hash TEXT);
                INSERT INTO directories VALUES (1, '~/', 'a'), (2, '~/', 'b');
                INSERT INTO files VALUES (1, '~/keep', 'old', 'a'), (2, '~/keep', 'other', 'b'),
                                         (1, '~/gone', 'old', 'a'), (2, '~/gone', 'other', 'b');
            """)
            other = snapshot(db, "file_system", 2)
            state = {"directories": {"~/": {}}, "files": {"~/keep": {"content": "new"}, "~/new": {"content": "x"}}}
            mirror_state(db, "file_system", 1, state)
            self.assertEqual(snapshot(db, "file_system", 1), state)
            self.assertEqual(snapshot(db, "file_system", 2), other)


class NativeCaptureTest(unittest.TestCase):
    def test_requester_accepts_appworld_keyword_names_and_positional_calls(self):
        with closing(sqlite3.connect(":memory:")) as database:
            database.executescript("""
                CREATE TABLE supervisors (id INTEGER PRIMARY KEY, email TEXT);
                INSERT INTO supervisors VALUES (1, 'supervisor@example.test');
                CREATE TABLE tasks (id INTEGER PRIMARY KEY AUTOINCREMENT,
                                    supervisor_id INTEGER, status TEXT, answer TEXT);
                INSERT INTO tasks (supervisor_id, status) VALUES (1, 'pending');
            """)
            calls = []

            def request_http(_app_name, _api_name, **kwargs):
                calls.append((_app_name, _api_name, kwargs))
                if kwargs.get("status") == "invalid":
                    return SimpleNamespace(status_code=422, body={"message": "invalid status"})
                if _api_name == "complete_task":
                    database.execute("UPDATE tasks SET status = ? WHERE id = 1", (kwargs["status"],))
                return SimpleNamespace(status_code=200, body={"message": "ok"})

            def request(_app_name, _api_name, **kwargs):
                return world.requester._request(_app_name=_app_name, _api_name=_api_name, **kwargs).body

            def solution(_apis, requester):
                requester.request("supervisor", "show_profile")
                response = requester.request(
                    _app_name="supervisor",
                    _api_name="complete_task",
                    raise_on_failure=False,
                    status="success",
                )
                self.assertEqual(response, {"message": "ok"})
                failure = requester.request("supervisor", "complete_task", status="invalid")
                self.assertEqual(failure, {"message": "invalid status"})
                response.clear()

            class ApiDocs(dict):
                def function_calling(self):
                    return [{"function": {"name": "supervisor__complete_task"}}]

            world = SimpleNamespace(
                apis=None,
                requester=SimpleNamespace(request=request, _request=request_http),
                models={
                    "supervisor": SimpleNamespace(
                        SQLModel=SimpleNamespace(
                            db=SimpleNamespace(connection=database),
                        )
                    )
                },
                task=SimpleNamespace(
                    api_docs=ApiDocs(supervisor={"complete_task": {"method": "POST"}}),
                    supervisor={"email": "supervisor@example.test"},
                    datetime=datetime(2026, 1, 1),
                    ground_truth=SimpleNamespace(compiled_solution_module=lambda: SimpleNamespace(solution=solution)),
                ),
                save_state=lambda: None,
                evaluate=lambda: SimpleNamespace(success=True),
            )
            for with_responses in (False, True):
                with self.subTest(with_responses=with_responses):
                    database.execute("UPDATE tasks SET status = 'pending'")
                    calls.clear()
                    episode = capture_task(
                        lambda **_: nullcontext(world), "task_1", 42, "test", 10_000, with_responses=with_responses
                    )
                    self.assertEqual(
                        calls,
                        [
                            ("supervisor", "show_profile", {}),
                            ("supervisor", "complete_task", {"raise_on_failure": False, "status": "success"}),
                            ("supervisor", "complete_task", {"status": "invalid"}),
                        ],
                    )
                    self.assertIs(world.requester.request, request)
                    self.assertIs(world.requester._request, request_http)
                    self.assertEqual(episode["total_calls"], 3)
                    self.assertEqual(episode["excluded"], {"outside_scope": 1})
                    row, failure = episode["rows"]
                    self.assertEqual(
                        row["action"],
                        {
                            "name": "supervisor__complete_task",
                            "arguments": {"status": "success"},
                        },
                    )
                    self.assertEqual(row["state_before"]["tasks"]["1"]["status"], "pending")
                    self.assertEqual(row["gold_changes"], {"tasks": {"1": {"answer": None, "status": "success"}}})
                    self.assertEqual(failure["gold_changes"], {})
                    if with_responses:
                        self.assertEqual(row["gold_response"], {"message": "ok"})
                        self.assertEqual(row["native_status"], 200)
                        self.assertEqual(row["call_type"], "write_success")
                        self.assertEqual(failure["gold_response"], {"message": "invalid status"})
                        self.assertEqual(failure["native_status"], 422)
                        self.assertEqual(failure["call_type"], "api_failure")
                        self.assertIsNone(failure["response_skip_reason"])
                    else:
                        self.assertNotIn("gold_response", row)


class AppWorldPromptTest(unittest.TestCase):
    def test_request_combines_schema_thinking_budget_and_neutral_presence_penalty(self):
        api = "file_system__create_file"
        episode = {"task_id": "task_1", "task_time": "2026-01-01T00:00:00", "tools": {api: {}}}
        changes = {"files": {"~/data.csv": {"content": "A\nB\n"}}}
        row = {
            "step": 3,
            "app": "file_system",
            "actor_id": 1,
            "next_ids": {},
            "state_before": {"files": {}, "directories": {}},
            "action_context": {},
            "action": {"name": api, "arguments": {"file_path": "~/data.csv"}},
            "gold_changes": changes,
            "gold_response": {"message": "File created."},
            "response_skip_reason": None,
            "native_status": 200,
            "call_type": "write_success",
        }
        args = SimpleNamespace(
            url="http://unit.test/v1",
            model="test-model",
            timeout=1,
            max_tokens=8192,
            target="both",
            constrained_json=True,
            thinking_budget=1024,
            presence_penalty=0,
        )
        content = json.dumps({"changes": changes, "response": row["gold_response"]})
        reply = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
        with patch("realenv_rl.lwm_env.urlopen", return_value=io.BytesIO(json.dumps(reply).encode())) as call:
            result = predict(row, split="train", episode=episode, args=args)
        request = json.loads(call.call_args.args[0].data)
        self.assertTrue(result["correct"] and result["response_correct"])
        self.assertEqual(request["thinking_token_budget"], 1024)
        self.assertEqual(request["max_tokens"], 8192)
        self.assertEqual(request["presence_penalty"], 0)
        self.assertEqual(request["response_format"]["type"], "json_schema")
        schema = request["response_format"]["json_schema"]["schema"]
        self.assertEqual(set(schema["required"]), {"changes", "response"})
        file_schema = schema["properties"]["changes"]["properties"]["files"]
        self.assertEqual(file_schema["additionalProperties"]["anyOf"][0]["required"], ["content"])
        self.assertNotIn("~/data.csv", json.dumps(schema))
        self.assertNotIn("File created.", json.dumps(schema))

    def test_contract_prompt_is_independent_of_outcome_and_score_eligibility(self):
        api = "spotify__like_song"
        contract = {
            "projected_writes": ["song_likes"],
            "response_schemas": {"success": {"type": "object", "properties": {"message": {"type": "string"}}}},
            "message_templates": {
                "success": [{"text": "Song liked."}],
                "failure": [{"text": "Already liked.", "when": ["song_id in current_likes"]}],
            },
        }
        episode = {"task_id": "task_1", "task_time": "2026-01-01T00:00:00", "tools": {api: {}}}
        before = {table: {} for table in fields("spotify")}
        before["song_likes"]["71"] = {}
        initial = {**before, "song_likes": {}}
        row = {
            "step": 7,
            "app": "spotify",
            "actor_id": 1,
            "next_ids": {},
            "state_before": before,
            "action": {"name": api, "arguments": {"song_id": 71}},
            "action_context": {"song_id_exists": True},
            "response_context": {},
            "gold_changes": {},
            "gold_response": {"message": "private-native-body"},
            "native_status": 422,
            "call_type": "api_failure",
            "response_skip_reason": None,
        }
        changed_labels = {
            **row,
            "gold_changes": {"song_likes": {"71": None}},
            "gold_response": {"message": "another-body"},
            "native_status": 200,
            "call_type": "write_success",
            "response_skip_reason": "unsupported_response_type",
        }
        args = SimpleNamespace(url="http://unit.test/v1", model="test-model", timeout=1, max_tokens=100, target="both")
        completion = {
            "finish_reason": "stop",
            "message": {"content": '{"response":{"message":"private-native-body"},"changes":{}}'},
        }
        with patch("realenv_rl.eval_state.complete_chat", return_value=completion) as call:
            result = predict(
                row,
                split="dev",
                episode=episode,
                args=args,
                task_initial_states={("spotify", 1): initial},
                contracts={api: contract},
            )
            altered = predict(
                changed_labels,
                split="dev",
                episode=episode,
                args=args,
                task_initial_states={("spotify", 1): initial},
                contracts={api: contract},
            )
        messages, altered_messages = (call_args.args[2] for call_args in call.call_args_list)
        self.assertEqual(messages, altered_messages)
        self.assertIn(MESSAGE_GUIDANCE, messages[0]["content"])
        self.assertTrue(result["response_correct"])
        self.assertIsNone(altered["response_correct"])
        prompt = json.loads(messages[1]["content"])
        self.assertEqual(prompt["tool"], contract)
        self.assertNotIn("state_before", prompt)
        self.assertEqual(prompt["current_lookups"]["rows"]["song_likes"], {"key": "71", "present": True, "row": {}})
        self.assertEqual(prompt["initial_state"]["rows_absent_at_task_start"], {"song_likes": ["71"]})
        self.assertNotIn("private-native-body", messages[1]["content"])
        missing_reference = make_messages(episode, {**row, "action_context": {}}, initial, contract=contract)
        self.assertEqual(json.loads(missing_reference[1]["content"])["state_before"], before)

    def test_move_prompt_uses_current_source_and_only_addressed_history(self):
        api = "file_system__move_file"
        source, dest = "~/old.txt", "~/renamed.txt"
        current = {"files": {source: {"content": "latest"}}, "directories": {"~/": {}}}
        initial = {
            "files": {
                source: {"content": "earlier"},
                dest: {"content": "removed"},
                "~/unrelated.txt": {"content": "unrelated history"},
            },
            "directories": {"~/": {}},
        }
        row = {
            "app": "file_system",
            "actor_id": 7,
            "next_ids": {},
            "state_before": current,
            "action_context": {"home_directory_path": "/home/test/"},
            "action": {"name": api, "arguments": {"source_file_path": source, "destination_file_path": dest}},
        }
        episode = {"task_time": "2026-01-01T00:00:00"}
        messages = make_messages(episode, row, initial, contract={"name": api}, paired=True)
        payload = json.loads(messages[1]["content"])
        paths = payload["current_lookups"]["file_paths"]
        self.assertEqual(paths["source_file_path"]["row"], {"content": "latest"})
        self.assertFalse(paths["destination_file_path"]["present"])
        self.assertEqual(paths["destination_file_path"]["parent_directory"], {"key": "~/", "present": True})
        self.assertEqual(
            payload["initial_state"]["different_rows_at_task_start"],
            {
                "files": {source: {"content": "earlier"}, dest: {"content": "removed"}},
            },
        )
        self.assertEqual(payload["state_summary"]["initial_rows_by_table"]["files"], 3)
        self.assertEqual(list(payload)[-2:], ["current_lookups", "action"])
        self.assertEqual(payload["state_before"], current)

    def test_v5_prediction_changes_only_prompt_for_external_like(self):
        api = "venmo__like_transaction"
        before = {table: {} for table in fields("venmo")}
        episode = {"task_id": "task", "task_time": "2026-01-01"}
        inputs = dict(
            split="dev",
            episode=episode,
            task_initial_states={("venmo", 4): before},
            contracts={api: {"name": api, "projected_writes": ADDRESSED_WRITE_TABLES[api]}},
            external_transactions={12: "public"},
        )
        row = {
            "app": "venmo",
            "actor_id": 4,
            "step": 1,
            "action_context": {},
            "next_ids": {},
            "action": {"name": api, "arguments": {"transaction_id": 12}},
            "state_before": before,
            "gold_changes": {"transaction_likes": {"12": {}}},
            "gold_response": {"message": "ok"},
            "call_type": "write_success",
            "native_status": 200,
            "response_skip_reason": None,
        }
        args = SimpleNamespace(
            url="http://unit.test/v1",
            model="test-model",
            timeout=1,
            max_tokens=8192,
            target="both",
            constrained_json=True,
            thinking_budget=512,
            presence_penalty=0,
        )
        reply = {
            "finish_reason": "stop",
            "message": {"content": json.dumps({"response": row["gold_response"], "changes": row["gold_changes"]})},
        }
        with patch("realenv_rl.eval_state.complete_chat", return_value=reply) as call:
            v4 = predict(row, args=args, **inputs)
            args.prompt = "appworld-contract-v5"
            v5 = predict(row, args=args, **inputs)
            predict(
                {
                    **row,
                    "gold_changes": {},
                    "gold_response": {"message": "alternative"},
                    "call_type": "api_failure",
                    "native_status": 422,
                    "response_skip_reason": "unaudited",
                },
                args=args,
                **inputs,
            )
        old, new, relabeled = call.call_args_list
        self.assertEqual(v4, v5)
        self.assertTrue(v5["correct"] and v5["response_correct"])
        self.assertEqual(old.kwargs, new.kwargs)
        self.assertEqual(new.kwargs["thinking_token_budget"], 512)
        self.assertIn(
            "transactions",
            new.kwargs["response_format"]["json_schema"]["schema"]["properties"]["changes"]["properties"],
        )
        self.assertEqual(new, relabeled)
        self.assertEqual(
            json.loads(old.args[2][1]["content"])["tool"]["projected_writes"], ["transactions", "transaction_likes"]
        )
        self.assertEqual(json.loads(new.args[2][1]["content"])["tool"]["projected_writes"], ["transaction_likes"])

    def test_move_lookups_cover_overwrite_and_missing_ancestors(self):
        api = "file_system__move_file"
        before = {
            "files": {"~/src.txt": {"content": "new"}, "~/existing.txt": {"content": "old"}},
            "directories": {"~/": {}},
        }
        row = {
            "app": "file_system",
            "actor_id": 7,
            "next_ids": {},
            "state_before": before,
            "action_context": {"home_directory_path": "/home/test/"},
        }
        contract = {"name": api, "projected_writes": ADDRESSED_WRITE_TABLES[api]}
        for destination in ("~/existing.txt", "~/missing/nested/new.txt"):
            with self.subTest(destination=destination):
                row["action"] = {
                    "name": api,
                    "arguments": {
                        "source_file_path": "~/src.txt",
                        "destination_file_path": destination,
                        "overwrite": True,
                    },
                }
                messages = make_messages({"task_time": "2026-01-01"}, row, before, contract=contract, paired=True)
                payload = json.loads(messages[1]["content"])
                self.assertNotIn("state_before", payload)
                paths = payload["current_lookups"]["file_paths"]
                self.assertEqual(paths["source_file_path"]["row"], {"content": "new"})
                dst = paths["destination_file_path"]
                self.assertEqual(dst["files_key"], destination)
                self.assertEqual(dst["absolute_path"], "/home/test/" + destination[2:])
                if destination == "~/existing.txt":
                    self.assertEqual(dst["row"], {"content": "old"})
                    self.assertTrue(dst["parent_directory"]["present"])
                else:
                    self.assertIsNone(dst["row"])
                    self.assertEqual(dst["parent_directory"], {"key": "~/missing/nested/", "present": False})
                    self.assertEqual(dst["ancestor_directory_presence"], {"~/missing/": False, "~/": True})

    def test_account_deletion_inventory_includes_composite_and_retained_keys(self):
        api = "spotify__delete_account"
        before = {table: {} for table in fields("spotify")}
        before["playlist_songs"] = {"11/5": {}, "11/21": {}}
        before["song_likes"] = {"5": {}}
        before["song_reviews"] = {"123": {"song_id": 5, "title": "unused prose", "rating": 4, "text": ""}}
        row = {
            "app": "spotify",
            "actor_id": 7,
            "state_before": before,
            "next_ids": {},
            "action": {"name": api, "arguments": {"access_token": "<session-token>"}},
            "action_context": {},
        }
        contract = {"name": api, "projected_writes": ADDRESSED_WRITE_TABLES[api]}
        messages = make_messages({"task_time": "2026-01-01"}, row, before, contract=contract, paired=True)
        payload = json.loads(messages[1]["content"])
        self.assertNotIn("state_before", payload)
        self.assertNotIn("unused prose", messages[1]["content"])
        self.assertEqual(
            payload["current_lookups"]["actor_row_keys_by_table"],
            {table: sorted(rows) for table, rows in before.items()},
        )
        self.assertIn("playlist_songs", payload["schema"])
        self.assertNotIn("song_likes", payload["schema"])

    def test_venmo_lookups_resolve_relationship_and_balance_to_the_current_actor(self):
        before = {table: {} for table in fields("venmo")}
        before["users"] = {"4": {"venmo_balance": 10.0}}
        before["transactions"] = {
            "5": {"sender_id": 4, "receiver_id": 8, "amount": 3.0, "description": "", "private": False, "like_count": 2}
        }
        initial = {**before, "users": {"4": {"venmo_balance": 13.0}}}
        row = {"app": "venmo", "actor_id": 4, "state_before": before, "next_ids": {}, "action_context": {}}
        for api, arguments, tables in [
            ("venmo__like_transaction", {"transaction_id": 5}, {"transactions", "transaction_likes"}),
            ("venmo__create_transaction", {"receiver_email": "other@example.test"}, {"users"}),
        ]:
            with self.subTest(api=api):
                row["action"] = {"name": api, "arguments": arguments}
                row["next_ids"] = {"notifications": 10, "transactions": 13, "users": 19}
                contract = {"name": api, "projected_writes": ADDRESSED_WRITE_TABLES[api]}
                if api == "venmo__create_transaction":
                    contract["new_id_table"] = "transactions"
                messages = make_messages({"task_time": "2026-01-01"}, row, initial, contract=contract)
                payload = json.loads(messages[1]["content"])
                self.assertNotIn("state_before", payload)
                self.assertEqual(set(payload["schema"]), set(contract["projected_writes"]))
                lookups = payload["current_lookups"]["rows"]
                self.assertEqual(set(lookups), tables)
                if "users" in tables:
                    self.assertEqual(payload["next_row_ids"], {"transactions": 13})
                    self.assertEqual(lookups["users"], {"key": "4", "present": True, "row": {"venmo_balance": 10.0}})
                    self.assertEqual(
                        payload["initial_state"]["different_rows_at_task_start"], {"users": initial["users"]}
                    )
                else:
                    self.assertEqual(payload["next_row_ids"], {})
                    self.assertEqual(lookups["transactions"]["row"], before["transactions"]["5"])
                    self.assertEqual(lookups["transaction_likes"], {"key": "5", "present": False, "row": None})
                    self.assertEqual(payload["initial_state"]["different_rows_at_task_start"], {})

    def test_external_like_gets_only_visibility_of_the_addressed_task_start_transaction(self):
        before = {table: {} for table in fields("venmo")}
        api = "venmo__like_transaction"
        row = {"app": "venmo", "actor_id": 4, "state_before": before, "next_ids": {}, "action_context": {}}
        contract = {"name": api, "projected_writes": ADDRESSED_WRITE_TABLES[api]}
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE transactions (id INTEGER PRIMARY KEY, private BOOLEAN)")
            db.executemany("INSERT INTO transactions VALUES (?, ?)", [(12, 0), (13, 1)])
            for target, expected in [(12, "public"), (13, "private"), (14, "absent")]:
                with self.subTest(target=target):
                    row["action"] = {"name": api, "arguments": {"transaction_id": target}}
                    visibility = transaction_visibility_at_start(db, target)
                    messages = make_messages(
                        {"task_time": "2026-01-01"}, row, before, contract=contract, task_start_visibility=visibility
                    )
                    payload = json.loads(messages[1]["content"])
                    self.assertEqual(
                        payload["initial_state"]["external_transaction"],
                        {"transaction_id": target, "visibility_at_task_start": expected},
                    )
                    self.assertFalse(payload["current_lookups"]["rows"]["transactions"]["present"])
                    self.assertEqual(payload["current_lookups"]["rows"]["transactions"]["key"], str(target))

    def test_addressed_table_and_transaction_fields_follow_the_public_schema_order(self):
        for api, tables in ADDRESSED_WRITE_TABLES.items():
            order = TABLES[api.split("__")[0]]
            self.assertEqual(tables, [name for name in order if name in tables], api)
        api = "venmo__like_transaction"
        before = {name: {} for name in TABLES["venmo"]}
        tx = {"private": True, "like_count": 1, "description": "", "amount": 8.0, "receiver_id": 2, "sender_id": 1}
        before["transactions"]["9"] = tx
        row = {
            "app": "venmo",
            "actor_id": 2,
            "state_before": before,
            "next_ids": {},
            "action_context": {},
            "action": {"name": api, "arguments": {"transaction_id": 9}},
        }
        contract = {"name": api, "projected_writes": ADDRESSED_WRITE_TABLES[api]}
        messages = make_messages({"task_time": "2026-01-01"}, row, before, paired=True, contract=contract)
        lookups = json.loads(messages[1]["content"])["current_lookups"]
        self.assertEqual(lookups["transaction_actor_roles"], ["receiver"])
        self.assertEqual(list(lookups["rows"]), ["transactions", "transaction_likes"])
        self.assertEqual(list(lookups["rows"]["transactions"]["row"]), fields("venmo")["transactions"])
        self.assertEqual(lookups["rows"]["transactions"]["row"], tx)

    def test_funding_card_is_actor_scoped_and_valid_through_end_of_expiry_month(self):
        with closing(sqlite3.connect(":memory:")) as venmo, closing(sqlite3.connect(":memory:")) as admin:
            identity = (
                "owner_name TEXT, card_number INTEGER, expiry_year INTEGER, expiry_month INTEGER, cvv_number INTEGER"
            )
            venmo.execute(f"CREATE TABLE payment_cards (id INTEGER, user_id INTEGER, {identity})")
            admin.execute(f"CREATE TABLE payment_cards (balance REAL, {identity})")
            values = ("Mock", 1, 2026, 5, 0)
            venmo.execute("INSERT INTO payment_cards VALUES (2, 3, ?, ?, ?, ?, ?)", values)
            admin.execute("INSERT INTO payment_cards VALUES (100.0, ?, ?, ?, ?, ?)", values)
            facts = funding_card_at_start(venmo, admin, 3, 2, "2026-05-31T23:59:59")
            self.assertEqual(
                facts, {"payment_card_id": 2, "balance_at_task_start": 100.0, "expired_at_task_start": False}
            )
            self.assertEqual(
                funding_card_at_start(venmo, admin, 3, 2, "2026-06-01"),
                {"payment_card_id": 2, "expired_at_task_start": True},
            )
            self.assertIsNone(funding_card_at_start(venmo, admin, 4, 2, "2026-05-31"))
            admin.execute("UPDATE payment_cards SET cvv_number=1")
            self.assertIsNone(funding_card_at_start(venmo, admin, 3, 2, "2026-05-31"))

        api = "venmo__create_transaction"
        before = {name: {} for name in TABLES["venmo"]}
        row = {
            "app": "venmo",
            "actor_id": 3,
            "state_before": before,
            "next_ids": {},
            "action_context": {},
            "action": {"name": api, "arguments": {"payment_card_id": 2, "amount": 39}},
        }
        contract = {"name": api, "projected_writes": ADDRESSED_WRITE_TABLES[api]}
        messages = make_messages({"task_time": "2026-05-31"}, row, before, contract=contract, task_start_card=facts)
        payload = json.loads(messages[1]["content"])
        self.assertEqual(payload["initial_state"]["funding_card"], facts)
        self.assertIs(type(payload["current_lookups"]["amount_as_float"]), float)
        self.assertIs(type(payload["action"]["arguments"]["amount"]), int)
        row["action"]["arguments"]["payment_card_id"] = 11
        mismatched = make_messages({"task_time": "2026-05-31"}, row, before, contract=contract, task_start_card=facts)
        self.assertNotIn("funding_card", json.loads(mismatched[1]["content"])["initial_state"])

    def test_read_queries_keep_response_inputs_and_have_an_empty_projected_write_set(self):
        api = "phone__search_text_messages"
        before = {table: {} for table in fields("phone")}
        before["user_text_messages"]["5"] = {"sender_id": 4, "receiver_id": 8, "message": "hello"}
        row = {
            "app": "phone",
            "actor_id": 4,
            "state_before": before,
            "next_ids": {"user_text_messages": 6},
            "action": {"name": api, "arguments": {}},
            "action_context": {},
        }
        messages = make_messages(
            {"task_time": "2026-01-01"}, row, before, paired=True, contract={"name": api, "projected_writes": []}
        )
        payload = json.loads(messages[1]["content"])
        self.assertIn(EMPTY_PATCH_GUIDANCE, messages[0]["content"])
        self.assertEqual(payload["state_before"], before)
        self.assertEqual(payload["next_row_ids"], {})

    def test_compact_venmo_prompt_still_scores_extra_writes_in_the_full_actor_projection(self):
        api = "venmo__remind_payment_request"
        before = {table: {} for table in fields("venmo")}
        row = {
            "app": "venmo",
            "actor_id": 4,
            "state_before": before,
            "next_ids": {"notifications": 12},
            "action": {"name": api, "arguments": {"payment_request_id": 1}},
            "action_context": {},
            "gold_changes": {},
            "step": 1,
        }
        wrong = {
            "changes": {
                "notifications": {
                    "12": {
                        "type": "reminder",
                        "title": "Reminder",
                        "message": "Pay now",
                        "read": False,
                    }
                }
            }
        }
        args = SimpleNamespace(
            url="http://unit.test", model="test", timeout=1, max_tokens=8192, constrained_json=True, thinking_budget=512
        )
        completion = {"finish_reason": "stop", "message": {"content": json.dumps(wrong)}}
        with patch("realenv_rl.eval_state.complete_chat", return_value=completion) as call:
            result = predict(
                row,
                split="dev",
                episode={"task_id": "task", "task_time": "2026-01-01"},
                args=args,
                task_initial_states={("venmo", 4): before},
                contracts={api: {"name": api, "projected_writes": []}},
            )
        self.assertEqual(result["status"], "mismatch")
        schema = call.call_args.kwargs["response_format"]["json_schema"]["schema"]
        self.assertIn("notifications", schema["properties"]["changes"]["properties"])

    def test_message_templates_include_static_success_and_conditional_failures(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "apis.py"
            source.write_text(
                """
def check_song(song_id):
    if song_id < 1:
        raise_http_exception(f"Invalid song ID {song_id}.")

def like_song(song_id):
    check_song(song_id)
    if song_id in likes:
        raise_http_exception("The song is already liked.")
    return {"message": "Song liked.", "song_id": song_id}
""",
                encoding="utf-8",
            )
            result = endpoint_templates(source, {})["like_song"]
        self.assertEqual(result["success"], [{"text": "Song liked."}])
        self.assertEqual(
            result["failure"],
            [
                {"text": "The song is already liked.", "when": ["song_id in likes"]},
                {"python_f_string": "f'Invalid song ID {song_id}.'", "when": ["song_id < 1"], "helper": "check_song"},
            ],
        )

    def test_response_schema_keeps_shape_and_excludes_example_values(self):
        documented = {
            "type": "array",
            "example": [{"message": "real-result"}],
            "items": {
                "type": "object",
                "required": ["message"],
                "properties": {
                    "message": {"type": "string", "example": "real-result", "default": "another-result"},
                },
            },
        }
        self.assertEqual(
            schema_shape(documented),
            {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["message"],
                    "properties": {
                        "message": {"type": "string"},
                    },
                },
            },
        )

    def test_initial_state_reconstructs_and_current_state_drives_the_prompt(self):
        app, api = "simple_note", "simple_note__update_note"
        initial_note = {"title": "Original", "content": "", "tags": [], "pinned": False}
        initial = {"notes": {"1": initial_note}}
        current = {"notes": {"1": {**initial_note, "title": "Current"}}}
        row = {
            "app": app,
            "actor_id": 3,
            "next_ids": {"notes": 2},
            "state_before": current,
            "action": {"name": api, "arguments": {"note_id": 1, "pinned": True}},
            "action_context": {},
            "gold_changes": {"notes": {"1": {**current["notes"]["1"], "pinned": True}}},
        }
        episode = {"task_time": "2026-01-01T00:00:00", "tools": {api: {"name": api}}}
        original = make_messages(episode, row)
        enhanced = make_messages(episode, row, initial)
        baseline, prompt = (json.loads(messages[1]["content"]) for messages in (original, enhanced))
        self.assertEqual(original[0]["content"], SYSTEM)
        self.assertEqual({key: prompt[key] for key in baseline}, baseline)
        self.assertEqual(prompt["state_before"], current)
        self.assertEqual(prompt["initial_state"]["base"], "state_before")
        reconstructed = apply_patch(prompt["state_before"], prompt["initial_state"]["changes"], fields(app))
        self.assertEqual(reconstructed, initial)
        self.assertEqual(prompt["state_summary"]["initial_rows_by_table"], {"notes": 1})
        self.assertTrue(prompt["environment"]["rules"])
        self.assertEqual(set(prompt) - set(baseline), {"environment", "state_summary", "initial_state"})
        self.assertNotIn("gold_changes", prompt)

    def test_inference_reports_vllm_failure_and_case_without_credentials(self):
        api = "supervisor__complete_task"
        episode = {"task_id": "task_1", "task_time": "2026-01-01T00:00:00", "tools": {api: {}}}
        row = {
            "step": 7,
            "app": "supervisor",
            "actor_id": 1,
            "next_ids": {},
            "state_before": {},
            "action": {"name": api},
            "action_context": {},
        }
        url = "http://127.0.0.1:8000/v1"
        args = SimpleNamespace(url=url, model="test-model", timeout=1, max_tokens=10)
        for body in (
            {"error": {"message": "EngineDeadError\nKey private-test-key was used."}},
            {"message": "EngineDeadError\nKey private-test-key was used."},
        ):
            response = HTTPError(url, 500, "Internal Server Error", {}, io.BytesIO(json.dumps(body).encode()))
            with (
                self.subTest(body=body),
                patch.dict("os.environ", {"LWM_API_KEY": "private-test-key"}),
                patch("realenv_rl.lwm_env.urlopen", side_effect=response),
                self.assertRaises(SimulatorError) as failure,
            ):
                predict(row, split="train", episode=episode, args=args)
            self.assertIn("train/task_1/7 (supervisor__complete_task)", str(failure.exception))
            self.assertIn("HTTP 500 (EngineDeadError Key [redacted] was used.)", str(failure.exception))
            self.assertNotIn("private-test-key", str(failure.exception))

    def test_joint_metrics_score_response_and_state_independently(self):
        api = "spotify__like_song"
        episode = {"task_id": "task_1", "task_time": "2026-01-01T00:00:00", "tools": {api: {}}}
        before = {table: {} for table in fields("spotify")}
        row = {
            "step": 3,
            "app": "spotify",
            "actor_id": 1,
            "next_ids": {},
            "state_before": before,
            "action": {"name": api, "arguments": {"song_id": 163}},
            "action_context": {},
            "gold_changes": {"song_likes": {"163": {}}},
            "gold_response": {"message": "Song liked."},
            "response_context": {},
            "response_skip_reason": None,
            "call_type": "write_success",
            "native_status": 200,
        }
        args = SimpleNamespace(url="http://unit.test/v1", model="test-model", timeout=1, max_tokens=100, target="both")
        cases = (
            ({"response": row["gold_response"], "changes": row["gold_changes"]}, True, True),
            ({"response": row["gold_response"], "changes": {}}, False, True),
            ({"response": {"message": "wrong"}, "changes": row["gold_changes"]}, True, False),
            ({"response": row["gold_response"]}, False, True),
            ({"changes": row["gold_changes"]}, True, False),
        )
        results = []
        for payload, state_ok, response_ok in cases:
            completion = {"finish_reason": "stop", "message": {"content": json.dumps(payload)}}
            with patch("realenv_rl.eval_state.complete_chat", return_value=completion) as call:
                result = predict(row, split="dev", episode=episode, args=args)
            messages = call.call_args.args[2]
            self.assertEqual(messages[0]["content"], JOINT_SYSTEM)
            self.assertNotIn("gold_response", json.loads(messages[1]["content"]))
            self.assertEqual(result["correct"], state_ok)
            self.assertEqual(result["response_correct"], response_ok)
            results.append(result)

        no_response = {**row, "response_skip_reason": "unobserved"}
        with patch("realenv_rl.eval_state.complete_chat", return_value=completion) as call:
            result = predict(no_response, split="dev", episode=episode, args=args)
        self.assertEqual(call.call_args.args[2][0]["content"], SYSTEM)
        self.assertTrue(result["correct"])
        self.assertIsNone(result["response_correct"])
        results.append(result)
        summary = paired_metrics(results)
        self.assertEqual(summary["response"]["exact_match"], 0.6)
        self.assertEqual(summary["paired_state"]["exact_match"], 0.6)
        self.assertEqual(summary["joint"]["exact_match"], 0.2)
        self.assertEqual(summary["response_excluded"], {"unobserved": 1})
        self.assertEqual(parse_changes('Result: {"changes":{}}.'), {})
