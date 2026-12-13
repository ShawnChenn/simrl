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

"""Exercise the call and score operations used by the verl AppWorld agent loop."""

import copy
import json
import sqlite3
import unittest
from datetime import datetime
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from .appworld_sim import SimulatedEpisode, simulator_config
from .appworld_state import canonical
from .aw_worker import Environment
from .lwm_env import SimulatorError, TransientSimulatorError, complete_chat


class SimRLTest(unittest.TestCase):
    def setUp(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE users(id INTEGER PRIMARY KEY, email TEXT);
            INSERT INTO users VALUES (1, 'a@example.test');
            CREATE TABLE notes(id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER,
                               title TEXT, content TEXT, tags TEXT, pinned INTEGER);
        """)
        supervisor = SimpleNamespace(AccountPassword=SimpleNamespace(all=lambda: []))
        note_models = SimpleNamespace(SQLModel=SimpleNamespace(db=SimpleNamespace(connection=db)))
        self.world = SimpleNamespace(
            models={"simple_note": note_models, "supervisor": supervisor},
            task=SimpleNamespace(supervisor={"email": "a@example.test"}, datetime=datetime(2026, 1, 1)),
        )
        self.tools = {
            "simple_note__" + name: {"parameters": {"properties": {"access_token": {}, "note_id": {}, "username": {}}}}
            for name in ("login", "create_note", "show_note")
        }
        self.note = {"title": "predicted", "content": "", "tags": [], "pinned": False}
        self.worker = Environment.__new__(Environment)
        self.worker.tools = self.tools
        self.worker.world = self.world
        config = simulator_config(reward_source="replay")
        with (
            patch("realenv_rl.appworld_sim.contracts", return_value=self.tools),
            patch.dict("os.environ", APPWORLD_ROOT="/tmp"),
        ):
            self.sim = self.worker.simulation = SimulatedEpisode(self.world, self.tools, config)
        self.endpoint = self.enterContext(patch("realenv_rl.appworld_sim.complete_chat"))

    def result(self, response, changes, finish="stop"):
        self.endpoint.return_value = {
            "finish_reason": finish,
            "message": {"content": json.dumps({"response": response, "changes": changes})},
        }

    def test_rollout_state_and_authenticated_reward_replay(self):
        self.worker.call("list_apis", {"app": "simple_note"})
        self.endpoint.assert_not_called()
        self.result({"access_token": "sim-session"}, {})
        self.worker.call("simple_note__login", {"username": "a@example.test"})
        self.result({"message": "sim-created"}, {"notes": {"1": self.note}})
        observed = self.worker.call("simple_note__create_note", {"access_token": "sim-session"})
        self.assertEqual(observed, {"message": "sim-created"})
        self.result(self.note, {})
        self.worker.call("simple_note__show_note", {"note_id": 1, "access_token": "sim-session"})
        call = self.endpoint.call_args
        payload = json.loads(call.args[2][-1]["content"])
        self.assertEqual(payload["state_before"]["notes"], {"1": self.note})
        self.assertEqual(payload["next_row_ids"]["notes"], 2)
        self.assertEqual(payload["action"]["arguments"]["access_token"], "<session-token>")
        self.assertEqual(self.sim.initial["simple_note"]["notes"], {})
        self.assertEqual(call.kwargs["thinking_token_budget"], 1024)
        self.assertEqual(call.kwargs["presence_penalty"], 0)
        self.assertEqual(call.kwargs["response_format"]["type"], "json_schema")
        self.assertEqual(call.args[4], 8192)
        self.world.save_state = Mock()
        self.world.evaluate = Mock(
            return_value=SimpleNamespace(success=False, passes=[], failures=[], pass_count=0, num_tests=1)
        )
        self.worker.native_call = Mock(side_effect=[{"access_token": "native-session"}, {}, {}])
        self.assertFalse(self.worker.score()["success"])
        calls = self.worker.native_call.call_args_list
        self.assertEqual([c.args[0] for c in calls], list(self.tools))
        self.assertEqual(calls[1].args[1], {"access_token": "native-session"})
        self.assertEqual(calls[2].args[1], {"access_token": "native-session", "note_id": 1})
        self.world.evaluate.assert_called_once()
        with self.assertRaises(RuntimeError):
            self.worker.score()

    def test_projected_prompt_reorder_preserves_content(self):
        history = [
            {
                "tool": "simple_note__login",
                "arguments": {"username": "a@example.test"},
                "response": {"access_token": "sim-session"},
            },
            {
                "tool": "simple_note__show_note",
                "arguments": {"note_id": 1},
                "response": {"notes": [{"text": "笔记", "pinned": True}], "count": 1},
            },
        ]
        payload = {
            "app": "simple_note",
            "initial_state": {"notes": {"1": {"text": "原始", "tags": ["a", "b"]}}},
            "nested": {"items": [1, True, None, 1.0], "empty": {}},
            "action": {"name": "simple_note__show_note", "arguments": {"note_id": 1}},
        }
        original_messages = [
            {"role": "system", "content": "stable system\nwith exact bytes"},
            {
                "role": "user",
                "content": json.dumps(
                    payload,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                ),
            },
        ]
        for with_history in (False, True):
            with self.subTest(with_history=with_history):
                self.sim.history = copy.deepcopy(history) if with_history else []
                with patch("realenv_rl.appworld_sim.make_messages", return_value=copy.deepcopy(original_messages)):
                    messages, projection = self.sim.messages("simple_note__show_note", {"note_id": 1})
                self.assertEqual(projection, "simple_note")
                self.assertEqual(messages[0], original_messages[0])
                self.assertEqual([message["role"] for message in messages], ["system", "user"])
                actual = json.loads(messages[-1]["content"])
                expected = json.loads(original_messages[-1]["content"])
                if with_history:
                    expected = {"recent_simulated_calls": history, **expected}
                    self.assertEqual(list(actual), [*payload, "recent_simulated_calls"])
                    self.assertEqual(actual["recent_simulated_calls"], history)
                else:
                    self.assertEqual(messages[-1]["content"], original_messages[-1]["content"])
                self.assertEqual(canonical(actual), canonical(expected))

    def test_unprojected_prompt_reorder_preserves_content(self):
        tool = "other__ping"
        tool_definition = {
            "name": tool,
            "parameters": {"properties": {"text": {}, "count": {}}},
            "examples": [{"text": "例", "flags": [True, None]}],
        }
        self.sim.tools[tool] = tool_definition
        arguments = {"text": " café", "count": 1, "enabled": True}
        action = {"name": tool, "arguments": arguments}
        history = [
            {"tool": tool, "arguments": {"text": "first"}, "response": {"value": [1, 2]}},
            {"tool": tool, "arguments": {"text": "second"}, "response": {"value": None}},
        ]
        legacy_payload = {
            "task_time": self.world.task.datetime.isoformat(),
            "action": action,
            "tool": tool_definition,
            "context": {},
        }
        for with_history in (False, True):
            with self.subTest(with_history=with_history):
                self.sim.history = copy.deepcopy(history) if with_history else []
                messages, projection = self.sim.messages(tool, arguments)
                self.assertIsNone(projection)
                self.assertEqual(
                    messages[0]["content"],
                    "Simulate the AppWorld API response using the tool and prior turns. "
                    "Return JSON with response and an empty changes object.",
                )
                actual = json.loads(messages[-1]["content"])
                expected = json.loads(canonical(legacy_payload))
                expected_order = ["task_time", "tool", "context", "action"]
                if with_history:
                    expected = {"recent_simulated_calls": history, **expected}
                    expected_order.append("recent_simulated_calls")
                    self.assertEqual(actual["recent_simulated_calls"], history)
                self.assertEqual(list(actual), expected_order)
                self.assertEqual(canonical(actual), canonical(expected))

    def test_invalid_completion_is_atomic(self):
        for changes, reason in (({"notes": {"1": self.note, "invalid": self.note}}, "stop"), ({}, "length")):
            with self.subTest(reason=reason):
                self.result({"message": "success"}, changes, finish=reason)
                observed = self.worker.call("simple_note__create_note", {})
                self.assertIn("error", observed)
                self.assertEqual(self.sim.state["simple_note"]["notes"], {})
                self.assertEqual(self.sim.history[-1]["tool"], "simple_note__create_note")
                self.assertEqual(self.sim.counters["simple_note"]["notes"], 1)
        self.assertEqual(self.sim.invalid_outputs, 2)
        replay = Mock()
        self.sim.replay(replay)
        self.assertEqual(replay.call_count, 2)

    def test_service_outage_propagates(self):
        self.sim.config["retries"] = 1
        self.endpoint.side_effect = TransientSimulatorError("HTTP 503")
        with (
            patch("realenv_rl.appworld_sim.time.sleep") as sleep,
            self.assertRaisesRegex(TransientSimulatorError, "exhausted 2 LWM"),
        ):
            self.worker.call("simple_note__create_note", {})
        sleep.assert_called_once()
        self.assertEqual(self.endpoint.call_count, 2)
        self.assertEqual(self.sim.history, [])
        self.assertEqual(self.sim.state["simple_note"]["notes"], {})

    def test_transient_retry_commits_and_replays_once(self):
        self.sim.config["retries"] = 1
        self.result({"message": "sim-created"}, {"notes": {"1": self.note}})
        self.endpoint.side_effect = [TransientSimulatorError("timed out"), self.endpoint.return_value]
        with patch("realenv_rl.appworld_sim.time.sleep"):
            observed = self.worker.call("simple_note__create_note", {})
        self.assertEqual(observed, {"message": "sim-created"})
        first, retry = self.endpoint.call_args_list
        self.assertEqual(first, retry)
        self.assertEqual(self.sim.lwm_calls, 2)
        self.assertEqual(self.sim.state["simple_note"]["notes"], {"1": self.note})
        replay = Mock()
        self.sim.replay(replay)
        replay.assert_called_once()

    def test_permanent_request_error_skips_retry(self):
        self.sim.config["retries"] = 1
        self.endpoint.side_effect = SimulatorError("HTTP 400")
        with self.assertRaisesRegex(SimulatorError, "400"):
            self.worker.call("simple_note__create_note", {})
        self.endpoint.assert_called_once()
        self.assertEqual(self.sim.history, [])

    def test_http_client_classifies_transient_failures(self):
        url = "http://localhost:1/v1/chat/completions"
        for cause in (
            TimeoutError("timed out"),
            URLError(TimeoutError("timed out")),
            HTTPError(url, 503, "unavailable", {}, BytesIO(b"")),
        ):
            with self.subTest(cause=cause), patch("realenv_rl.lwm_env.urlopen", side_effect=cause):
                with self.assertRaises(TransientSimulatorError):
                    complete_chat(url, "model", [], 180, 32, "EMPTY")
        with patch("realenv_rl.lwm_env.urlopen", side_effect=HTTPError(url, 400, "bad request", {}, BytesIO(b""))):
            with self.assertRaises(SimulatorError) as failure:
                complete_chat(url, "model", [], 180, 32, "EMPTY")
        self.assertNotIsInstance(failure.exception, TransientSimulatorError)


if __name__ == "__main__":
    unittest.main()
