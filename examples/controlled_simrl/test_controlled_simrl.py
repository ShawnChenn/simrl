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

"""Exercise the same worker RPC and native evaluator used by the DAPO launcher."""

import json
import os
import shutil
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simrl"))

from controlled_episode import ControlledEpisode, intervenes, intervention_rate, load_profile, task_controls
from realenv_rl.appworld_sim import simulator_config
from realenv_rl.paths import APPWORLD_DATA as DATA
from realenv_rl.paths import APPWORLD_PYTHON
from realenv_rl.rollout import Worker, prepare_root

HERE = Path(__file__).resolve().parent
TASK = "82e2fac_1"
COMPLETE = "supervisor__complete_task"


class StubSimulator(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = json.loads(body["messages"][-1]["content"])
        self.server.prompts.append(prompt)
        tool = prompt.get("controllable_simulation_instructions", prompt)["action"]["name"]
        response = self.server.responses.get(tool, {"message": "private intermediate result"})
        turn = {"response": response, "changes": self.server.changes.get(tool, {})}
        reply = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(turn)}}]}
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(reply).encode())

    def log_message(self, *_):
        pass


class ControlScheduleTest(unittest.TestCase):
    def test_default_schedule_and_one_fault(self):
        defaults = load_profile(HERE / "controls.json")["default"]
        self.assertEqual(len(defaults["turns"]), 1)
        schedule = defaults["intervention"]
        for step, rate in [(1, 0), (20, 0), (25, 0.05), (30, 0.1), (40, 0.2), (50, 0.2)]:
            self.assertAlmostEqual(intervention_rate(schedule, step), rate)
        share = sum(intervenes(f"task_{i}", 50, schedule) for i in range(4000)) / 4000
        self.assertAlmostEqual(share, 0.2, delta=0.03)

    def test_default_profile_rejects_only_third_call_across_group(self):
        profile = load_profile(HERE / "controls.json")
        schedule = profile["default"]["intervention"]
        step = next(i for i in range(40, 140) if intervenes(TASK, i, schedule))
        task = SimpleNamespace(app_descriptions={}, datetime=SimpleNamespace(isoformat=lambda: ""))
        world = SimpleNamespace(task_id=TASK, task=task)
        with patch.dict(os.environ, APPWORLD_ROOT=str(HERE)), patch("realenv_rl.appworld_sim.contracts"):
            for current, expected in [(20, []), (step, [3]), (step, [3])]:
                sim = ControlledEpisode(world, {COMPLETE: {}}, simulator_config(), profile, step=current)
                self.assertEqual(sim.reward_source, "sim_state")
                failures = [i for i in range(1, 6) if "error" in sim.call("list_apis", {"app": "supervisor"})]
                self.assertEqual(failures, expected)

    def test_profile_rate_validation_and_legacy_default(self):
        profile = load_profile(HERE / "controls.json")
        schedule = {"start_step": 0, "full_step": 10}
        self.assertEqual(intervention_rate(schedule, 10), 1)
        self.assertEqual(intervention_rate({**schedule, "max_rate": 0}, 50), 0)
        for invalid in (-0.1, 1.1, True, "0.2", None):
            override = {"intervention": {**schedule, "max_rate": invalid}}
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "max_rate"):
                task_controls({**profile, "tasks": {TASK: override}}, TASK, {COMPLETE: {}})


@unittest.skipUnless(
    __name__ == "__main__" or (APPWORLD_PYTHON.is_file() and DATA.is_dir()),
    "requires the AppWorld runtime (examples/simrl/appworld/setup.sh)",
)
class ControlledSimRLTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.directory = directory
        server = HTTPServer(("127.0.0.1", 0), StubSimulator)
        server.prompts = []
        cls.prompts = server.prompts
        server.responses = {}
        cls.responses = server.responses
        server.changes = {}
        cls.changes = server.changes
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        cls.addClassCleanup(server.server_close)
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(server.shutdown)
        cls.simulation = simulator_config(url=f"http://127.0.0.1:{server.server_port}/v1", reward_source="replay")
        cls.answer = json.loads((DATA / "tasks" / TASK / "ground_truth/answer.json").read_text())
        profile = json.loads((HERE / "controls.json").read_text())
        # Exercise legacy multi-turn profiles and replay gates independently of production defaults.
        profile["default"]["intervention"] = {"start_step": 25, "full_step": 45}
        profile["tasks"][TASK] = {
            "turns": [
                {"turn": 1, "error": "busy"},
                {"turn": 2, "withhold": True},
                {"turn": 3, "response_format": "result_envelope"},
            ],
            "denied_tools": ["supervisor__show_addresses"],
            "unavailable_apps": ["spotify"],
            "final_state": [
                {
                    "app": "supervisor",
                    "table": "tasks",
                    "key": "1",
                    "fields": {"status": "success", "answer": cls.answer},
                }
            ],
        }
        profile_path = directory / "profile.json"
        profile_path.write_text(json.dumps(profile))
        cls.enterClassContext(
            patch.dict(
                os.environ,
                CONTROL_PROFILE=str(profile_path),
                APPWORLD_PYTHON=str(APPWORLD_PYTHON),
                no_proxy="127.0.0.1",
            )
        )
        # SQLite page reads against the shared filesystem can take minutes. Copy the
        # 131 MiB base DBs sequentially once, plus only the task exercised by this test.
        data = directory / "data"
        shutil.copytree(DATA / "base_dbs", data / "base_dbs")
        for task_id in (TASK, "c901732_1", "c901732_2", "771d8fc_3"):
            shutil.copytree(DATA / "tasks" / task_id, data / "tasks" / task_id)
        for path in DATA.iterdir():
            if path.name not in {"base_dbs", "tasks"}:
                (data / path.name).symlink_to(path)
        root = prepare_root(directory, data, "test")
        cls.root = root
        cls.worker = cls.enterClassContext(Worker(HERE / "worker.sh", root, directory, "test", 300))

    def start(self, simulated=True, global_step=45, task_id=TASK, reward_source="replay"):
        self.prompts.clear()
        self.responses.clear()
        self.changes.clear()
        simulation = {**self.simulation, "reward_source": reward_source}
        settings = {"simulation": simulation, "global_step": global_step} if simulated else {}
        context = self.worker.request("start", task_id=task_id, seed=42, experiment=self._testMethodName, **settings)
        self.assertEqual(set(context), {"instruction", "apps", "supervisor"})

    def call(self, tool, **arguments):
        return self.worker.request("call", tool=tool, arguments=arguments)

    def test_controlled_observations_and_replay(self):
        self.start()
        self.assertIn("error", self.call(COMPLETE, answer="rejected"))
        self.assertEqual(self.call(COMPLETE, answer=self.answer), {"status": "result_withheld"})
        self.assertIn("apis", self.call("list_apis", app="supervisor")["result"])
        self.assertIn("error", self.call("supervisor__show_addresses"))
        self.assertIn("error", self.call("spotify__show_profile"))
        self.assertEqual(len(self.prompts), 1)
        prompt = self.prompts[0]
        self.assertEqual(set(prompt), {"initial_state", "environment_summary", "controllable_simulation_instructions"})
        tool_schemas = prompt["initial_state"]["tool_schemas"]
        self.assertEqual(set(tool_schemas), {COMPLETE})
        self.assertIn("parameters", tool_schemas[COMPLETE])
        self.assertIn("supervisor", prompt["environment_summary"]["database_row_counts"])
        instruction = prompt["controllable_simulation_instructions"]
        self.assertEqual(instruction["turn"], 2)
        self.assertTrue(instruction["required_environment_state"]["appworld_requirements"])
        self.assertTrue(self.worker.request("score")["success"])

    def test_rejected_write_never_reaches_replay(self):
        self.start()
        self.call(COMPLETE, answer=self.answer)
        score = self.worker.request("score")
        self.assertEqual(score["goal_fraction"], 0)
        self.assertFalse(score["success"])
        self.assertFalse(self.prompts)

    def test_final_tool_gates_official_success(self):
        self.start()
        self.call("list_apis", app="supervisor")
        self.call(COMPLETE, answer=self.answer)
        self.assertIn("result", self.call("supervisor__show_profile"))
        score = self.worker.request("score")
        self.assertEqual(score["goal_fraction"], 1)
        self.assertFalse(score["success"])

    def test_native_row_check_gates_official_success(self):
        self.start()
        self.call("list_apis", app="supervisor")
        # The official answer comparison folds case. The custom row predicate requires an exact value.
        self.call(COMPLETE, answer=self.answer.lower())
        score = self.worker.request("score")
        self.assertEqual(score["goal_fraction"], 1)
        self.assertFalse(score["success"])

    def test_native_validation(self):
        self.start(simulated=False)
        self.assertIn("message", self.call(COMPLETE, answer=self.answer))
        self.call("supervisor__show_profile")
        self.assertTrue(self.worker.request("score")["success"])
        self.assertFalse(self.prompts)

    def test_rejects_ambiguous_turns(self):
        profile = load_profile(HERE / "controls.json")
        overrides = {"turns": [{"turn": 1, "withhold": True}, {"turn": 1, "error": "busy"}]}
        with self.assertRaisesRegex(ValueError, "unique positive"):
            task_controls({**profile, "tasks": {TASK: overrides}}, TASK, {COMPLETE: {}})

    def test_early_steps_train_without_interventions(self):
        self.start(global_step=1)
        self.call("list_apis", app="supervisor")
        self.assertNotIn("error", self.call("supervisor__show_addresses"))
        self.assertIn("message", self.call(COMPLETE, answer=self.answer))
        score = self.worker.request("score")
        self.assertFalse(score["intervened"])
        self.assertTrue(score["success"])

    def test_sim_state_scores_predicted_changes_without_replay_gates(self):
        self.start(global_step=1, reward_source="sim_state")
        self.call(COMPLETE, answer=self.answer)
        # The native action would succeed, but the simulated state is unchanged.
        score = self.worker.request("score")
        self.assertEqual(score["reward_source"], "sim_state")
        self.assertFalse(score["success"])
        self.assertNotIn("controllable_simulation_instructions", self.prompts[0])

        self.start(reward_source="sim_state")
        self.call("list_apis", app="supervisor")
        self.changes[COMPLETE] = {"tasks": {"1": {"status": "success", "answer": self.answer}}}
        self.assertEqual(self.call(COMPLETE, answer=self.answer), {"status": "result_withheld"})
        self.call("supervisor__show_profile")
        controls = self.prompts[0]["controllable_simulation_instructions"]
        self.assertNotIn("required_environment_state", controls)
        self.assertNotIn("required_last_api", controls)
        score = self.worker.request("score")
        self.assertTrue(score["control_applied"])
        self.assertTrue(score["success"])
        records = [
            json.loads(line.removeprefix("controlled_rollout "))
            for line in self.worker.log.read_text().splitlines()
            if line.startswith("controlled_rollout ")
        ]
        clean, controlled = records[-2:]
        self.assertFalse(clean["intervened"])
        self.assertFalse(clean["control_applied"])
        self.assertEqual(controlled["step"], 45)
        self.assertTrue(controlled["intervened"])
        self.assertFalse(controlled["gate_rejected"])

    def test_row_check_existence_forms(self):
        # The worker reads CONTROL_PROFILE at launch, so each profile needs its own worker.
        check = {"app": "supervisor", "table": "tasks", "key": "1"}
        for i, (fields, expected) in enumerate(((None, False), ({}, True), ({"status": "fail"}, False))):
            profile = json.loads((HERE / "controls.json").read_text())
            profile["tasks"][TASK] = {"final_state": [{**check, "fields": fields}]}
            path = self.directory / f"profile_{i}.json"
            path.write_text(json.dumps(profile))
            with patch.dict(os.environ, CONTROL_PROFILE=str(path)):
                with Worker(HERE / "worker.sh", self.root, self.directory, f"test-{i}", 300) as worker:
                    worker.request(
                        "start", task_id=TASK, seed=42, experiment=self._testMethodName, simulation=self.simulation
                    )
                    worker.request("call", tool=COMPLETE, arguments={"answer": self.answer})
                    self.assertEqual(worker.request("score")["success"], expected, fields)

    def test_rejects_inverted_intervention_schedule(self):
        profile = load_profile(HERE / "controls.json")
        overrides = {"intervention": {"start_step": 10, "full_step": 10}}
        with self.assertRaisesRegex(ValueError, "start_step < full_step"):
            task_controls({**profile, "tasks": {TASK: overrides}}, TASK, {COMPLETE: {}})

    def test_album_search_withheld_once_and_song_facts(self):
        self.start(task_id="c901732_1")
        self.call("list_apis", app="spotify")
        search = "spotify__search_albums"
        query = "Echo Chamber Chronicles"
        self.responses[search] = [{"title": query, "song_ids": [2]}]
        self.assertEqual(self.call(search, query=query), {"status": "result_withheld"})
        self.assertEqual(self.call(search, query=query), self.responses[search])
        self.assertEqual(len(self.prompts), 2)
        control = self.prompts[-1]["controllable_simulation_instructions"]
        self.assertEqual(control["current_tool_control"]["controller_delivery"], "native")
        self.assertIn("own song_ids", control["current_tool_control"]["instruction"])
        self.assertIn("least-played", control["required_environment_state"]["task_condition"])
        albums = self.prompts[-1]["environment_summary"]["catalog_reference"]["exact_title_album_members"]
        self.assertTrue(any(2 in ids for ids in albums.values()))
        self.call("spotify__show_song", song_id=2)
        song = self.prompts[-1]["environment_summary"]["catalog_reference"]["requested_song"]
        self.assertEqual((song["song_id"], song["play_count"]), (2, 205))
        self.call(COMPLETE, status="success")
        self.assertFalse(self.worker.request("score")["success"])

    def test_playlist_order_across_views_and_retries(self):
        self.start(task_id="c901732_2")
        search, detail = "spotify__search_playlists", "spotify__show_playlist"
        ids = list(range(1, 12))
        self.responses[search] = [
            {"playlist_id": 3, "title": "A", "song_ids": ids},
            {"playlist_id": 4, "title": "B", "song_ids": []},
        ]
        self.responses[detail] = {"playlist_id": 3, "songs": [{"id": i, "title": str(i)} for i in reversed(ids)]}
        ordered = self.call(search)
        self.assertEqual([row["title"] for row in ordered], ["A", "B"])
        self.assertCountEqual(ordered[0]["song_ids"], ids)
        self.assertNotEqual(ordered[0]["song_ids"], ids)
        self.assertEqual(self.call(search), ordered)
        rows = self.call(detail, playlist_id=3)["songs"]
        self.assertEqual([row["id"] for row in rows], ordered[0]["song_ids"])
        self.assertEqual([row["title"] for row in rows], list(map(str, ordered[0]["song_ids"])))
        self.call("spotify__show_song", song_id=180)
        self.assertEqual(
            self.prompts[-1]["environment_summary"]["catalog_reference"]["requested_song"]["play_count"], 851
        )
        self.start(task_id="c901732_2", global_step=1)
        self.responses[search] = [{"playlist_id": 3, "song_ids": ids}]
        self.assertEqual(self.call(search), self.responses[search])
        self.assertNotIn("current_tool_control", self.prompts[-1]["controllable_simulation_instructions"])

    def test_voice_query_error_and_retry(self):
        self.start(task_id="771d8fc_3")
        self.call("list_apis", app="phone")
        voice = "phone__search_voice_messages"
        self.assertIn("Invalid arguments", self.call(voice)["error"])
        self.call("phone__search_text_messages", access_token="example")
        self.assertEqual(len(self.prompts), 1)
        self.assertIn("temporarily unavailable", self.call(voice, access_token="example")["error"])
        self.assertEqual(len(self.prompts), 1)
        self.responses[voice] = [{"voice_message_id": 7}]
        self.assertEqual(self.call(voice, access_token="example"), self.responses[voice])
        summary = self.prompts[-1]["environment_summary"]
        self.assertEqual(
            [row["tool"] for row in summary["transition_context"]["recent_simulated_calls"]],
            ["phone__search_text_messages"],
        )
        control = self.prompts[-1]["controllable_simulation_instructions"]
        self.assertIn("user_voice_messages", control["current_tool_control"]["instruction"])
        self.assertEqual(control["required_last_api"], COMPLETE)
        self.start(simulated=False, task_id="771d8fc_3")
        self.assertNotIn("temporarily unavailable", str(self.call(voice, access_token="example")))
        self.assertFalse(self.prompts)

    def test_playlist_choice_scored_by_native_replay(self):
        task_id = "c901732_2"
        self.start(simulated=False, task_id=task_id)
        email = self.call("supervisor__show_profile")["email"]
        accounts = self.call("supervisor__show_account_passwords")
        password = next(row["password"] for row in accounts if row["account_name"] == "spotify")
        # Both choices belong to the playlist. Only the most-played member satisfies the native task.
        for song_id, expected in ((42, False), (180, True)):
            with self.subTest(song_id=song_id):
                self.start(task_id=task_id)
                token = "simulated-spotify-session"
                self.responses["spotify__login"] = {"access_token": token}
                self.call("spotify__login", username=email, password=password)
                self.call("spotify__play_music", access_token=token, song_id=song_id)
                self.call(COMPLETE, status="success")
                self.assertEqual(self.worker.request("score")["success"], expected)


if __name__ == "__main__":
    unittest.main()
