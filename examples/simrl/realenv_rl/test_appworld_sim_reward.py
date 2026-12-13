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

"""Run with the pinned AppWorld Python and the recipe appworld directory on PYTHONPATH."""

import json
import os
import shutil
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .appworld_sim import simulator_config
from .aw_worker import Environment
from .paths import APPWORLD_DATA as DATA

ANSWER_TASK = "82e2fac_1"
MESSAGE_TASK = "29caf6f_1"


@unittest.skipUnless(find_spec("appworld_compat") and find_spec("appworld"), "requires pinned AppWorld environment")
class AppWorldSimRewardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(TemporaryDirectory()))
        data = root / "data"
        shutil.copytree(DATA / "base_dbs", data / "base_dbs")
        for task in (ANSWER_TASK, MESSAGE_TASK):
            shutil.copytree(DATA / "tasks" / task, data / "tasks" / task)
        for path in DATA.iterdir():
            if path.name not in {"base_dbs", "tasks"}:
                (data / path.name).symlink_to(path)
        cls.enterClassContext(patch.dict(os.environ, APPWORLD_ROOT=str(root), APPWORLD_CACHE=str(root / "cache")))
        cls.worker = Environment()
        cls.addClassCleanup(cls.worker.close)

    def simulated_call(self, tool, arguments, response, changes):
        reply = {
            "finish_reason": "stop",
            "message": {"content": json.dumps({"response": response, "changes": changes})},
        }
        with patch("realenv_rl.appworld_sim.complete_chat", return_value=reply):
            return self.worker.call(tool, arguments)

    def test_identical_action_different_terminal_states_and_replay(self):
        answer = json.loads((DATA / "tasks" / ANSWER_TASK / "ground_truth/answer.json").read_text())
        action = {"answer": answer}
        success_patch = {"tasks": {"1": {"status": "success", "answer": answer}}}
        for label, settings, changes, expected in (
            ("empty", {}, {}, False),
            ("predicted", {}, success_patch, True),
            ("replay", {"reward_source": "replay"}, {}, True),
        ):
            with self.subTest(label=label):
                self.worker.start(ANSWER_TASK, label, 42, simulation=simulator_config(**settings))
                with patch.object(self.worker, "native_call", wraps=self.worker.native_call) as native:
                    response = {"message": "Task completed."}
                    self.assertEqual(
                        self.simulated_call("supervisor__complete_task", action, response, changes), response
                    )
                    score = self.worker.score()
                    self.assertEqual(score["success"], expected)
                    self.assertEqual(score["goal_fraction"], float(expected))
                    self.assertEqual(score["reward_source"], settings.get("reward_source", "sim_state"))
                    self.assertEqual(native.call_count, int(label == "replay"))
                    with self.assertRaises(RuntimeError):
                        self.worker.score()

    def test_official_relational_checks_and_atomic_invalid_write(self):
        self.worker.start(MESSAGE_TASK, "message", 42, simulation=simulator_config())
        sim = self.worker.simulation
        actor = sim.account("phone")
        message_id = str(sim.counters["phone"]["user_text_messages"])
        private = json.loads((DATA / "tasks" / MESSAGE_TASK / "ground_truth/private_data.json").read_text())
        message = {
            "sender_id": actor,
            "receiver_id": private["related_person_phone_user_id"],
            "message": ", ".join(private["director_movie_titles"]),
        }
        sim.sessions["phone", "session"] = self.worker.world.task.supervisor["phone_number"]
        args = {"access_token": "session", "phone_number": "1234567890", "message": "different action text"}
        changes = {"user_text_messages": {message_id: message}}
        response = {"message": "Text message sent."}
        with patch.object(self.worker, "native_call", side_effect=AssertionError("native action during simulation")):
            db = self.worker.world.models["phone"].SQLModel.db
            journal_size = len(db.tracker.changes)
            invalid = {"user_text_messages": {message_id: {**message, "receiver_id": 999999999}}}
            self.assertIn("error", self.simulated_call("phone__send_text_message", args, response, invalid))
            self.assertNotIn(message_id, sim.state["phone"]["user_text_messages"])
            self.assertEqual(len(db.tracker.changes), journal_size)
            self.assertEqual(self.simulated_call("phone__send_text_message", args, response, changes), response)
            # Reject a whole transition even if it changed another table before failing.
            initial_alarm_id = str(sim.counters["phone"]["alarms"])
            alarm = dict(
                time="13:00", label="rolled back", enabled=True, snooze_minutes=5, vibration=True, repeat_days=[]
            )
            mixed = {"alarms": {initial_alarm_id: alarm}, **invalid}
            journal_size = len(db.tracker.changes)
            self.assertIn("error", self.simulated_call("phone__send_text_message", args, response, mixed))
            self.assertNotIn(initial_alarm_id, sim.state["phone"]["alarms"])
            self.assertEqual(len(db.tracker.changes), journal_size)
            self.assertEqual(
                db.connection.execute("SELECT COUNT(*) FROM alarms WHERE id=?", (initial_alarm_id,)).fetchone()[0], 0
            )
            self.simulated_call(
                "supervisor__complete_task",
                {},
                {"message": "Done"},
                {"tasks": {"1": {"status": "success", "answer": None}}},
            )
            score = self.worker.score()
            self.assertEqual(score["lwm_invalid_outputs"], 2)
            self.assertEqual(score["passed"], score["tests"])
            self.assertTrue(score["success"])

    def test_file_patch_is_owner_scoped_and_preserves_other_columns(self):
        self.worker.start(ANSWER_TASK, "scoped-files", 42, simulation=simulator_config())
        sim = self.worker.simulation
        actor = sim.account("file_system")
        db = self.worker.world.models["file_system"].SQLModel.db.connection
        (path,) = db.execute(
            """
            SELECT a.tilde_path FROM files a JOIN files b ON a.tilde_path=b.tilde_path
            WHERE a.user_id=? AND b.user_id!=? LIMIT 1
        """,
            (actor, actor),
        ).fetchone()
        other = db.execute(
            "SELECT * FROM files WHERE tilde_path=? AND user_id!=? ORDER BY id", (path, actor)
        ).fetchall()
        original = db.execute(
            "SELECT id,path,created_at,record_hash FROM files WHERE tilde_path=? AND user_id=?", (path, actor)
        ).fetchone()
        with patch.object(self.worker, "native_call", side_effect=AssertionError("native action during simulation")):
            sim.commit("file_system", {"files": {path: {"content": "edited in simulation"}}})
            updated = db.execute(
                "SELECT id,path,created_at,record_hash FROM files WHERE tilde_path=? AND user_id=?", (path, actor)
            ).fetchone()
            self.assertEqual(original[:3], updated[:3])
            self.assertNotEqual(original[3], updated[3])
            sim.commit("file_system", {"files": {path: None, "~/simrl-test.txt": {"content": "new"}}})
            rows = db.execute(
                "SELECT path,content FROM files WHERE tilde_path='~/simrl-test.txt' AND user_id=?", (actor,)
            ).fetchall()
            self.assertEqual(
                rows,
                [
                    (
                        self.worker.world.models["file_system"].User.by_id(actor).home_directory_path
                        + "simrl-test.txt",
                        "new",
                    )
                ],
            )
            self.assertEqual(
                other,
                db.execute(
                    "SELECT * FROM files WHERE tilde_path=? AND user_id!=? ORDER BY id", (path, actor)
                ).fetchall(),
            )

    def test_remove_playlist_and_its_memberships_in_one_patch(self):
        self.worker.start(ANSWER_TASK, "playlist", 42, simulation=simulator_config())
        sim = self.worker.simulation
        sim.account("spotify")
        memberships = sim.state["spotify"]["playlist_songs"]
        playlist_id = next(iter(memberships)).split("/")[0]
        linked = {key: None for key in memberships if key.split("/")[0] == playlist_id}
        sim.commit("spotify", {"playlists": {playlist_id: None}, "playlist_songs": linked})
        db = self.worker.world.models["spotify"].SQLModel.db.connection
        self.assertEqual(
            db.execute("SELECT COUNT(*) FROM playlist_songs WHERE playlist_id=?", (playlist_id,)).fetchone()[0], 0
        )
        self.assertNotIn(playlist_id, sim.state["spotify"]["playlists"])


if __name__ == "__main__":
    unittest.main()
