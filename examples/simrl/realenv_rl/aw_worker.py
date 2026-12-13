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

"""Subprocess entry point for the pinned local AppWorld installation."""

import contextlib
import json
import sys
import traceback

from .appworld_tools import local_observation


class Environment:
    def __init__(self):
        # The parent adds the recipe appworld directory to the worker's Python path.
        import appworld_compat  # noqa: F401
        from appworld import AppWorld
        from appworld.task import load_task_ids

        self.AppWorld = AppWorld
        self.load_task_ids = load_task_ids
        self.world = None
        self.simulation = None

    def tasks(self, split, difficulty=None):
        return self.load_task_ids(split, difficulty=difficulty)

    def start(self, task_id, experiment, seed, load_ground_truth=True, simulation=None):
        self.close()
        self.world = self.AppWorld(
            task_id=task_id,
            experiment_name=experiment,
            random_seed=seed,
            ground_truth_mode="minimal",
            raise_on_failure=False,
            load_ground_truth=load_ground_truth,
            show_api_response_schemas=False,
        )
        task = self.world.task
        self.tools = {
            doc["function"]["name"]: doc["function"]
            for doc in task.api_docs.function_calling()
            if not doc["function"]["name"].startswith(("admin__", "api_docs__"))
        }
        if simulation is not None:
            from .appworld_sim import SimulatedEpisode

            self.simulation = SimulatedEpisode(self.world, self.tools, simulation)
        return {
            "instruction": task.instruction,
            "apps": {
                app: description
                for app, description in task.app_descriptions.items()
                if app not in {"admin", "api_docs"}
            },
            "supervisor": task.supervisor,
        }

    def call(self, tool, arguments):
        if self.simulation is not None:
            return self.simulation.call(tool, arguments)
        return self.native_call(tool, arguments)

    def native_call(self, tool, arguments):
        if self.world is None:
            raise RuntimeError("No AppWorld episode is active")
        local = local_observation(self.tools, tool, arguments)
        if local is not None:
            return local
        app, api = tool.split("__", 1)
        try:
            return self.world.requester.request(app, api, **arguments)
        except (TypeError, ValueError) as exc:
            return {"error": str(exc)}
        except Exception as exc:
            # This specific requester error is a model input error, not an environment crash.
            if str(exc).startswith("Invalid value for path parameter "):
                return {"error": str(exc)}
            raise

    def capture_simple_note(self, task_id, experiment, seed, max_notes):
        from appworld.apps.simple_note.models import User

        context = self.start(task_id, experiment, seed, load_ground_truth=False)
        try:
            profile = self.world.requester.request("supervisor", "show_profile")
            passwords = self.world.requester.request("supervisor", "show_account_passwords")
            # These are virtual AppWorld accounts. Scope credentials to the grounded app.
            passwords = [entry for entry in passwords if entry["account_name"] == "simple_note"]
            user = User.find_one(email=profile["email"])
            if user is None or not passwords:
                raise ValueError("No Simple Note account for the task's supervisor")
            notes = user.notes
            if len(notes) > max_notes:
                raise ValueError(f"Initial state has {len(notes)} notes, limit is {max_notes}")
            return {
                "context": context,
                "tools": self.tools,
                "initial_state": {
                    "task_time": self.world.task.datetime.isoformat(),
                    "supervisor": {
                        "show_profile": profile,
                        "show_active_task": self.world.requester.request("supervisor", "show_active_task"),
                        "show_account_passwords": passwords,
                    },
                    "simple_note": {
                        "login_username": profile["email"],
                        "notes": [note.to_dict(humanize=True) for note in sorted(notes, key=lambda n: n.id)],
                    },
                },
            }
        finally:
            self.close()

    def score(self):
        if self.world is None:
            raise RuntimeError("No AppWorld episode is active")
        if self.simulation is not None:
            if self.simulation.reward_source == "replay":
                self.simulation.replay(self.native_call)
            else:
                self.simulation.seal()
        # The evaluator reloads the persisted DBs for this episode.
        self.world.save_state()
        result = self.world.evaluate()
        changed = [test for test in (*result.passes, *result.failures) if test.get("label") == "no_op_fail"]
        passed = sum(test.get("label") == "no_op_fail" for test in result.passes)
        return {
            "success": result.success,
            "passed": result.pass_count,
            "tests": result.num_tests,
            "goal_fraction": passed / len(changed) if changed else 0.0,
            **(
                {
                    "reward_source": self.simulation.reward_source,
                    "lwm_invalid_outputs": self.simulation.invalid_outputs,
                    "lwm_calls": self.simulation.lwm_calls,
                }
                if self.simulation is not None
                else {}
            ),
        }

    def capture_state_transitions(self, **kwargs):
        from .appworld_state import capture_task

        self.close()
        return capture_task(self.AppWorld, **kwargs)

    def close(self):
        self.simulation = None
        if self.world is not None:
            self.world.close()
            self.world = None


def main():
    out = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        environment = Environment()
    commands = ("tasks", "start", "call", "score", "close", "capture_simple_note", "capture_state_transitions")
    methods = {name: getattr(environment, name) for name in commands}
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                with contextlib.redirect_stdout(sys.stderr):
                    result = methods[request["method"]](**request.get("kwargs", {}))
                response = {"result": result}
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                response = {"error": f"{type(exc).__name__}: {exc}"}
            print(json.dumps(response, default=str, ensure_ascii=True), file=out, flush=True)
    finally:
        with contextlib.redirect_stdout(sys.stderr):
            environment.close()


if __name__ == "__main__":
    main()
