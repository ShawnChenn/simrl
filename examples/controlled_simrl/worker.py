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

"""AppWorld JSON-lines worker for the controlled DAPO agent loop."""

import contextlib
import json
import os
import sys
import traceback

from controlled_episode import ControlledEpisode, load_profile
from interventions import start_session
from realenv_rl.aw_worker import Environment


class ControlledEnvironment(Environment):
    def start(self, task_id, experiment, seed, load_ground_truth=True, simulation=None, global_step=0):
        context = super().start(task_id, experiment, seed, load_ground_truth=load_ground_truth)
        # The upstream agent loop omits simulation for all pass@1 rows, including train-split rows.
        if simulation is not None:
            profile = load_profile(os.environ["CONTROL_PROFILE"])
            self.global_step = global_step
            self.simulation = ControlledEpisode(self.world, self.tools, simulation, profile, step=global_step)
            if self.simulation.kind == "initial_state":
                start_session(self.simulation, context, self.native_call)
        return context

    def score(self):
        score = super().score()
        if self.simulation is not None:
            evaluator_success = score["success"]
            if self.simulation.reward_source == "replay":
                score["success"] = evaluator_success and self.simulation.meets_terminal_controls()
            score["intervened"] = self.simulation.intervened
            score["control_kind"] = self.simulation.kind
            score["control_applied"] = bool(self.simulation.control_history)
            # Include groups that DAPO will discard. Keep stdout reserved for the RPC.
            stats = {
                "step": self.global_step,
                "control_tools": [event["tool"] for event in self.simulation.control_history],
                "task_id": self.world.task_id,
                "tool_calls": self.simulation.turn,
                "gate_rejected": evaluator_success and not score["success"],
                **score,
            }
            print("controlled_rollout", json.dumps(stats), file=sys.stderr, flush=True)
        return score


def main():
    # stdout is reserved for one RPC response per line, including during AppWorld startup.
    output = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        env = ControlledEnvironment()
        methods = {"start": env.start, "call": env.call, "score": env.score, "close": env.close}
        try:
            for line in sys.stdin:
                try:
                    request = json.loads(line)
                    reply = {"result": methods[request["method"]](**request.get("kwargs", {}))}
                except Exception as exc:
                    traceback.print_exc()
                    reply = {"error": f"{type(exc).__name__}: {exc}"}
                print(json.dumps(reply, default=str), file=output, flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
