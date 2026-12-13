"""AppWorld JSON-lines worker for the controlled DAPO agent loop."""

import contextlib
import json
import os
import sys
import traceback

from realenv_rl.aw_worker import Environment

from controlled_episode import ControlledEpisode, load_profile


class ControlledEnvironment(Environment):
    def start(self, task_id, experiment, seed, load_ground_truth=True, simulation=None, global_step=0):
        context = super().start(task_id, experiment, seed, load_ground_truth=load_ground_truth)
        # The upstream agent loop omits simulation for all pass@1 rows, including train-split rows.
        if simulation is not None:
            profile = load_profile(os.environ["CONTROL_PROFILE"])
            self.global_step = global_step
            self.simulation = ControlledEpisode(self.world, self.tools, simulation, profile, step=global_step)
        return context

    def score(self):
        score = super().score()
        if self.simulation is not None:
            evaluator_success = score["success"]
            if self.simulation.reward_source == "replay":
                score["success"] = evaluator_success and self.simulation.meets_terminal_controls()
            score["intervened"] = self.simulation.intervened
            score["control_applied"] = bool(self.simulation.control_history)
            # Include groups that DAPO will discard. Keep stdout reserved for the RPC.
            stats = {
                "step": self.global_step, "task_id": self.world.task_id, "tool_calls": self.simulation.turn,
                "gate_rejected": evaluator_success and not score["success"], **score,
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
