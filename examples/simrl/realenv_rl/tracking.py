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

"""Optional SwanLab mirror of the metrics each run already writes to metrics.jsonl."""

import statistics

ENDS = ("finish", "turn_limit", "generation_limit", "context_limit")


def _episode_scalars(episodes):
    rewards = [entry["reward"] for entry in episodes]
    turns = [entry["turns"] for entry in episodes]
    row = {
        "reward/mean": statistics.fmean(rewards),
        "reward/max": max(rewards),
        "reward/min": min(rewards),
        # Zero dispersion is what makes GSPO skip the optimizer, so track it directly.
        "reward/std": statistics.pstdev(rewards),
        "success_rate": statistics.fmean(float(entry["success"]) for entry in episodes),
        "goal_fraction/mean": statistics.fmean(entry["goal_fraction"] for entry in episodes),
        "turns/mean": statistics.fmean(turns),
        "turns/max": max(turns),
        "gen_tokens/mean": statistics.fmean(entry["tokens"] for entry in episodes),
    }
    for end in ENDS:
        row[f"end/{end}"] = sum(entry["end"] == end for entry in episodes) / len(episodes)
    return row


def _epoch_scalars(epochs):
    if not epochs:
        # No update happened: every episode in the group earned the same reward.
        return {"updated": 0.0}
    return {
        "updated": 1.0,
        "loss": statistics.fmean(epoch["loss"] for epoch in epochs),
        "ratio/min": min(epoch["min_ratio"] for epoch in epochs),
        "ratio/max": max(epoch["max_ratio"] for epoch in epochs),
    }


class Tracker:
    """A no-op unless --swanlab is passed. Only rank 0 builds a live one."""

    def __init__(self, args, config=None, enabled=True):
        self.run = None
        self.broken = False
        if not (enabled and args.swanlab):
            return
        import swanlab

        self.swanlab = swanlab
        self.run = swanlab.init(
            project=args.swanlab_project,
            name=args.swanlab_name or args.output.name,
            config=config,
            mode=args.swanlab_mode,
            # A cloud outage must not end a run that costs hours of GPU time.
            on_online_error="offline",
            log_dir=str(args.output / "swanlab"),
        )

    def _send(self, data, step):
        if self.run is None or self.broken:
            return
        try:
            self.swanlab.log(data, step=step)
        except Exception as exc:
            # metrics.jsonl remains the source of truth, so keep training.
            self.broken = True
            print(f"SwanLab logging disabled after an error: {exc}", flush=True)

    def step(self, row):
        data = {"updates": row["updates"], **_episode_scalars(row["episodes"]), **_epoch_scalars(row["epochs"])}
        self._send(data, row["step"])

    def evaluation(self, index, row):
        self._send(
            {
                "eval/success": float(row["success"]),
                "eval/goal_fraction": row["goal_fraction"],
                "eval/turns": row["turns"],
            },
            index,
        )

    def summary(self, data):
        self._send(data, None)

    def close(self, state="success"):
        if self.run is not None:
            self.swanlab.finish(state=state)
            self.run = None
