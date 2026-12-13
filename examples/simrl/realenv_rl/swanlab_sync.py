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

"""Upload a finished or in-flight run's metrics.jsonl to SwanLab."""

import argparse
import json
import time
from pathlib import Path

from .tracking import Tracker


def rows(metrics):
    for line in metrics.read_text().splitlines():
        if line.strip():
            yield json.loads(line)


def send(tracker, row, index):
    # Training rows carry a rollout group; evaluation rows carry a single task.
    if "episodes" in row:
        tracker.step(row)
    else:
        tracker.evaluation(index, row)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True, help="Run directory holding metrics.jsonl")
    cli.add_argument("--swanlab-project", default="lwm-realenv-gspo")
    cli.add_argument("--swanlab-name", help="Experiment name; defaults to the run directory name")
    cli.add_argument("--swanlab-mode", default="online", choices=["online", "local", "offline", "disabled"])
    cli.add_argument(
        "--follow", action="store_true", help="Keep watching metrics.jsonl while the run is still appending to it"
    )
    cli.add_argument("--poll", type=float, default=60.0, help="Seconds between checks with --follow")
    cli.add_argument(
        "--idle-exit",
        type=float,
        default=0.0,
        help="Stop following after this many seconds without a new row (0 waits forever)",
    )
    args = cli.parse_args()
    args.output = args.output.resolve(strict=True)
    args.swanlab = True
    metrics = args.output / "metrics.jsonl"
    if not metrics.is_file():
        cli.error(f"No metrics.jsonl under {args.output}")
    config = args.output / "config.json"
    tracker = Tracker(args, json.loads(config.read_text()) if config.is_file() else None)
    sent = 0
    idle = 0.0
    try:
        while True:
            current = list(rows(metrics))
            for index, row in enumerate(current[sent:], start=sent):
                send(tracker, row, index)
            if len(current) > sent:
                print(f"Uploaded rows {sent} to {len(current) - 1}", flush=True)
                sent, idle = len(current), 0.0
            if not args.follow:
                break
            if args.idle_exit and idle >= args.idle_exit:
                print(f"No new rows for {idle:.0f}s; stopping", flush=True)
                break
            time.sleep(args.poll)
            idle += args.poll
    finally:
        tracker.close()
    print(f"Done: {sent} rows", flush=True)


if __name__ == "__main__":
    main()
