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

"""Generate reproducible filesystem tasks independently of MCPMark."""

import argparse
import random
from dataclasses import asdict
from pathlib import Path

from .world import Task, dump


def generate(seed, count, split):
    rng = random.Random(seed)
    for i in range(count):
        tag = f"{split}_{seed}_{i:05d}"
        a, b, output = (f"/workspace/{tag}_{suffix}.txt" for suffix in ("source", "notes", "result"))
        first, second = (f"record-{rng.getrandbits(36):09x}" for _ in range(2))
        initial = {a: first, b: second}
        expected = initial.copy()
        if i % 4 == 0:
            instruction = f"Write exactly {first} to {output}, with no newline. Keep all existing files."
            expected[output] = first
        elif i % 4 == 1:
            instruction = f"Copy the exact text of {a} to {output}. Keep all existing files."
            expected[output] = first
        elif i % 4 == 2:
            instruction = f"Rename {a} to {output}. Leave {b} unchanged."
            expected[output] = expected.pop(a)
        else:
            instruction = (
                f"Create {output} containing the exact contents of {a}, then a single newline, "
                f"then the exact contents of {b}. Do not add a trailing newline. Keep both originals."
            )
            expected[output] = first + "\n" + second
        yield Task(tag, instruction, initial, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=["train", "validation"], default="train")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    with args.output.open("x") as out:
        for task in generate(args.seed, args.count, args.split):
            print(dump(asdict(task)), file=out)


if __name__ == "__main__":
    main()
