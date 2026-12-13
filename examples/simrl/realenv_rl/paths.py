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

"""Default locations for the recipe and its separately installed runtimes."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APPWORLD_DIR = ROOT / "appworld"
APPWORLD_RUNTIME = Path(
    os.environ.get(
        "APPWORLD_RUNTIME",
        Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "verl/appworld-42b5bcf",
    )
)
APPWORLD_PYTHON = Path(os.environ.get("APPWORLD_PYTHON", APPWORLD_RUNTIME / ".venv/bin/python"))
APPWORLD_DATA = Path(os.environ.get("APPWORLD_DATA", APPWORLD_RUNTIME / "upstream/data"))
MODEL = Path(os.environ.get("MODEL_PATH", ROOT.parents[2] / "Qwen3.5-9B"))
_existing_data = ROOT.parents[2] / "verl-data/appworld_all"
DATA_DIR = Path(os.environ.get("DATA_DIR", _existing_data if _existing_data.is_dir() else APPWORLD_RUNTIME / "parquet"))
