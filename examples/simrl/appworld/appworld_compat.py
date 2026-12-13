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

"""Runtime fixes for AppWorld @ 42b5bcf. Import this before creating any AppWorld world.

AppWorld source under dataset/appworld is kept unmodified (same rule as e3_tau2); the
fixes live here instead.

1. Idempotent freeze_time.stop().
   AppWorld.load_state() calls AppWorld.close_all(), which stops every registered
   time freezer but leaves `freeze_time._freezer` set. A later world.close() stops the
   same freezegun freezer again, which corrupts freezegun's global stack: close() raises
   AttributeError and every *subsequent* AppWorld(...) in the process fails with
   "IndexError: pop from empty list". With save_state/load_state branching (C1, RL
   rollouts) this poisons a long-running worker after one episode.
"""

from appworld.common import time as _aw_time

_PATCHED_FLAG = "_lwm_idempotent_stop"


def _idempotent_stop(self) -> None:
    freezer, self._freezer = self._freezer, None
    if freezer is not None:
        freezer.stop()


def apply() -> None:
    cls = _aw_time.freeze_time
    if getattr(cls, _PATCHED_FLAG, False):
        return
    cls.stop = _idempotent_stop
    setattr(cls, _PATCHED_FLAG, True)


apply()
