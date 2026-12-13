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

"""Pool of real AppWorld worker processes shared by the agent loops of one Ray actor.

verl instantiates one agent loop per trajectory and runs many of them concurrently inside a
single AgentLoopWorker process, while an AppWorld worker holds exactly one live episode. The
pool bridges the two: a trajectory borrows a worker for the length of its episode and returns
it, so process startup (importing appworld, opening the task databases) is paid once per slot
instead of once per episode.
"""

import asyncio
import itertools
import os
import sys
import threading
import uuid
from pathlib import Path

# The driver puts the SimRL recipe directory on sys.path; reuse the rollout protocol that the
# hand-written GSPO trainer already validates against the official evaluator.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from realenv_rl.rollout import Worker, prepare_root  # noqa: E402

# A trajectory waiting for an idle worker is normal: many rollouts share few env slots, so a
# queue can legitimately be minutes long. Only a worker that is never returned should time out.
# Six times the single-call timeout covers normal queueing while still bounding a true deadlock.
QUEUE_TIMEOUT_FACTOR = 6


class AppWorldPool:
    """Fixed-size pool of AppWorld workers, created on demand."""

    def __init__(self, python: Path, data: Path, root: Path, size: int, timeout: float, lwm_max_inflight=None):
        self.python, self.data, self.root = Path(python), Path(data), Path(root)
        self.size, self.timeout = int(size), float(timeout)
        limit = self.size if lwm_max_inflight is None else int(lwm_max_inflight)
        if min(self.size, limit) < 1:
            raise ValueError("AppWorld pool size and LWM concurrency must be positive")
        self.lwm_slots = asyncio.Semaphore(limit)
        self._next_index = itertools.count()
        # Each free slot contains a reusable worker or permission to spawn one.
        self._idle = asyncio.LifoQueue(maxsize=self.size)
        for _ in range(self.size):
            self._idle.put_nowait(None)

    async def acquire(self) -> Worker:
        """Borrow a slot and spawn only when it has no live worker."""
        worker = await asyncio.wait_for(self._idle.get(), timeout=self.timeout * QUEUE_TIMEOUT_FACTOR)
        if worker is not None:
            return worker

        spawn = asyncio.get_running_loop().run_in_executor(None, self._spawn, next(self._next_index))
        try:
            return await asyncio.wait_for(asyncio.shield(spawn), timeout=self.timeout)
        except (asyncio.CancelledError, asyncio.TimeoutError):
            # Cancelling the wait cannot stop the spawn thread. Recover its result for the next borrower.
            spawn.add_done_callback(self._recover_spawn)
            raise
        except Exception:
            self._idle.put_nowait(None)
            raise

    def _recover_spawn(self, spawn):
        try:
            worker = spawn.result()
        except (Exception, asyncio.CancelledError):
            worker = None
        self._idle.put_nowait(worker)

    def _spawn(self, index: int) -> Worker:
        self.root.mkdir(parents=True, exist_ok=True)
        rank = f"{os.getpid()}-{index}"
        root = prepare_root(self.root, self.data, rank)
        return Worker(self.python, root, self.root, rank, self.timeout)

    def release(self, worker: Worker) -> None:
        self._idle.put_nowait(worker)

    async def discard(self, worker: Worker) -> None:
        """Drop a worker whose episode failed, so a later trajectory gets a fresh process."""
        try:
            await asyncio.to_thread(worker.__exit__, None, None, None)
        except Exception:
            pass
        finally:
            self._idle.put_nowait(None)


_pools: dict[tuple, AppWorldPool] = {}
_pools_lock = threading.Lock()


def get_pool(python, data, root, size, timeout, lwm_max_inflight=None) -> AppWorldPool:
    """Return this process's pool for the given settings, creating it once.

    Keyed by settings rather than kept as a single global so a process that is handed a
    different AppWorld installation or run directory does not silently reuse the wrong one.
    """
    key = (str(python), str(data), str(root), int(size), float(timeout), lwm_max_inflight)
    with _pools_lock:
        pool = _pools.get(key)
        if pool is None:
            pool = AppWorldPool(python, data, root, size, timeout, lwm_max_inflight)
            _pools[key] = pool
        return pool


def episode_name(task_id: str) -> str:
    """Unique AppWorld experiment name, so retries never collide on disk."""
    return f"verl/{task_id}/{uuid.uuid4().hex}"
