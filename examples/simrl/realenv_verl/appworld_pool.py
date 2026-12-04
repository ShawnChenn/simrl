"""Pool of real AppWorld worker processes shared by the agent loops of one Ray actor.

verl instantiates one agent loop per trajectory and runs many of them concurrently inside a
single AgentLoopWorker process, while an AppWorld worker holds exactly one live episode. The
pool bridges the two: a trajectory borrows a worker for the length of its episode and returns
it, so process startup (importing appworld, opening the task databases) is paid once per slot
instead of once per episode.
"""

import asyncio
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

    def __init__(self, python: Path, data: Path, root: Path, size: int, timeout: float):
        self.python, self.data, self.root = Path(python), Path(data), Path(root)
        self.size, self.timeout = int(size), float(timeout)
        self._idle: asyncio.Queue = asyncio.Queue()
        self._created = 0
        self._lock = asyncio.Lock()

    async def acquire(self) -> Worker:
        """Borrow an idle worker, spawning one while the pool is below its size.

        Both waits are bounded, and spawning happens outside the lock: a slow spawn (the child
        imports appworld from a network filesystem) must not hold the lock, or one wedged spawn
        blocks every other trajectory in this actor forever.
        """
        async with self._lock:
            spawn_index = None
            if self._idle.empty() and self._created < self.size:
                spawn_index = self._created
                self._created += 1

        if spawn_index is not None:
            try:
                return await asyncio.wait_for(
                    asyncio.to_thread(self._spawn, spawn_index), timeout=self.timeout
                )
            except BaseException:
                async with self._lock:
                    self._created -= 1
                raise
        return await asyncio.wait_for(self._idle.get(), timeout=self.timeout * QUEUE_TIMEOUT_FACTOR)

    def _spawn(self, index: int) -> Worker:
        self.root.mkdir(parents=True, exist_ok=True)
        rank = f"{os.getpid()}-{index}"
        root = prepare_root(self.root, self.data, rank)
        return Worker(self.python, root, self.root, rank, self.timeout)

    def release(self, worker: Worker) -> None:
        self._idle.put_nowait(worker)

    def discard(self, worker: Worker) -> None:
        """Drop a worker whose episode failed, so a later trajectory gets a fresh process."""
        try:
            worker.__exit__(None, None, None)
        except Exception:
            pass
        self._created -= 1


_pools: dict[tuple, AppWorldPool] = {}
_pools_lock = threading.Lock()


def get_pool(python, data, root, size, timeout) -> AppWorldPool:
    """Return this process's pool for the given settings, creating it once.

    Keyed by settings rather than kept as a single global so a process that is handed a
    different AppWorld installation or run directory does not silently reuse the wrong one.
    """
    key = (str(python), str(data), str(root), int(size), float(timeout))
    with _pools_lock:
        pool = _pools.get(key)
        if pool is None:
            pool = AppWorldPool(python, data, root, size, timeout)
            _pools[key] = pool
        return pool


def episode_name(task_id: str) -> str:
    """Unique AppWorld experiment name, so retries never collide on disk."""
    return f"verl/{task_id}/{uuid.uuid4().hex}"
