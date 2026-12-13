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

import asyncio
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

from .appworld_pool import AppWorldPool


class AppWorldPoolTest(unittest.IsolatedAsyncioTestCase):
    async def test_discard_wakes_waiter_with_distinct_replacement(self):
        pool = AppWorldPool(Path("python"), Path("data"), Path("root"), 2, 1)
        pool._spawn = Mock(side_effect=lambda index: Mock(rank=index, __exit__=Mock()))
        failed = await pool.acquire()
        healthy = await pool.acquire()
        waiting = asyncio.create_task(pool.acquire())
        await asyncio.sleep(0)
        self.assertFalse(waiting.done())
        await pool.discard(failed)
        replacement = await asyncio.wait_for(waiting, 1)
        self.assertEqual([failed.rank, healthy.rank, replacement.rank], [0, 1, 2])
        failed.__exit__.assert_called_once()
        pool.release(healthy)
        self.assertIs(await pool.acquire(), healthy)

    async def test_cancelled_spawn_returns_its_worker_to_the_pool(self):
        pool = AppWorldPool(Path("python"), Path("data"), Path("root"), 1, 2)
        started, finish = threading.Event(), threading.Event()
        worker = Mock()

        def spawn(index):
            started.set()
            if not finish.wait(2):
                raise TimeoutError("spawn never released by test")
            return worker

        pool._spawn = Mock(side_effect=spawn)
        waiting = asyncio.create_task(pool.acquire())
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            waiting.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await waiting
        finally:
            finish.set()
        self.assertIs(await asyncio.wait_for(pool.acquire(), 1), worker)
        pool._spawn.assert_called_once_with(0)
