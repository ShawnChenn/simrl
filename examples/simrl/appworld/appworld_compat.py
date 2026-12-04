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
