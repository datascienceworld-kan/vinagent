"""One process-wide lock for Apple MPS work.

Metal aborts the process ("A command encoder is already encoding to this
command buffer") when two threads submit MPS work at once, e.g. an LLM
streaming tokens while TTS synthesizes the first sentence. Every model that
runs on MPS takes this lock around its GPU work. The lock is FIFO, so a
long holder (LLM generation) can hand it over between steps with
``yield_if_waiting`` and get it back after the waiting thread is done.
CUDA and CPU need no lock: ``guard`` returns a no-op context for them.
"""

from __future__ import annotations

import collections
import contextlib
import threading
from typing import Deque, Optional


class FairLock:
    """Re-entrant FIFO lock: waiters acquire in arrival order."""

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._owner: Optional[int] = None
        self._depth = 0
        self._queue: Deque[int] = collections.deque()

    def acquire(self) -> None:
        me = threading.get_ident()
        with self._cond:
            if self._owner == me:
                self._depth += 1
                return
            self._queue.append(me)
            while self._owner is not None or self._queue[0] != me:
                self._cond.wait()
            self._queue.popleft()
            self._owner, self._depth = me, 1

    def release(self) -> None:
        with self._cond:
            if self._owner != threading.get_ident():
                raise RuntimeError("release of a FairLock not owned by this thread")
            self._depth -= 1
            if self._depth == 0:
                self._owner = None
                self._cond.notify_all()

    def has_waiters(self) -> bool:
        with self._cond:
            return bool(self._queue)

    def yield_if_waiting(self) -> None:
        """Owner only: let queued threads run, then take the lock back."""
        if not self.has_waiters():
            return
        with self._cond:
            depth = self._depth
            self._depth = 1
        _synchronize()
        self.release()
        self.acquire()
        with self._cond:
            self._depth = depth

    def __enter__(self) -> "FairLock":
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        _synchronize()
        self.release()


MPS_LOCK = FairLock()


def _mps_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    mps = getattr(torch.backends, "mps", None)
    return bool(mps and mps.is_available())


def _synchronize() -> None:
    """Finish queued MPS work before another thread submits its own."""
    if _mps_available():
        import torch

        torch.mps.synchronize()


def uses_mps(device: Optional[str]) -> bool:
    """True for "mps", and for None/"auto" when the library would pick MPS
    (no CUDA, MPS available)."""
    if device is None or device == "auto":
        try:
            import torch
        except ImportError:
            return False
        return not torch.cuda.is_available() and _mps_available()
    return str(device).split(":")[0] == "mps"


def guard(device: Optional[str]):
    """Context manager: MPS_LOCK on MPS, a no-op elsewhere."""
    return MPS_LOCK if uses_mps(device) else contextlib.nullcontext()
