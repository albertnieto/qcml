# Copyright 2024 Albert Nieto

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run tasks in separate processes, with a time limit for each.

A computation inside this process cannot be stopped, but a process can. Each
worker runs one task at a time, so a task that is too slow is ended by killing
its worker and starting a new one. The workers come from ``loky`` (shipped with
joblib), which also handles functions defined in a script or notebook.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterable, Iterator

from joblib.externals.loky import FIRST_COMPLETED, ProcessPoolExecutor, wait

__all__ = ["run_in_workers"]


def _warm_up() -> None:
    # Importing takes seconds; it must not count against the first task's limit.
    import qcml.models  # noqa: F401


class _Slot:
    def __init__(self, env: dict[str, str]):
        self.env = env
        self.start_worker()

    def start_worker(self) -> None:
        self.executor = ProcessPoolExecutor(max_workers=1, env=self.env)
        self.executor.submit(_warm_up).result()
        self.future = None

    def stop_worker(self) -> None:
        self.executor.shutdown(wait=False, kill_workers=True)


def run_in_workers(
    function: Callable,
    tasks: Iterable[tuple],
    n_workers: int = 1,
    time_limit: float | None = None,
) -> Iterator[tuple]:
    """Call ``function(*args)`` for each ``(key, args)`` in ``tasks``.

    Yields:
        ``(key, result, None)`` as tasks finish, or ``(key, None, message)`` for a
        task that took longer than ``time_limit`` seconds or whose worker died.
    """
    pending = list(tasks)[::-1]
    if not pending:
        return
    n_workers = min(n_workers, len(pending))
    # Share the processors, so that workers do not slow each other down.
    threads = str(max(1, (os.cpu_count() or 1) // n_workers))
    env = {"OMP_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads}
    slots: list[_Slot] = []
    try:
        slots.extend(_Slot(env) for _ in range(n_workers))
        while pending or any(s.future for s in slots):
            for slot in slots:
                if slot.future is None and pending:
                    slot.key, args = pending.pop()
                    slot.future = slot.executor.submit(function, *args)
                    slot.started = time.monotonic()
            busy = [s for s in slots if s.future is not None]
            timeout = None
            if time_limit is not None:
                first = min(s.started for s in busy)
                timeout = max(0.0, first + time_limit - time.monotonic())
            wait([s.future for s in busy], timeout, return_when=FIRST_COMPLETED)
            for slot in busy:
                if slot.future.done():
                    error = slot.future.exception()
                    if error is None:
                        yield slot.key, slot.future.result(), None
                        slot.future = None
                        continue
                    message = f"worker failed: {type(error).__name__}: {error}"
                elif (
                    time_limit is not None
                    and time.monotonic() - slot.started >= time_limit
                ):
                    message = f"time limit of {time_limit} s exceeded"
                else:
                    continue
                key = slot.key
                slot.stop_worker()
                slot.start_worker()
                yield key, None, message
    finally:
        for slot in slots:
            slot.stop_worker()
