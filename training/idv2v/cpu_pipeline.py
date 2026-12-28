"""Bounded CPU read-ahead and writes; GPU inference stays on the calling thread."""

from __future__ import annotations
from collections import deque
from concurrent.futures import ThreadPoolExecutor


def prefetch(iterable, depth=1, discard=None):
    """Read ahead in one thread, preserving order and propagating decoder errors."""
    if depth < 0:
        raise ValueError("Prefetch depth must be nonnegative")
    iterator = iter(iterable)
    pending = deque()
    executor = None
    end = object()
    try:
        if depth == 0:
            yield from iterator
            return
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="idv2v-read")
        for _ in range(depth):
            pending.append(executor.submit(next, iterator, end))
        while pending:
            item = pending.popleft().result()
            if item is end:
                break
            pending.append(executor.submit(next, iterator, end))
            yield item
    finally:
        for future in pending:
            future.cancel()
        if executor is not None:
            # Wait before closing: a generator cannot be closed while next() is running.
            executor.shutdown(wait=True, cancel_futures=True)
        if discard is not None:
            for future in pending:
                if future.cancelled():
                    continue
                try:
                    item = future.result()
                except Exception:
                    continue
                if item is not end:
                    discard(item)
        close = getattr(iterator, "close", None)
        if close is not None:
            close()


class BoundedWriter:
    """Retain at most two jobs per worker; close waits and propagates write errors."""

    def __init__(self, workers):
        if workers < 0:
            raise ValueError("CPU workers must be nonnegative")
        self.executor = (
            ThreadPoolExecutor(max_workers=workers, thread_name_prefix="idv2v-write")
            if workers
            else None
        )
        self.pending = deque()
        self.limit = max(1, 2 * workers)

    def submit(self, function, *args):
        if self.executor is None:
            function(*args)
            return
        if len(self.pending) >= self.limit:
            self.pending.popleft().result()
        self.pending.append(self.executor.submit(function, *args))

    def close(self):
        try:
            while self.pending:
                self.pending.popleft().result()
        finally:
            if self.executor is not None:
                self.executor.shutdown(wait=True)
