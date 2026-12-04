"""Real asyncio timer scheduling for reviewed interface tests without I/O.

This is a stdlib event-loop test harness, not a replacement web/MCP framework.
It changes no isolation guard and supports no descriptor, socket, pipe, or
cross-thread transport. Optional framework tests must use actual dependencies
or explicitly skip when they are absent.
"""

import asyncio
import selectors
import threading
from time import sleep


class _TimerSelector(selectors.SelectSelector):
    def select(self, timeout=None):
        assert not self.get_map(), "I/O descriptors are forbidden in timer-only tests"
        if timeout is not None and timeout > 0:
            sleep(min(timeout, 0.01))
        return []


class _TimerOnlyLoop(asyncio.SelectorEventLoop):
    def __init__(self):
        self._owner_thread = threading.get_ident()
        self._asyncgen_close_tasks = set()
        super().__init__(_TimerSelector())

    def _make_self_pipe(self):
        self._ssock = self._csock = None

    def _close_self_pipe(self):
        pass

    def _write_to_self(self):
        raise AssertionError("Cross-thread scheduling is not supported by timer-only tests")

    def call_soon_threadsafe(self, callback, *args, context=None):
        # asyncio's async-generator finalizer uses this API even when collection
        # happens on the loop's own thread. No wakeup pipe is needed there.
        # Reject other threads before queuing anything, rather than failing
        # after BaseEventLoop.call_soon_threadsafe has already queued a handle.
        if threading.get_ident() != self._owner_thread:
            raise AssertionError("Cross-thread scheduling is not supported by timer-only tests")
        return self.call_soon(callback, *args, context=context)

    def _asyncgen_finalizer_hook(self, generator):
        # BaseEventLoop removes the generator from its weak set before queuing
        # aclose(). Keep ownership of that close task until shutdown awaits it;
        # cancelling ordinary background work must not interrupt its finally.
        self._asyncgens.discard(generator)
        if not self.is_closed():
            self.call_soon_threadsafe(self._start_asyncgen_close, generator)

    def _start_asyncgen_close(self, generator):
        self._asyncgen_close_tasks.add(self.create_task(generator.aclose()))

    async def shutdown_asyncgens(self):
        self._asyncgens_shutdown_called = True
        errors = []
        while True:
            # Flush finalizer callbacks before taking ownership of their tasks.
            await asyncio.sleep(0)
            closing = tuple(self._asyncgen_close_tasks)
            self._asyncgen_close_tasks.clear()
            retained = tuple(self._asyncgens)
            self._asyncgens.clear()
            if not closing and not retained:
                break
            results = await asyncio.gather(*closing, *(generator.aclose() for generator in retained),
                                           return_exceptions=True)
            errors.extend(result for result in results if isinstance(result, BaseException))
        _raise_shutdown_errors(errors)


def _raise_shutdown_errors(errors):
    if len(errors) == 1:
        raise errors[0]
    if errors:
        raise BaseExceptionGroup("Interface test shutdown failed", errors)


async def _shutdown_pending_tasks():
    loop, current, errors = asyncio.get_running_loop(), asyncio.current_task(), []
    while True:
        await asyncio.sleep(0)
        pending = asyncio.all_tasks() - {current} - loop._asyncgen_close_tasks
        if not pending:
            break
        for task in pending:
            task.cancel()
        results = await asyncio.gather(*pending, return_exceptions=True)
        errors.extend(result for result in results
                      if isinstance(result, BaseException) and not isinstance(result, asyncio.CancelledError))
    _raise_shutdown_errors(errors)


def run_async(awaitable):
    """Run reviewed same-thread coroutines with actual asyncio and no I/O."""
    loop = _TimerOnlyLoop()
    try:
        return loop.run_until_complete(awaitable)
    finally:
        try:
            errors = []
            for cleanup in (_shutdown_pending_tasks, loop.shutdown_asyncgens, loop.shutdown_default_executor):
                try:
                    loop.run_until_complete(cleanup())
                except BaseException as error:
                    errors.append(error)
            assert not asyncio.all_tasks(loop), "Pending tasks remain after interface test shutdown"
            _raise_shutdown_errors(errors)
        finally:
            loop.close()
