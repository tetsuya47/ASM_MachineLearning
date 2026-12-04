"""Real event-loop cleanup under the unchanged no-network/data test guards."""

import asyncio
import gc
import threading

import pytest

from interface_test_helpers import _TimerOnlyLoop, run_async


@pytest.mark.parametrize("cleanup_delay", [0, 0.01])
def test_abandoned_async_generator_finishes_async_cleanup_without_a_wakeup_socket(cleanup_delay):
    closed, loops = [], []

    async def chunks():
        try:
            yield b"partial request"
        finally:
            await asyncio.sleep(cleanup_delay)
            closed.append(True)

    async def operation():
        loops.append(asyncio.get_running_loop())
        stream = chunks()
        assert await anext(stream) == b"partial request"
        del stream
        gc.collect()

    run_async(operation())
    assert closed == [True]
    assert loops[0].is_closed() and not asyncio.all_tasks(loops[0])


@pytest.mark.parametrize("fails", [False, True])
def test_retained_generator_and_background_task_are_closed_on_success_or_failure(fails):
    state, retained, loops = [], [], []

    async def chunks():
        try:
            yield b"partial request"
        finally:
            await asyncio.sleep(0)
            state.append("generator closed")

    async def background():
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            state.append("task cancelled")

    async def operation():
        loops.append(asyncio.get_running_loop())
        stream = chunks()
        retained.append(stream)
        await anext(stream)
        asyncio.create_task(background())
        await asyncio.sleep(0)
        if fails:
            raise ValueError("synthetic operation failed")
        return "done"

    if fails:
        with pytest.raises(ValueError, match="synthetic operation failed"):
            run_async(operation())
    else:
        assert run_async(operation()) == "done"
    assert state == ["task cancelled", "generator closed"]
    assert retained[0].ag_frame is None
    assert loops[0].is_closed() and not asyncio.all_tasks(loops[0])


def test_foreign_thread_callback_is_rejected_before_it_is_queued():
    loop = _TimerOnlyLoop()
    callbacks, errors = [], []

    def foreign_thread():
        try:
            loop.call_soon_threadsafe(callbacks.append, "unexpected")
        except AssertionError as error:
            errors.append(str(error))

    worker = threading.Thread(target=foreign_thread)
    try:
        worker.start()
        worker.join(timeout=2)
        assert not worker.is_alive()
        loop.run_until_complete(asyncio.sleep(0))
        assert errors == ["Cross-thread scheduling is not supported by timer-only tests"]
        assert callbacks == []
    finally:
        loop.close()


def test_background_cleanup_error_is_reported_after_generators_and_loop_are_closed():
    retained, loops, closed = [], [], []

    async def chunks():
        try:
            yield b"partial request"
        finally:
            await asyncio.sleep(0.01)
            closed.append(True)

    async def background():
        try:
            await asyncio.Event().wait()
        finally:
            raise RuntimeError("synthetic shutdown failure")

    async def operation():
        loops.append(asyncio.get_running_loop())
        stream = chunks()
        retained.append(stream)
        await anext(stream)
        asyncio.create_task(background())
        await asyncio.sleep(0)

    with pytest.raises(RuntimeError, match="synthetic shutdown failure"):
        run_async(operation())
    assert closed == [True] and retained[0].ag_frame is None
    assert loops[0].is_closed() and not asyncio.all_tasks(loops[0])


@pytest.mark.parametrize("abandon", [False, True])
@pytest.mark.parametrize("background_fails", [False, True])
def test_generator_cleanup_errors_propagate_after_all_resources_close(abandon, background_fails):
    loops, retained, closed = [], [], []

    async def chunks():
        try:
            yield b"partial request"
        finally:
            await asyncio.sleep(0.01)
            closed.append(True)
            raise RuntimeError("synthetic generator cleanup failure")

    async def background():
        try:
            await asyncio.Event().wait()
        finally:
            raise ValueError("synthetic background cleanup failure")

    async def operation():
        loops.append(asyncio.get_running_loop())
        stream = chunks()
        await anext(stream)
        if abandon:
            del stream
            gc.collect()
        else:
            retained.append(stream)
        if background_fails:
            asyncio.create_task(background())
        await asyncio.sleep(0)

    if background_fails:
        with pytest.raises(ExceptionGroup) as error:
            run_async(operation())
        assert {str(item) for item in error.value.exceptions} == {
            "synthetic generator cleanup failure", "synthetic background cleanup failure",
        }
    else:
        with pytest.raises(RuntimeError, match="synthetic generator cleanup failure"):
            run_async(operation())
    assert closed == [True]
    assert not retained or retained[0].ag_frame is None
    assert loops[0].is_closed() and not asyncio.all_tasks(loops[0])
