"""The bridge that lets a synchronous env call the model for ask.

SkyRL steps envs on worker threads while the inference client lives on the
generator's event loop (the pattern of SkyRL's examples/train/rlm).
"""

from __future__ import annotations

import asyncio
import concurrent.futures

TIMEOUT = 300  # seconds per sub-call


def blocking_callback(loop, generate, timeout=TIMEOUT):
    """Wrap `async generate(messages) -> str` for calls from a worker thread.

    Never call it on the loop's own thread: it would wait on itself.
    """
    def callback(messages):
        future = asyncio.run_coroutine_threadsafe(generate(messages), loop)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()  # don't leave a request queued on the engine
            # ValueError: the env answers with an error observation instead of crashing the step
            raise ValueError(f"ask timed out after {timeout} s") from None

    return callback
