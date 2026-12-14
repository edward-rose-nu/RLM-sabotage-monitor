import asyncio
from concurrent.futures import ThreadPoolExecutor
import unittest

from rlm_training.ask import blocking_callback


class BlockingCallbackTests(unittest.TestCase):
    def test_worker_threads_get_answers_from_the_loop(self):
        async def main():
            async def generate(messages):
                await asyncio.sleep(0.01)
                return "answer to " + messages[-1]["content"]

            callback = blocking_callback(asyncio.get_running_loop(), generate)
            loop = asyncio.get_running_loop()
            with ThreadPoolExecutor(8) as pool:  # like SkyRL's env workers
                return await asyncio.gather(*(
                    loop.run_in_executor(pool, callback, [{"role": "user", "content": str(i)}])
                    for i in range(16)))

        self.assertEqual(asyncio.run(main()), [f"answer to {i}" for i in range(16)])

    def test_timeout_cancels_the_request(self):
        async def main():
            started = asyncio.Event()
            cancelled = []

            async def generate(messages):
                started.set()
                try:
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    cancelled.append(True)
                    raise

            callback = blocking_callback(asyncio.get_running_loop(), generate, timeout=0.05)
            with ThreadPoolExecutor(1) as pool:
                with self.assertRaisesRegex(ValueError, "timed out"):
                    await asyncio.get_running_loop().run_in_executor(pool, callback, [])
            await asyncio.sleep(0.01)
            return cancelled

        self.assertEqual(asyncio.run(main()), [True])


if __name__ == "__main__":
    unittest.main()
