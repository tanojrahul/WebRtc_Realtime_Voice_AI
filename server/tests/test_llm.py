"""Manual LLM stage test.

Prompts the user (or uses --text argument) and prints the model's reply
using only the LLM stage of `AIPipeline`.

Usage:
    python server/tests/test_llm.py --text "Explain transformers in one line"

To have a short conversation loop:
    python server/tests/test_llm.py --interactive
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import pathlib

THIS_DIR = pathlib.Path(__file__).resolve().parent
SERVER_DIR = THIS_DIR.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from ai_pipeline.pipeline import AIPipeline  # noqa: E402


async def single_turn(text: str) -> str:
    pipe = AIPipeline()
    await pipe._llm_ready.wait()
    try:
        reply = await pipe._run_llm(text)
    finally:
        pipe._processing_task.cancel()
        try:
            await pipe._processing_task
        except (asyncio.CancelledError, BaseException):  # suppress cancellation traceback (Py 3.12)
            pass
    return reply


async def interactive_loop() -> None:
    pipe = AIPipeline()
    await pipe._llm_ready.wait()
    print("[LLM TEST] Interactive mode. Type 'exit' to quit.")
    try:
        while True:
            try:
                user = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()  # newline
                break
            if not user:
                continue
            if user.lower() in {"exit", "quit", "q"}:
                break
            reply = await pipe._run_llm(user)
            print(f"AI> {reply}")
    finally:
        pipe._processing_task.cancel()
        try:
            await pipe._processing_task
        except (asyncio.CancelledError, BaseException):
            pass


async def main() -> None:
    parser = argparse.ArgumentParser(description="Test the LLM stage of the pipeline")
    parser.add_argument('--text', type=str, help='Single prompt text (non-interactive)')
    parser.add_argument('--interactive', action='store_true', help='Run in simple chat loop')
    args = parser.parse_args()

    if args.interactive:
        await interactive_loop()
        return

    text = args.text or input("Enter prompt: ").strip()
    if not text:
        print("[LLM TEST] No prompt provided. Exiting.")
        return
    reply = await single_turn(text)
    print("\n[LLM TEST] Model Reply:")
    print("--------------------------------")
    print(reply)
    print("--------------------------------")


if __name__ == '__main__':
    asyncio.run(main())
