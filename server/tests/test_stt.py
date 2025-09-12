"""Manual STT stage test.

Records microphone audio at 16 kHz (mono) until the specified duration
or until the user presses CTRL+C, then runs the AIPipeline ASR step and
prints the transcribed text.

Usage (from repository root or from the `server` folder):
    python server/tests/test_stt.py --seconds 5

Requirements:
    - Microphone available
    - sounddevice installed (already in requirements.txt)

Notes:
    This script purposefully bypasses the full streaming pipeline logic
    and directly invokes the protected method `_run_stt` for a focused
    stage test.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import pathlib
import signal

import numpy as np
import sounddevice as sd

# Ensure parent directory (server/) is on path for `ai_pipeline` import
THIS_DIR = pathlib.Path(__file__).resolve().parent
SERVER_DIR = THIS_DIR.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from ai_pipeline.pipeline import AIPipeline  # noqa: E402


def record_audio(duration: float, sample_rate: int = 16000) -> bytes:
    print(f"[STT TEST] Recording {duration:.2f}s of audio @ {sample_rate} Hz ...")
    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='int16')
    sd.wait()
    pcm_bytes = audio.tobytes()
    print(f"[STT TEST] Captured {len(pcm_bytes)} bytes")
    return pcm_bytes


async def run_stt(pcm: bytes, model: str | None, language: str | None) -> str:
    pipe = AIPipeline(asr_model_name=model, asr_language=language)
    await pipe._asr_ready.wait()  # wait until ASR model is loaded
    try:
        text = await pipe._run_stt(pcm)
    finally:
        # Cancel background processing loop to allow clean exit
        pipe._processing_task.cancel()
        try:
            await pipe._processing_task
        except (asyncio.CancelledError, BaseException):
            pass
    return text


async def main() -> None:
    parser = argparse.ArgumentParser(description="Test the STT stage of the pipeline")
    parser.add_argument('--seconds', type=float, default=5.0, help='Recording duration in seconds (default 5)')
    parser.add_argument('--model', type=str, help='Override ASR model (e.g. openai/whisper-small)')
    parser.add_argument('--language', type=str, help='Language hint for Whisper (e.g. english, te, hi)')
    args = parser.parse_args()

    # Graceful CTRL+C handling
    stop = asyncio.Event()

    def _sigint(_sig, _frame):
        if not stop.is_set():
            print("\n[STT TEST] Interrupt received; stopping early...")
            stop.set()

    signal.signal(signal.SIGINT, _sigint)

    pcm = record_audio(args.seconds)
    print("[STT TEST] Running transcription (this may take a moment)...")
    text = await run_stt(pcm, args.model, args.language)
    print("\n[STT TEST] Transcription Result:")
    print("--------------------------------")
    print(text)
    print("--------------------------------")


if __name__ == '__main__':
    asyncio.run(main())
