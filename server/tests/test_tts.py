"""Manual TTS stage test.

Takes input text from CLI (argument or prompt), generates speech using
the AIPipeline TTS stage, and saves the resulting PCM audio into a WAV
file inside `server/audios/` (directory auto‑created).

Usage examples:
    python server/tests/test_tts.py --text "హలో ఎలా ఉన్నావు?"
    python server/tests/test_tts.py --text "Hello this is a test." --outfile hello.wav

If --text isn't provided you'll be prompted.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import wave
import pathlib
import time

# Ensure `server/` on path
THIS_DIR = pathlib.Path(__file__).resolve().parent
SERVER_DIR = THIS_DIR.parent
ROOT_DIR = SERVER_DIR.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from ai_pipeline.pipeline import AIPipeline  # noqa: E402


async def synthesize(text: str, outfile: pathlib.Path) -> pathlib.Path:
    pipe = AIPipeline()
    await pipe._tts_ready.wait()
    sr = pipe._sample_rate
    frames: list[bytes] = []
    print(f"[TTS TEST] Generating audio for: {text!r}")
    start = time.time()
    try:
        async for chunk in pipe._run_tts_stream(text):
            frames.append(chunk)
    finally:
        pipe._processing_task.cancel()
        try:
            await pipe._processing_task
        except (asyncio.CancelledError, BaseException):
            pass
    duration = time.time() - start
    pcm = b"".join(frames)
    samples = len(pcm) // 2
    print(f"[TTS TEST] Generated {samples} samples ({len(pcm)} bytes) in {duration:.2f}s")

    # Write WAV
    outfile.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(outfile), 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)
    print(f"[TTS TEST] Saved -> {outfile}")
    return outfile


async def main() -> None:
    parser = argparse.ArgumentParser(description="Test the TTS stage of the pipeline")
    parser.add_argument('--text', type=str, help='Input text to synthesize')
    parser.add_argument('--outfile', type=str, default='tts_output.wav', help='Output WAV filename (inside audios/)')
    args = parser.parse_args()

    text = args.text or input("Enter text to synthesize: ").strip()
    if not text:
        print("[TTS TEST] No text provided. Exiting.")
        return

    outdir = SERVER_DIR / 'audios'
    outfile = outdir / args.outfile
    await synthesize(text, outfile)


if __name__ == '__main__':
    asyncio.run(main())
