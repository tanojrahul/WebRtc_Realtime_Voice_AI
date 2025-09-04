"""Mic test script to exercise AIPipeline without WebRTC.

Captures microphone audio (16k mono), feeds to AIPipeline, and plays back
pipeline synthesized audio (currently tone-based per word) plus any periodic pings.

Usage (inside venv):
  python server/mic_test.py
Press Ctrl+C to stop.
"""
import asyncio
import queue
import sys
import time

import numpy as np
import sounddevice as sd

from ai_pipeline.pipeline import AIPipeline

SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_DURATION = 0.3  # seconds per capture block
BLOCK_SAMPLES = int(SAMPLE_RATE * BLOCK_DURATION)

audio_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=50)


def audio_callback(indata, frames, time_info, status):  # type: ignore
    if status:
        print(status, file=sys.stderr)
    # Ensure mono float32 -> int16 pcm
    mono = indata[:, 0]
    pcm16 = (np.clip(mono, -1.0, 1.0) * 32767).astype(np.int16)
    try:
        audio_q.put_nowait(pcm16)
    except queue.Full:
        pass


async def producer(pipeline: AIPipeline):
    """Continuously pull mic blocks and feed pipeline."""
    while True:
        block = await asyncio.to_thread(audio_q.get)
        pipeline.feed_audio_chunk(block.tobytes())


async def consumer(pipeline: AIPipeline):
    """Read synthesized audio from pipeline and play to speakers."""
    import sounddevice as sd

    # We'll buffer small chunks then play in larger blocks for smoother playback.
    playback_block = []
    target_block_bytes = SAMPLE_RATE * 2 // 2  # ~0.5s
    last_play = time.time()

    def play_bytes(b: bytes):
        arr = np.frombuffer(b, dtype=np.int16).astype(np.float32) / 32768.0
        sd.play(arr, SAMPLE_RATE, blocking=True)

    async for chunk in pipeline.stream_tts_audio():
        playback_block.append(chunk)
        total = sum(len(c) for c in playback_block)
        if total >= target_block_bytes or (time.time() - last_play) > 2.0:
            data = b"".join(playback_block)
            playback_block.clear()
            last_play = time.time()
            await asyncio.to_thread(play_bytes, data)


async def main():
    pipeline = AIPipeline()

    # Warm-up messages to show model loading status
    print("Loading models (ASR + LLM)... first response will take longer.")

    loop = asyncio.get_running_loop()

    # Start microphone input stream
    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        blocksize=BLOCK_SAMPLES,
        callback=audio_callback,
    )
    stream.start()

    tasks = [
        asyncio.create_task(producer(pipeline)),
        asyncio.create_task(consumer(pipeline)),
    ]

    try:
        while True:
            await asyncio.sleep(1)
    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        stream.stop(); stream.close()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(main())
