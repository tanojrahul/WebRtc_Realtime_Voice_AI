import asyncio
import fractions
import math
from typing import Optional
from aiortc import MediaStreamTrack
from aiortc.mediastreams import MediaStreamError
from av import AudioFrame
import numpy as np
from server.ai_pipeline.pipeline import AIPipeline

class IncomingAudioTrack(MediaStreamTrack):
    kind = "audio"

    def __init__(self, pipeline: AIPipeline):
        super().__init__()
        self._source: Optional[MediaStreamTrack] = None
        self.pipeline = pipeline
        self._buffer = []  # list of int16 numpy arrays
        self._play_cursor = 0
        self.sample_rate = 16000
        self.channels = 1
        self.samples_per_frame = 960  # 60ms @16k? Actually 960 @16k ≈60ms (960/16000=0.06)
        self._synthesis_task = asyncio.create_task(self._synthesis_loop())

    def set_source(self, track: MediaStreamTrack):
        self._source = track
        asyncio.create_task(self._consume_incoming())

    async def _consume_incoming(self):
        if not self._source:
            return
        while True:
            try:
                frame = await self._source.recv()
            except MediaStreamError:
                break
            # Convert to mono 16k PCM int16
            pcm = frame.to_ndarray(layout="mono")
            # frame.sample_rate may differ; for MVP assume 48000 and downsample by simple decimation
            # (Production: proper resampling.)
            # Simple naive downsample if needed
            if frame.sample_rate != self.sample_rate:
                ratio = frame.sample_rate // self.sample_rate
                pcm = pcm[::ratio]
            pcm = np.clip(pcm, -32768, 32767).astype(np.int16)
            # Feed to pipeline (STT -> LLM -> TTS) asynchronously
            self.pipeline.feed_audio_chunk(pcm.tobytes())

    async def _synthesis_loop(self):
        async for chunk in self.pipeline.stream_tts_audio():
            # chunk is raw int16 bytes at 16k mono
            arr = np.frombuffer(chunk, dtype=np.int16)
            self._buffer.append(arr)

    async def recv(self):
        # Provide synthesized audio frames as they become available
        await asyncio.sleep(self.samples_per_frame / self.sample_rate)
        if not self._buffer:
            # output silence
            silent = np.zeros(self.samples_per_frame, dtype=np.int16)
            frame = AudioFrame(format="s16", layout="mono", samples=self.samples_per_frame)
            frame.planes[0].update(silent.tobytes())
            frame.sample_rate = self.sample_rate
            return frame
        current = self._buffer[0]
        if len(current) <= self.samples_per_frame:
            data = current
            self._buffer.pop(0)
        else:
            data = current[: self.samples_per_frame]
            self._buffer[0] = current[self.samples_per_frame :]
        frame = AudioFrame(format="s16", layout="mono", samples=len(data))
        frame.planes[0].update(data.tobytes())
        frame.sample_rate = self.sample_rate
        return frame
