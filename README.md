# Realtime Voice AI over WebRTC

Prototype providing a WebRTC endpoint that receives microphone audio, runs an AI pipeline (STT -> LLM -> TTS), and streams synthesized audio responses back in real time.

## Components

- `FastAPI` server exposing `/offer` for SDP exchange.
- `aiortc` handles WebRTC peer connection and media tracks.
- `AIPipeline` (stub) orchestrates: audio in -> (future) STT -> LLM -> TTS -> audio out.
- Simple static HTML client capturing mic and playing synthesized audio.

## Setup (Server)

```bash
pip install -r server/requirements.txt
python -m server.main
```

Server runs on `http://localhost:8000`.

## Client

Open `client/public/index.html` in a modern browser (Chrome/Edge/Firefox). Click "Start Session" and speak; every so often a synthetic tone response (stub) will play back demonstrating round trip.

## Next Steps (Replace Stubs)

1. STT: Integrate streaming Whisper (e.g., faster-whisper) to transcribe chunks.
2. LLM: Maintain conversation context; call a local model (transformers) with partial transcription.
3. TTS: Use a low-latency model (e.g., Coqui XTTS, Bark small, or FastPitch+HiFiGAN) to stream audio chunks.
4. Chunking: Emit TTS frames (~20-60ms) for more continuous playback.
5. Resampling: Use `resampy` or `torchaudio` for proper rate conversion instead of naive decimation.
6. Silence / VAD: Add voice activity detection to segment user utterances.
7. Error handling, metrics, and cleanup.

## Architecture Flow

Browser Mic -> WebRTC (Opus) -> aiortc decodes -> PCM16 -> `AIPipeline.feed_audio_chunk()` -> (STT) -> Text -> (LLM) -> reply text -> (TTS) -> PCM16 chunks -> WebRTC outbound track -> Browser playback.

## Notes

This is an MVP scaffold; do not use in production without security (auth/rate limit) and model optimization.
