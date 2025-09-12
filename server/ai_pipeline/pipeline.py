import asyncio
from typing import AsyncGenerator, List, Tuple
import numpy as np
from transformers import pipeline as hf_pipeline
from .prompts import build_qwen_messages, build_fallback_reply

try:  # Optional dependency: WhisperX for VAD-based filtering
    import whisperx  # type: ignore
except Exception:
    whisperx = None  # graceful fallback


class AIPipeline:
    """High-level orchestrator for streaming STT -> LLM -> TTS.

    New (configurable) parameters:
        asr_model_name: Optional override for ASR model (env: AI_ASR_MODEL)
        asr_language: Optional language hint for Whisper models (env: AI_ASR_LANG)
            e.g. "english", "te", "hi". If None, let model auto-detect.
    """

    def __init__(
        self,
        *,
        asr_model_name: str | None = None,
        asr_language: str | None = None,
    ) -> None:
        import os
        # Queues
        self._audio_queue: asyncio.Queue[bytes] = asyncio.Queue()
        self._response_queue: asyncio.Queue[bytes] = asyncio.Queue()
        self._processing_task = asyncio.create_task(self._process_loop())

        # Conversation memory
        self._conversation: List[Tuple[str, str]] = []

        # Counters / tracking
        self._current_audio_bytes = 0
        self._utterance_index = 0  # incremental id for debugging

        # Duplicate / debouncing helpers
        self._last_user_text: str | None = None
        self._last_user_time: float | None = None
        self._last_reply_text: str | None = None
        self._last_pcm_hash: int | None = None
        self._min_repeat_interval_sec = 2.0  # within this window, identical ASR text is ignored
        self._min_edit_distance_ratio = 0.10  # if change <10% chars treat as same
        self._beep_enabled = False  # set True to emit periodic progress tones
        # ASR (default previously Telugu tiny). Allow override.
        env_asr_model = os.getenv("AI_ASR_MODEL")
        self._asr_model_name = asr_model_name or env_asr_model or "vasista22/whisper-telugu-tiny"
        env_asr_lang = os.getenv("AI_ASR_LANG")
        self._asr_language = asr_language or env_asr_lang  # can be None
        self._asr_pipe = None  # set after load
        self._asr_ready = asyncio.Event()
        asyncio.create_task(self._load_asr())

        # VAD (WhisperX Silero) for noise filtering
        self._enable_vad_filter = True
        self._vad_model = None
        self._vad_ready = asyncio.Event()
        asyncio.create_task(self._load_vad())

        # LLM (Qwen)
        self._llm_model_name = "Qwen/Qwen3-0.6B"
        self._llm_tokenizer = None
        self._llm_model = None
        self._llm_ready = asyncio.Event()
        self._llm_max_new_tokens = 256
        self._llm_enable_thinking = True
        asyncio.create_task(self._load_llm())

        # TTS (MMS Telugu)
        self._tts_model_name = "facebook/mms-tts-tel"
        self._tts_tokenizer = None
        self._tts_model = None
        self._tts_ready = asyncio.Event()
        asyncio.create_task(self._load_tts())

        # Params
        self._sample_rate = 16000
        self._min_utterance_sec = 1.2
        self._max_utterance_sec = 8.0
        self._bytes_per_second = self._sample_rate * 2

        # Utterance accumulation
        self._utterance_buffer = bytearray()
        self._utterance_start_bytes = 0

        # Naive pause detection
        self._silence_bytes_accum = 0
        self._silence_threshold = 150
        self._required_silence_sec = 0.6

    # ---------------- Model Loading -----------------
    async def _load_asr(self) -> None:
        try:
            params = {
                "task": "automatic-speech-recognition",
                "model": self._asr_model_name,
                "device": "cpu",
            }
            
            # Some older transformers wants pipeline(task=, model=). Use hf_pipeline alias kept imported.
            self._asr_pipe = hf_pipeline(**params)
            print(f"[ASR] Loaded model: {self._asr_model_name}")
        except Exception as e:
            print(f"[ASR Load Error] {e}")
        finally:
            self._asr_ready.set()

    async def _load_vad(self) -> None:
        """Load WhisperX VAD (Silero) model if library available.

        This enables filtering out non-speech regions before ASR to reduce
        background noise / silence being transcribed.
        """
        if not self._enable_vad_filter or whisperx is None:
            self._vad_ready.set()
            return
        try:
            # device cpu for now (GPU would be faster if available)
            self._vad_model = whisperx.load_vad_model(device="cpu")
            print("[VAD] WhisperX VAD model loaded")
        except Exception as e:
            print(f"[VAD] Failed to load WhisperX VAD: {e}")
            self._vad_model = None
        finally:
            self._vad_ready.set()

    async def _load_llm(self) -> None:
        """Load primary LLM with graceful fallback.

        1. Try Qwen3 (trust_remote_code for custom modeling code).
        2. If it fails, fallback to a lightweight open model (e.g., "TinyLlama/TinyLlama-1.1B-Chat-v1.0").
        """
        primary = self._llm_model_name
        fallback = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            # Try primary
            try:
                self._llm_tokenizer = AutoTokenizer.from_pretrained(primary, trust_remote_code=True)
                self._llm_model = AutoModelForCausalLM.from_pretrained(
                    primary,
                    torch_dtype="auto",
                    device_map="auto",
                    trust_remote_code=True,
                )
                print(f"[LLM] Loaded primary model: {primary}")
            except Exception as e_primary:
                print(f"[LLM] Primary load failed ({primary}): {e_primary}\nAttempting fallback {fallback}...")
                self._llm_tokenizer = AutoTokenizer.from_pretrained(fallback)
                self._llm_model = AutoModelForCausalLM.from_pretrained(
                    fallback,
                    torch_dtype="auto",
                    device_map="auto",
                )
                self._llm_model_name = fallback
                self._llm_enable_thinking = False  # disable thinking flag for fallback
                print(f"[LLM] Fallback model loaded: {fallback}")
        except Exception as e:
            print(f"[LLM Load Error] {e}")
        finally:
            self._llm_ready.set()

    async def _load_tts(self) -> None:
        """Load MMS Telugu TTS model asynchronously."""
        try:
            from transformers import AutoModelForTextToWaveform, AutoTokenizer
            import torch
            self._tts_tokenizer = AutoTokenizer.from_pretrained(self._tts_model_name)
            self._tts_model = AutoModelForTextToWaveform.from_pretrained(
                self._tts_model_name,
                torch_dtype="auto",
                device_map="auto",
            )
            print(f"[TTS] Loaded {self._tts_model_name}")
        except Exception as e:
            print(f"[TTS Load Error] {e}")
        finally:
            self._tts_ready.set()

    # ---------------- External API -----------------
    def feed_audio_chunk(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes:
            return
        try:
            self._audio_queue.put_nowait(pcm_bytes)
        except asyncio.QueueFull:
            pass

    async def stream_tts_audio(self) -> AsyncGenerator[bytes, None]:
        while True:
            data = await self._response_queue.get()
            yield data

    # ---------------- Internal Processing Loop -----------------
    async def _process_loop(self) -> None:
        while True:
            chunk = await self._audio_queue.get()
            if chunk is None:
                break

            self._utterance_buffer.extend(chunk)
            self._current_audio_bytes += len(chunk)

            arr = np.frombuffer(chunk, dtype=np.int16)
            if np.mean(np.abs(arr)) < self._silence_threshold:
                self._silence_bytes_accum += len(chunk)
            else:
                self._silence_bytes_accum = 0

            utterance_len_sec = len(self._utterance_buffer) / self._bytes_per_second
            have_min = utterance_len_sec >= self._min_utterance_sec
            reached_max = utterance_len_sec >= self._max_utterance_sec
            silence_sec = self._silence_bytes_accum / self._bytes_per_second
            end_due_to_silence = have_min and silence_sec >= self._required_silence_sec

            if (end_due_to_silence or reached_max) and have_min:
                pcm = bytes(self._utterance_buffer)
                self._utterance_buffer.clear()
                self._silence_bytes_accum = 0
                import zlib
                pcm_hash = zlib.crc32(pcm)
                # Filter utterance via VAD (drop non-speech) before STT
                filtered_pcm = await self._filter_speech(pcm)
                if filtered_pcm is None:  # noise-only, skip
                    user_text = ""
                else:
                    user_text = await self._run_stt(filtered_pcm)
                user_text = user_text.strip()
                if user_text:
                    if not self._is_duplicate_utterance(user_text, pcm_hash):
                        self._utterance_index += 1
                        print(f"[PIPE] Utterance {self._utterance_index}: '{user_text[:80]}'")
                        self._conversation.append(("user", user_text))
                        self._last_user_text = user_text
                        self._last_user_time = asyncio.get_event_loop().time()
                        self._last_pcm_hash = pcm_hash
                        reply_text = await self._run_llm(user_text)
                        self._last_reply_text = reply_text
                        print(f"[PIPE] Reply {self._utterance_index}: '{reply_text[:80]}'")
                        self._conversation.append(("assistant", reply_text))
                        async for audio_bytes in self._run_tts_stream(reply_text):
                            await self._response_queue.put(audio_bytes)
                    else:
                        print("[PIPE] Skipped duplicate utterance.")

            if self._beep_enabled and self._current_audio_bytes >= self._bytes_per_second:
                self._current_audio_bytes = 0
                await self._response_queue.put(self._gen_tone(0.08, 880.0))

    # ---------------- STT / LLM / TTS -----------------
    async def _run_stt(self, pcm_bytes: bytes) -> str:
        if not pcm_bytes:
            return ""
        await self._asr_ready.wait()
        if self._asr_pipe is None:
            return "(ASR load failed)"
        audio_np = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        # Auto language hint heuristic: if user likely spoke ASCII-heavy text but
        # current model is Telugu-specific, suggest English to model when possible.
        language_hint = self._asr_language
        if language_hint is None and 'telugu' in self._asr_model_name.lower():
            # crude heuristic: if waveform amplitude distribution suggests speech and model is telugu
            # but we can't easily know language—skip. Allow manual override instead.
            pass

        def _do_asr():  # executed in thread
            kwargs = {"chunk_length_s": None}
            if language_hint:
                # HuggingFace whisper pipeline accepts generate_kwargs with language/task
                kwargs["generate_kwargs"] = {"language": language_hint, "task": "transcribe"}
            return self._asr_pipe(audio_np, **kwargs)

        result = await asyncio.to_thread(_do_asr)
        if isinstance(result, dict) and "text" in result:
            return result["text"].strip()
        return str(result)

    async def _run_llm(self, user_text: str) -> str:
        """Generate a reply using Qwen with centralized prompt templates.

        Falls back gracefully if model not loaded.
        Detects Telugu characters to select Telugu-focused system prompt.
        """
        await self._llm_ready.wait()
        if not user_text:
            return build_fallback_reply(user_text)

        # If model failed to load, return fallback.
        if self._llm_model is None or self._llm_tokenizer is None:
            return build_fallback_reply(user_text)

        def _contains_telugu(text: str) -> bool:
            return any(0x0C00 <= ord(ch) <= 0x0C7F for ch in text)

        prefer_telugu = _contains_telugu(user_text) or any(
            _contains_telugu(t) for r, t in self._conversation[-4:] if r == "user"
        )

        messages = build_qwen_messages(self._conversation, user_text, prefer_telugu=prefer_telugu)

        # Apply chat template via tokenizer (supports enable_thinking in newer versions).
        try:
            prompt = self._llm_tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self._llm_enable_thinking,
            )
        except TypeError:
            prompt = self._llm_tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        model_inputs = self._llm_tokenizer([prompt], return_tensors="pt").to(self._llm_model.device)

        def _generate():
            return self._llm_model.generate(
                **model_inputs,
                max_new_tokens=self._llm_max_new_tokens,
                do_sample=True,
                top_p=0.9,
                temperature=0.8,
                repetition_penalty=1.12,
                no_repeat_ngram_size=4,
            )

        outputs = await asyncio.to_thread(_generate)
        gen = outputs[0][len(model_inputs.input_ids[0]):]
        text = self._llm_tokenizer.decode(gen, skip_special_tokens=True).strip()
        if '</think>' in text:
            text = text.split('</think>', 1)[-1].strip()
        return text or "(empty reply)"

    # ---------------- Duplicate Detection -------------
    def _is_duplicate_utterance(self, new_text: str, new_pcm_hash: int | None) -> bool:
        """Heuristic duplicate check to avoid re-answering same ASR text.

        Rules:
            1. If exact match & within _min_repeat_interval_sec -> duplicate.
            2. If small edit distance ratio (< threshold) & within window -> duplicate.
            3. If raw PCM hash identical within window -> duplicate.
        """
        if not new_text:
            return True
        if self._last_user_text is None:
            return False
        loop_time = asyncio.get_event_loop().time()
        if self._last_user_time is not None and (loop_time - self._last_user_time) > self._min_repeat_interval_sec:
            return False

        # PCM identical quick path
        if new_pcm_hash is not None and self._last_pcm_hash is not None and new_pcm_hash == self._last_pcm_hash:
            return True

        # Exact text match quick path
        if new_text == self._last_user_text:
            return True

        # Normalized (case + whitespace)
        a = " ".join(self._last_user_text.lower().split())
        b = " ".join(new_text.lower().split())
        if a == b:
            return True

        # Character based edit distance (Levenshtein) simplified (O(n*m) small strings) but limited to first 120 chars
        a_lim, b_lim = a[:120], b[:120]
        if not a_lim or not b_lim:
            return False
        # dynamic programming
        da, db = len(a_lim), len(b_lim)
        if abs(da - db) / max(da, db) > (1 - self._min_edit_distance_ratio):
            # length differs a lot -> new
            return False
        dp = list(range(db + 1))
        for i in range(1, da + 1):
            prev = dp[0]
            dp[0] = i
            for j in range(1, db + 1):
                cur = dp[j]
                cost = 0 if a_lim[i - 1] == b_lim[j - 1] else 1
                dp[j] = min(
                    dp[j] + 1,      # deletion
                    dp[j - 1] + 1,  # insertion
                    prev + cost,    # substitution
                )
                prev = cur
        dist = dp[-1]
        ratio = dist / max(da, db)
        return ratio < self._min_edit_distance_ratio

    async def _run_tts_stream(self, text: str) -> AsyncGenerator[bytes, None]:
        # Use real TTS if loaded; else fallback to tones.
        await self._tts_ready.wait()
        if self._tts_model is None or self._tts_tokenizer is None:
            for i, _ in enumerate(text.split()):
                yield self._gen_tone(0.12, 440 + (i % 5) * 60)
                await asyncio.sleep(0.02)
            return

        import torch
        try:
            inputs = self._tts_tokenizer(text, return_tensors="pt").to(self._tts_model.device)
            with torch.no_grad():
                out = self._tts_model(**inputs).waveform  # (1, samples)
            waveform = out.squeeze(0).cpu().numpy().astype('float32')
        except Exception as e:
            print(f"[TTS Generation Error] {e}; falling back to tones")
            for i, _ in enumerate(text.split()):
                yield self._gen_tone(0.12, 440 + (i % 5) * 60)
                await asyncio.sleep(0.02)
            return

        src_sr = getattr(self._tts_model.config, 'sampling_rate', 16000)
        tgt_sr = self._sample_rate
        if src_sr != tgt_sr and src_sr > 0:
            # Simple linear resample to 16k without external deps
            import numpy as np
            ratio = tgt_sr / src_sr
            new_len = int(len(waveform) * ratio)
            x_old = np.linspace(0, 1, num=len(waveform), endpoint=False)
            x_new = np.linspace(0, 1, num=new_len, endpoint=False)
            waveform = np.interp(x_new, x_old, waveform)

        # Convert to int16 PCM
        import numpy as np
        pcm16 = np.clip(waveform, -1.0, 1.0)
        pcm16 = (pcm16 * 32767).astype(np.int16)

        # Chunk into ~200ms frames for streaming
        chunk_samples = int(tgt_sr * 0.2)
        cursor = 0
        total = len(pcm16)
        while cursor < total:
            chunk = pcm16[cursor: cursor + chunk_samples]
            cursor += chunk_samples
            yield chunk.tobytes()
            await asyncio.sleep(0)  # yield control

    # ---------------- Utility -----------------
    def _gen_tone(self, duration: float, freq: float, sr: int = 16000) -> bytes:
        import math, struct
        samples = int(sr * duration)
        buf = bytearray()
        for i in range(samples):
            s = int(0.18 * 32767 * math.sin(2 * math.pi * freq * i / sr))
            buf += struct.pack('<h', s)
        return bytes(buf)

    # ---------------- Audio Filtering (VAD) -----------------
    async def _filter_speech(self, pcm: bytes) -> bytes | None:
        """Return only speech regions from pcm using WhisperX VAD.

        If VAD unavailable or disabled, returns original pcm.
        If VAD finds no speech, returns None (caller can decide fallback).
        """
        if not pcm or not self._enable_vad_filter or whisperx is None:
            return pcm
        await self._vad_ready.wait()
        if self._vad_model is None:
            return pcm
        try:
            audio = np.frombuffer(pcm, dtype=np.int16).astype('float32') / 32768.0
            # get_speech_timestamps returns list of dict with 'start','end' (in samples)
            speech_ts = whisperx.vad.get_speech_timestamps(
                audio,
                self._vad_model,
                sampling_rate=self._sample_rate,
                visualize=False,
            )
            if not speech_ts:
                return None
            speech_parts = []
            for seg in speech_ts:
                start, end = seg['start'], seg['end']
                # safety bounds
                start = max(0, min(len(audio), start))
                end = max(start, min(len(audio), end))
                speech_parts.append(audio[start:end])
            if not speech_parts:
                return None
            concat = np.concatenate(speech_parts)
            # back to int16
            pcm16 = np.clip(concat * 32767, -32768, 32767).astype(np.int16)
            return pcm16.tobytes()
        except Exception as e:
            print(f"[VAD] Filtering error, using original audio: {e}")
            return pcm
