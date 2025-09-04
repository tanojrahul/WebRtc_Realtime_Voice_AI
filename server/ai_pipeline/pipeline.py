import asyncio
from typing import AsyncGenerator, List, Tuple
import numpy as np
from transformers import pipeline as hf_pipeline
from .prompts import build_qwen_messages, build_fallback_reply


class AIPipeline:
    """High-level orchestrator for streaming STT -> LLM -> TTS."""

    def __init__(self) -> None:
    # Queues
        self._audio_queue: asyncio.Queue[bytes] = asyncio.Queue()
        self._response_queue: asyncio.Queue[bytes] = asyncio.Queue()
        self._processing_task = asyncio.create_task(self._process_loop())

        # Conversation memory
        self._conversation: List[Tuple[str, str]] = []

        # Counters
        self._current_audio_bytes = 0

        # ASR (Whisper Telugu tiny)
        self._asr_model_name = "vasista22/whisper-telugu-tiny"
        self._asr_pipe = None  # set after load
        self._asr_ready = asyncio.Event()
        asyncio.create_task(self._load_asr())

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
            self._asr_pipe = hf_pipeline(
                "automatic-speech-recognition",
                model=self._asr_model_name,
                device="cpu",
            )
        finally:
            self._asr_ready.set()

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
                user_text = await self._run_stt(pcm)
                if user_text.strip():
                    self._conversation.append(("user", user_text))
                    reply_text = await self._run_llm(user_text)
                    self._conversation.append(("assistant", reply_text))
                    async for audio_bytes in self._run_tts_stream(reply_text):
                        await self._response_queue.put(audio_bytes)

            if self._current_audio_bytes >= self._bytes_per_second:
                self._current_audio_bytes = 0
                await self._response_queue.put(self._gen_tone(0.12, 523.25))

    # ---------------- STT / LLM / TTS -----------------
    async def _run_stt(self, pcm_bytes: bytes) -> str:
        if not pcm_bytes:
            return ""
        await self._asr_ready.wait()
        if self._asr_pipe is None:
            return "(ASR load failed)"
        audio_np = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        def _do_asr():
            return self._asr_pipe(audio_np, chunk_length_s=None)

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
            )

        outputs = await asyncio.to_thread(_generate)
        gen = outputs[0][len(model_inputs.input_ids[0]):]
        text = self._llm_tokenizer.decode(gen, skip_special_tokens=True).strip()
        if '</think>' in text:
            text = text.split('</think>', 1)[-1].strip()
        return text or "(empty reply)"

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
