"""Groq-powered voice session: mic -> Whisper STT -> Groq chat+tools -> Orpheus TTS."""

from __future__ import annotations

import asyncio
import inspect
import io
import json
import logging
import re
import threading
import time
import wave
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from .config import Settings
from .db import Database
from .schemas import MODALITIES
from .tools import run_tool

try:
    from groq import AsyncGroq
except Exception:  # noqa: BLE001
    AsyncGroq = None  # type: ignore[assignment]

try:
    import numpy as np
except Exception:  # noqa: BLE001
    np = None  # type: ignore[assignment]

try:
    import sounddevice as sd
except Exception:  # noqa: BLE001
    sd = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

INPUT_RATE = 16_000
INPUT_BLOCK = 1024
MAX_RECORD_SECONDS = 20
SILENCE_SECONDS = 0.9
MIN_SPEECH_SECONDS = 0.35
START_LEVEL = 0.015
SILENCE_LEVEL = 0.01
INTERRUPT_LEVEL = 0.03
MIN_PLAYBACK_SECONDS = 0.25

StateCallback = Callable[[str], None]
TranscriptCallback = Callable[[str, str], None]
LevelCallback = Callable[[float], None]
ErrorCallback = Callable[[str], None]


class VoiceUnavailableError(RuntimeError):
    """Raised when a voice session cannot be started."""


def _pcm_level(data: bytes) -> float:
    if not data:
        return 0.0
    if np is not None:
        try:
            samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
            if samples.size == 0:
                return 0.0
            rms = float(np.sqrt(np.mean(samples * samples)) / 32768.0)
            return max(0.0, min(1.0, rms))
        except Exception:  # noqa: BLE001
            return 0.0
    count = max(1, len(data) // 2)
    total = 0.0
    for i in range(0, len(data) - 1, 2):
        sample = int.from_bytes(data[i : i + 2], "little", signed=True)
        total += float(sample * sample)
    return max(0.0, min(1.0, (total / count) ** 0.5 / 32768.0))


def _wav_bytes(pcm: bytes, sample_rate: int = INPUT_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def _read_wav_pcm(data: bytes) -> tuple[bytes, int, int]:
    with wave.open(io.BytesIO(data), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        pcm = wf.readframes(wf.getnframes())
    if channels == 2:
        if np is not None:
            arr = np.frombuffer(pcm, dtype=np.int16).reshape(-1, 2).mean(axis=1).astype(np.int16)
            pcm = arr.tobytes()
        else:
            mono = bytearray()
            for i in range(0, len(pcm) - 3, 4):
                left = int.from_bytes(pcm[i : i + 2], "little", signed=True)
                right = int.from_bytes(pcm[i + 2 : i + 4], "little", signed=True)
                mono.extend(int((left + right) / 2).to_bytes(2, "little", signed=True))
            pcm = bytes(mono)
        channels = 1
    if width != 2:
        raise VoiceUnavailableError(f"Unsupported TTS sample width: {width * 8} bits")
    return pcm, rate, channels


class LiveVoiceSession:
    """Owns mic capture and a Groq STT->LLM->TTS loop."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        *,
        on_state: StateCallback | None = None,
        on_transcript: TranscriptCallback | None = None,
        on_level: LevelCallback | None = None,
        on_error: ErrorCallback | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self._on_state = on_state
        self._on_transcript = on_transcript
        self._on_level = on_level
        self._on_error = on_error

        self._state = "idle"
        self._running = False
        self._stop_event: asyncio.Event | None = None
        self._runner_task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._mic_queue: asyncio.Queue[bytes] | None = None
        self._in_stream = None
        self._out_stream = None
        self._playback = bytearray()
        self._playback_lock = threading.Lock()
        self._playback_done = threading.Event()
        self._interrupt_playback = threading.Event()
        self._focus_context = ""
        self._error: str | None = None
        self._last_level_at = 0.0
        self._history: list[dict[str, Any]] = []
        self._client: AsyncGroq | None = None
        self._mic_available = False
        self._reply_lock = asyncio.Lock()

    @property
    def active(self) -> bool:
        return self._running

    @property
    def state(self) -> str:
        return self._state

    def _set_state(self, state: str) -> None:
        if state == self._state:
            return
        self._state = state
        if self._on_state:
            try:
                self._on_state(state)
            except Exception:  # noqa: BLE001
                logger.exception("on_state callback failed")

    def _emit_transcript(self, role: str, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        if self._on_transcript:
            try:
                self._on_transcript(role, text)
            except Exception:  # noqa: BLE001
                logger.exception("on_transcript callback failed")

    def _emit_level(self, level: float) -> None:
        now = time.monotonic()
        if now - self._last_level_at < 0.05:
            return
        self._last_level_at = now
        if self._on_level:
            try:
                self._on_level(max(0.0, min(1.0, level)))
            except Exception:  # noqa: BLE001
                logger.exception("on_level callback failed")

    def _emit_error(self, message: str) -> None:
        logger.error("Voice error: %s", message)
        if self._on_error:
            try:
                self._on_error(message)
            except Exception:  # noqa: BLE001
                logger.exception("on_error callback failed")

    async def start(self, focus_context: str = "") -> None:
        if self._running:
            return
        if AsyncGroq is None:
            raise VoiceUnavailableError("groq package is not installed. Run the install step.")
        if not self.settings.has_groq_key:
            raise VoiceUnavailableError("Voice needs GROQ_API_KEY. Add it to .env and restart.")
        if sd is None or np is None:
            raise VoiceUnavailableError("sounddevice/numpy unavailable. Audio cannot start.")
        self._focus_context = focus_context.strip()
        self._error = None
        self._history = []
        self._stop_event = asyncio.Event()
        self._mic_queue = asyncio.Queue(maxsize=256)
        self._playback_done.set()
        self._interrupt_playback.clear()
        self._running = True
        self._client = AsyncGroq(api_key=self.settings.get_groq_api_key())
        self._set_state("connecting")
        self._runner_task = asyncio.create_task(self._run_session(), name="groq-voice-session")
        await asyncio.sleep(0)

    async def stop(self) -> None:
        was_running = self._running
        self._running = False
        if self._stop_event is not None:
            self._stop_event.set()
        self._interrupt_playback.set()
        self._playback_done.set()
        task = self._runner_task
        self._runner_task = None
        if task is not None:
            try:
                await asyncio.wait_for(task, timeout=10)
            except (TimeoutError, asyncio.CancelledError):
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self._close_audio()
        self._client = None
        if was_running:
            self._set_state("idle")

    async def send_text(self, text: str) -> None:
        if not text.strip() or not self._running:
            return
        asyncio.create_task(self._handle_user_text(text.strip(), speak=True))

    async def send_context(self, text: str) -> None:
        text = text.strip()
        if text:
            self._focus_context = text

    async def _run_session(self) -> None:
        try:
            self._open_audio()
            self._set_state("listening")
            if not self._mic_available:
                self._emit_transcript(
                    "system",
                    "Microphone input isn't available (Remote Desktop has no mic redirected). "
                    "Type a message below and Scout will speak its reply, or reconnect Remote "
                    "Desktop with Record from this computer enabled.",
                )
            while self._running and self._stop_event and not self._stop_event.is_set():
                if not self._mic_available:
                    await asyncio.sleep(0.2)
                    continue
                utterance = await self._capture_utterance()
                if not utterance:
                    continue
                text = await self._transcribe(utterance)
                if not text:
                    continue
                await self._handle_user_text(text, speak=True)
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # noqa: BLE001
            msg = f"Voice session failed: {type(exc).__name__}: {exc}"
            self._error = msg
            self._emit_error(msg)
            self._set_state("error")
        finally:
            self._close_audio()
            self._running = False

    def _open_audio(self) -> None:
        assert sd is not None
        self._loop = asyncio.get_running_loop()
        self._playback_done.set()

        def in_callback(indata, frames, time_info, status) -> None:  # noqa: ANN001
            if status:
                logger.debug("Mic status: %s", status)
            try:
                data = bytes(indata)
            except Exception:
                data = indata.tobytes()
            level = _pcm_level(data)
            loop = self._loop
            if loop is None:
                return
            try:
                loop.call_soon_threadsafe(self._enqueue_mic, data)
                if self._state != "speaking":
                    loop.call_soon_threadsafe(self._emit_level, level)
                elif level >= INTERRUPT_LEVEL:
                    self._interrupt_playback.set()
            except RuntimeError:
                return

        self._out_stream = sd.RawOutputStream(
            samplerate=24000,
            channels=1,
            dtype="int16",
            blocksize=1024,
            callback=self._out_callback,
        )
        self._out_stream.start()

        self._mic_available = False
        try:
            device = self._pick_input_device()
            self._in_stream = sd.RawInputStream(
                device=device,
                samplerate=INPUT_RATE,
                channels=1,
                dtype="int16",
                blocksize=INPUT_BLOCK,
                callback=in_callback,
            )
            self._in_stream.start()
            self._mic_available = True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Microphone unavailable, continuing with output only: %s", exc)
            if self._in_stream is not None:
                try:
                    self._in_stream.close()
                except Exception:
                    pass
                self._in_stream = None
            self._mic_available = False

    def _pick_input_device(self) -> int | None:
        assert sd is not None
        default_in = -1
        try:
            default_in = int(sd.default.device[0])
        except Exception:
            default_in = -1
        if default_in >= 0:
            return None
        candidates = []
        for idx, info in enumerate(sd.query_devices()):
            try:
                if int(info.get("max_input_channels", 0)) <= 0:
                    continue
            except Exception:
                continue
            host = ""
            try:
                host = str(sd.query_hostapis(int(info["hostapi"]))["name"])
            except Exception:
                pass
            priority = 0 if host == "Windows WASAPI" else (1 if host != "Windows WDM-KS" else 2)
            candidates.append((priority, idx))
        candidates.sort()
        return candidates[0][1] if candidates else None

    def _enqueue_mic(self, data: bytes) -> None:
        q = self._mic_queue
        if q is None:
            return
        try:
            q.put_nowait(data)
        except asyncio.QueueFull:
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
            try:
                q.put_nowait(data)
            except asyncio.QueueFull:
                pass

    def _out_callback(self, outdata, frames, time_info, status) -> None:  # noqa: ANN001
        needed = frames * 2
        with self._playback_lock:
            chunk = bytes(self._playback[:needed])
            del self._playback[:needed]
            remaining = len(self._playback)
        if len(chunk) < needed:
            outdata[: len(chunk)] = chunk
            outdata[len(chunk) :] = b"\x00" * (needed - len(chunk))
        else:
            outdata[:] = chunk
        if remaining <= 0:
            self._playback_done.set()
        if chunk:
            level = _pcm_level(chunk)
            loop = self._loop
            if loop is not None and level > 0:
                try:
                    loop.call_soon_threadsafe(self._emit_level, level * 0.8)
                except RuntimeError:
                    pass

    def _close_audio(self) -> None:
        for stream in (self._in_stream, self._out_stream):
            if stream is None:
                continue
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        self._in_stream = None
        self._out_stream = None
        with self._playback_lock:
            self._playback.clear()
        self._playback_done.set()

    async def _capture_utterance(self) -> bytes | None:
        if not self._mic_available or self._mic_queue is None:
            await asyncio.sleep(0.2)
            return None
        assert self._mic_queue is not None
        chunks: list[bytes] = []
        started = False
        silence = 0.0
        speech = 0.0
        total = 0.0
        block_sec = INPUT_BLOCK / INPUT_RATE
        while self._running and self._stop_event and not self._stop_event.is_set():
            if self._state == "speaking":
                await asyncio.sleep(0.05)
                while not self._mic_queue.empty():
                    try:
                        self._mic_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                continue
            try:
                data = await asyncio.wait_for(self._mic_queue.get(), timeout=0.2)
            except TimeoutError:
                continue
            level = _pcm_level(data)
            if not started:
                if level >= START_LEVEL:
                    started = True
                    speech = block_sec
                    silence = 0.0
                    total = block_sec
                    chunks.append(data)
                continue
            chunks.append(data)
            total += block_sec
            if level >= SILENCE_LEVEL:
                speech += block_sec
                silence = 0.0
            else:
                silence += block_sec
            if silence >= SILENCE_SECONDS and speech >= MIN_SPEECH_SECONDS:
                break
            if total >= MAX_RECORD_SECONDS:
                break
        if not started or not chunks or speech < MIN_SPEECH_SECONDS:
            return None
        return b"".join(chunks)

    async def _transcribe(self, pcm: bytes) -> str:
        if self._client is None:
            return ""
        wav = _wav_bytes(pcm, INPUT_RATE)
        try:
            resp = await self._client.audio.transcriptions.create(
                file=("speech.wav", wav),
                model=self.settings.stt_model,
                response_format="text",
                temperature=0,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("STT failed: %s", exc)
            self._emit_transcript("system", f"Speech-to-text failed: {type(exc).__name__}")
            return ""
        text = resp if isinstance(resp, str) else getattr(resp, "text", "")
        text = (text or "").strip()
        cleaned = re.sub(r"[^\w\s]", "", text.lower()).strip()
        boilerplate = {
            "thank you",
            "thank you very much",
            "thanks",
            "thanks for watching",
            "thank you for watching",
            "please subscribe",
            "bye",
            "you",
        }
        if cleaned in boilerplate and len(cleaned.split()) <= 4:
            return ""
        if text:
            self._emit_transcript("user", text)
        return text

    async def _build_system_prompt(self) -> str:
        recent = []
        try:
            recent = await self.db.recent_releases(8)
        except Exception:  # noqa: BLE001
            pass
        lines = [
            "You are Scout, a friendly real-time voice assistant living in a floating desktop orb.",
            "The orb watches official AI feeds for new model launches from Google/Gemini, Ollama,",
            "NVIDIA, Hugging Face, OpenAI, Anthropic and similar labs.",
            "",
            "Rules:",
            "- Speak in short, natural sentences. No markdown, no lists, no URLs in speech.",
            "- Use tools for factual claims about detected releases.",
            "- Use search_saved_releases first, then get_release_details for deeper specs.",
            "- If the user asks to check for new launches now, call trigger_manual_scan and tell them it started.",
            "- Never invent models, specs or benchmark numbers.",
            f"- Today is {datetime.now(UTC).strftime('%Y-%m-%d')} UTC.",
        ]
        if recent:
            lines.append("")
            lines.append("Recently detected launches:")
            for r in recent:
                lines.append(
                    f"- {r.provider} {r.model_name} ({r.modality}, urgency {r.urgency_score}/10): {r.summary[:180]}"
                )
        if self._focus_context:
            lines += ["", "Current focus release:", self._focus_context[:1200]]
        return "\n".join(lines)

    def _tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_saved_releases",
                    "description": "Search locally stored AI model launches by keyword, provider or modality.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Keyword like Gemini vision",
                            },
                            "modality": {
                                "type": "string",
                                "description": "One of: " + ", ".join(MODALITIES),
                            },
                            "provider": {"type": "string", "description": "Company/lab name"},
                            "limit": {"type": "integer", "description": "Max results 1-20"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_release_details",
                    "description": "Get full stored details for one release by numeric release_id.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "release_id": {"type": "integer", "description": "Numeric release id"}
                        },
                        "required": ["release_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "fetch_live_url_content",
                    "description": "Fetch readable text from a public URL.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string", "description": "Public http(s) URL"}
                        },
                        "required": ["url"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "trigger_manual_scan",
                    "description": "Start an immediate background scan for new model launches.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        ]

    async def _handle_user_text(self, text: str, speak: bool = True) -> None:
        if not text.strip() or self._client is None:
            return
        async with self._reply_lock:
            self._history.append({"role": "user", "content": text.strip()})
            self._history = self._history[-20:]
            try:
                reply = await self._generate_reply()
            except Exception as exc:  # noqa: BLE001
                logger.exception("Voice reply failed")
                self._emit_transcript("system", f"Voice reply failed: {type(exc).__name__}: {exc}")
                if self._running:
                    self._set_state("listening")
                return
            if not reply:
                if self._running:
                    self._set_state("listening")
                return
            self._history.append({"role": "assistant", "content": reply})
            self._history = self._history[-20:]
            self._emit_transcript("assistant", reply)
            if speak:
                await self._speak(reply)
            if self._running and self._state != "error":
                self._set_state("listening")

    async def _generate_reply(self) -> str:
        assert self._client is not None
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": await self._build_system_prompt()},
            *self._history[-16:],
        ]
        tools = self._tool_schemas()
        for _ in range(4):
            resp = await self._client.chat.completions.create(
                model=self.settings.chat_model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=0.4,
                max_completion_tokens=350,
            )
            msg = resp.choices[0].message
            tool_calls = getattr(msg, "tool_calls", None) or []
            if not tool_calls:
                return (msg.content or "").strip()
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )
            for tc in tool_calls:
                name = tc.function.name
                raw_args = tc.function.arguments or "{}"
                try:
                    args = json.loads(raw_args)
                except Exception:
                    args = {}
                self._emit_transcript("system", f"Using tool: {name}")
                result = await run_tool(name, args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": (
                            result
                            if isinstance(result, str)
                            else json.dumps(result, ensure_ascii=False)
                        )[:6000],
                    }
                )
        resp = await self._client.chat.completions.create(
            model=self.settings.chat_model,
            messages=messages,
            temperature=0.4,
            max_completion_tokens=300,
        )
        return (resp.choices[0].message.content or "").strip()

    def _tts_chunks(self, text: str, limit: int = 180) -> list[str]:
        text = " ".join(text.split())
        if len(text) <= limit:
            return [text] if text else []
        parts = re.split(r"(?<=[.!?])\s+", text)
        chunks: list[str] = []
        current = ""
        for part in parts:
            while len(part) > limit:
                cut = part.rfind(" ", 0, limit)
                cut = cut if cut > 40 else limit
                piece = part[:cut].strip()
                if current:
                    chunks.append(current)
                    current = ""
                chunks.append(piece)
                part = part[cut:].strip()
            if not current:
                current = part
            elif len(current) + 1 + len(part) <= limit:
                current += " " + part
            else:
                chunks.append(current)
                current = part
        if current:
            chunks.append(current)
        return chunks

    def _to_24k(self, pcm: bytes, rate: int) -> bytes:
        if rate == 24000:
            return pcm
        if np is None or not pcm:
            return pcm
        arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        new_len = int(round(len(arr) * 24000.0 / rate))
        if new_len <= 1:
            return pcm
        idx = np.linspace(0, len(arr) - 1, new_len)
        out = np.interp(idx, np.arange(len(arr)), arr).astype(np.int16)
        return out.tobytes()

    async def _speak(self, text: str) -> None:
        if not text.strip() or self._client is None:
            return
        chunks = self._tts_chunks(text)
        if not chunks:
            return
        self._set_state("speaking")
        self._interrupt_playback.clear()
        for chunk in chunks:
            if not self._running or self._interrupt_playback.is_set():
                break
            try:
                speech = await self._client.audio.speech.create(
                    model=self.settings.tts_model,
                    voice=self.settings.tts_voice or "troy",
                    input=chunk,
                    response_format="wav",
                )
                if hasattr(speech, "read"):
                    data = speech.read()
                    data = await data if inspect.isawaitable(data) else data
                    audio_bytes = bytes(data)
                elif hasattr(speech, "content"):
                    audio_bytes = bytes(speech.content)
                else:
                    audio_bytes = bytes(speech)
            except Exception as exc:  # noqa: BLE001
                logger.warning("TTS failed: %s", exc)
                msg = str(exc)
                if "model_terms_required" in msg:
                    self._emit_transcript(
                        "system",
                        "Groq text-to-speech needs one-time approval: open "
                        "https://console.groq.com/playground?model=canopylabs%2Forpheus-v1-english "
                        "in your browser and click Accept. Then send another message.",
                    )
                else:
                    self._emit_transcript("system", f"Text-to-speech error: {msg[:300]}")
                return
            try:
                pcm, rate, _channels = _read_wav_pcm(audio_bytes)
                pcm = self._to_24k(pcm, rate)
            except Exception as exc:  # noqa: BLE001
                logger.warning("TTS decode failed: %s", exc)
                continue
            if not pcm:
                continue
            await self._play_pcm(pcm, 24000)

    async def _play_pcm(self, pcm: bytes, sample_rate: int) -> None:
        if sample_rate == 24000 and self._out_stream is not None:
            with self._playback_lock:
                self._playback.extend(pcm)
                self._playback_done.clear()
            while self._running and not self._interrupt_playback.is_set():
                await asyncio.sleep(0.05)
                if self._playback_done.is_set():
                    with self._playback_lock:
                        if not self._playback:
                            break
            if self._interrupt_playback.is_set():
                with self._playback_lock:
                    self._playback.clear()
                self._playback_done.set()
            return

        def _play() -> None:
            assert sd is not None and np is not None
            data = np.frombuffer(pcm, dtype=np.int16)
            try:
                sd.play(data, samplerate=sample_rate, blocking=False)
                start = time.monotonic()
                duration = max(MIN_PLAYBACK_SECONDS, len(data) / float(sample_rate))
                while time.monotonic() - start < duration:
                    if self._interrupt_playback.is_set() or not self._running:
                        sd.stop()
                        return
                    time.sleep(0.05)
                sd.wait()
            except Exception:
                logger.exception("Playback failed")

        await asyncio.to_thread(_play)
