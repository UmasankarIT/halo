"""Application entrypoint: PySide6 + qasync bridge wiring the orb, scout and engines."""

from __future__ import annotations

import asyncio
import logging
import sys

import qasync
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QMessageBox, QSystemTrayIcon

from .chat_graph import DEFAULT_THREAD, ChatEngine
from .config import Settings, get_settings
from .db import Database
from .live_voice import LiveVoiceSession, VoiceUnavailableError
from .scout_graph import ScoutRunner, build_scout_graph
from .tools import ScanController, configure
from .ui.orb_widget import FloatingOrb, OrbState, OrbTrayIcon
from .ui.popover_panel import AssistantPopover

logger = logging.getLogger(__name__)


class AssistantController(QObject):
    """Owns the long-lived services and routes Qt signals <-> asyncio tasks."""

    scan_status = Signal(str)
    scan_started = Signal()
    scan_finished = Signal(list)
    wakeup = Signal(list)
    voice_state_changed = Signal(str)
    voice_transcript = Signal(str, str)
    voice_level_changed = Signal(float)
    voice_failed = Signal(str)

    def __init__(self, app: QApplication, settings: Settings) -> None:
        super().__init__()
        self.app = app
        self.settings = settings
        self.db = Database(settings.db_path)
        self.scan_controller = ScanController()
        self.chat = ChatEngine(settings, self.db)
        self.runner: ScoutRunner | None = None
        self.voice: LiveVoiceSession | None = None

        self.orb = FloatingOrb(margin=24)
        self.popover = AssistantPopover()
        self.tray = OrbTrayIcon(self.app)

        self._runner_task: asyncio.Task | None = None
        self._voice_task: asyncio.Task | None = None
        self._focus_release = None
        self._alarm_enabled = bool(settings.alarm_sound)
        self._voice_state = "idle"
        self._voice_requested = False
        self._shutting_down = False
        self._history_loaded = False

        self._wire_signals()

    # ------------------------------------------------------------------ wiring
    def _wire_signals(self) -> None:
        self.orb.clicked.connect(self.toggle_panel)
        self.orb.moved.connect(self._on_orb_moved)
        self.orb.scan_requested.connect(self.request_scan)
        self.orb.quit_requested.connect(self.request_quit)

        self.popover.closed_requested.connect(self.close_panel)
        self.popover.scan_requested.connect(self.request_scan)
        self.popover.voice_toggle_requested.connect(self._on_voice_toggle)
        self.popover.text_submitted.connect(self._on_text_submitted)
        self.popover.alarm_toggled.connect(self.set_alarm_enabled)
        self.popover.focus_changed.connect(self._on_focus_changed)
        self.popover.focus_cleared.connect(self._on_focus_cleared)
        self.popover.mode_changed.connect(self._on_mode_changed)

        self.tray.show_requested.connect(self.open_panel)
        self.tray.scan_requested.connect(self.request_scan)
        self.tray.alarm_toggled.connect(self.set_alarm_enabled)
        self.tray.quit_requested.connect(self.request_quit)

        self.scan_status.connect(self._handle_scan_status)
        self.scan_started.connect(self._handle_scan_started)
        self.scan_finished.connect(self._handle_scan_finished)
        self.wakeup.connect(self._handle_wakeup)
        self.voice_state_changed.connect(self._handle_voice_state)
        self.voice_transcript.connect(self._handle_voice_transcript)
        self.voice_level_changed.connect(self._handle_voice_level)
        self.voice_failed.connect(self._handle_voice_error)

    # ------------------------------------------------------------------- start
    async def start(self) -> None:
        self.settings.ensure_dirs()
        await self.db.connect()
        await self.db.init_schema()
        configure(self.db, self.scan_controller)

        try:
            await self.chat.start()
        except Exception as exc:  # noqa: BLE001 - chat is optional
            logger.exception("Chat engine failed to start")
            self.popover.set_status(f"Text chat unavailable: {type(exc).__name__}")

        self._build_runner()
        await self._load_initial_state()

        self.orb.set_alarm_enabled(self._alarm_enabled)
        self.popover.set_alarm_enabled(self._alarm_enabled)
        self.tray.set_alarm_enabled(self._alarm_enabled)
        if QSystemTrayIcon.isSystemTrayAvailable():
            self.tray.show()

        self.orb.show()
        if not self.settings.has_groq_key:
            self.popover.set_status("Monitoring only — add GROQ_API_KEY for AI chat + voice")

        self._runner_task = asyncio.create_task(
            self.runner.run_forever() if self.runner else asyncio.sleep(3600),
            name="scout-runner",
        )
        logger.info("Halo started")

    def _build_runner(self) -> None:
        graph = build_scout_graph(self.settings, self.db, on_wakeup=self.wakeup.emit)
        self.runner = ScoutRunner(
            self.settings,
            self.db,
            self.scan_controller,
            graph,
            on_status=self.scan_status.emit,
            on_scan_started=self.scan_started.emit,
            on_scan_result=self.scan_finished.emit,
        )

    async def _load_initial_state(self) -> None:
        releases = await self.db.recent_releases(20)
        self.popover.set_alerts([r.to_public_dict() for r in releases])
        unread = await self.db.unread_count()
        self.orb.set_unread(unread)
        if unread:
            self.orb.set_state(OrbState.ALERT)
        pairs = await self.chat.history(DEFAULT_THREAD, 20)
        self.popover.load_chat_history(pairs)
        self._history_loaded = True
        self.popover.set_status(
            "Watching Google / Ollama / NVIDIA / Hugging Face / OpenAI / Anthropic"
        )

    # -------------------------------------------------------------------- panel
    def toggle_panel(self) -> None:
        if self.popover.isVisible():
            self.close_panel()
        else:
            self.open_panel()

    def open_panel(self) -> None:
        if self._shutting_down:
            return
        self._position_popover()
        self.popover.show()
        self.popover.raise_()
        self.popover.activateWindow()
        asyncio.create_task(self._mark_read())

    def close_panel(self) -> None:
        self.popover.hide()
        if self.voice is not None and self.voice.active:
            asyncio.create_task(self._stop_voice())
        if self._voice_state in {"idle", "error"}:
            self.orb.set_state(OrbState.IDLE)

    async def _mark_read(self) -> None:
        try:
            await self.db.mark_all_read()
        except Exception:  # noqa: BLE001
            logger.exception("Could not mark releases read")
        self.orb.set_unread(0)
        if self.orb.state == OrbState.ALERT:
            self.orb.set_state(OrbState.IDLE)
        await self._refresh_alerts()

    def _position_popover(self) -> None:
        screen = self.orb.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        height = min(562, max(360, geo.height() - 48))
        self.popover.resize(382, height)
        width = self.popover.width()
        x = self.orb.x() + self.orb.width() // 2 - width // 2
        y = self.orb.y() - height - 10
        x = max(geo.left() + 8, min(x, geo.right() - width - 8))
        if y < geo.top() + 8:
            y = min(self.orb.y() + self.orb.height() + 10, geo.bottom() - height - 8)
        self.popover.move(x, y)

    def _on_orb_moved(self, _pos) -> None:
        if self.popover.isVisible():
            self._position_popover()

    # -------------------------------------------------------------------- scan
    def request_scan(self) -> None:
        if self._shutting_down:
            return
        self.popover.set_scanning(True)
        self.popover.set_status("Manual scan queued…")
        self.scan_controller.request_scan()

    def _handle_scan_status(self, message: str) -> None:
        self.popover.set_status(message)

    def _handle_scan_started(self) -> None:
        self.popover.set_scanning(True)
        self.popover.set_status_color("#fbbf24")

    def _handle_scan_finished(self, releases: list) -> None:
        self.popover.set_scanning(False)
        self.popover.set_status_color("#38bdf8")
        asyncio.create_task(self._refresh_alerts())

    async def _refresh_alerts(self) -> None:
        try:
            releases = await self.db.recent_releases(20)
            unread = await self.db.unread_count()
        except Exception:  # noqa: BLE001
            logger.exception("Could not refresh alerts strip")
            return
        self.popover.set_alerts([r.to_public_dict() for r in releases])
        self.orb.set_unread(unread)

    def _handle_wakeup(self, releases: list) -> None:
        if not releases:
            return
        self.orb.set_state(OrbState.ALERT)
        self.orb.set_unread(max(1, len(releases)))
        if self._alarm_enabled:
            self.orb.play_chime()
        first = releases[0]
        detail = f"{first.provider}: {first.model_name}"
        if len(releases) > 1:
            detail += f"  (+{len(releases) - 1} more)"
        self.tray.notify("New AI model launch", detail)
        self.popover.set_status(f"Alert: {detail}")
        asyncio.create_task(self._refresh_alerts())

    # ------------------------------------------------------------------- alarm
    def set_alarm_enabled(self, enabled: bool) -> None:
        self._alarm_enabled = bool(enabled)
        self.orb.set_alarm_enabled(self._alarm_enabled)
        self.popover.set_alarm_enabled(self._alarm_enabled)
        self.tray.set_alarm_enabled(self._alarm_enabled)
        if not self._alarm_enabled:
            self.orb.stop_chime()

    # ------------------------------------------------------------------- voice
    def _on_voice_toggle(self, started: bool) -> None:
        if self._shutting_down:
            return
        self._voice_requested = bool(started)
        if started:
            if self.voice is not None and self.voice.active:
                return
            self._voice_task = asyncio.create_task(self._start_voice())
        else:
            self._voice_task = asyncio.create_task(self._stop_voice())

    async def _start_voice(self) -> None:
        if self._shutting_down or not self._voice_requested:
            return
        if not self.settings.has_groq_key:
            self.voice_failed.emit("Voice needs GROQ_API_KEY. Add it to .env and restart the orb.")
            return
        self.popover.clear_transcript()
        self.popover.append_transcript("system", "Starting voice session...")
        session = LiveVoiceSession(
            self.settings,
            self.db,
            on_state=self.voice_state_changed.emit,
            on_transcript=self.voice_transcript.emit,
            on_level=self.voice_level_changed.emit,
            on_error=self.voice_failed.emit,
        )
        self.voice = session
        try:
            await session.start(self._focus_context())
        except VoiceUnavailableError as exc:
            if self.voice is session:
                self.voice = None
            self.voice_failed.emit(str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected voice start failure")
            if self.voice is session:
                self.voice = None
            self.voice_failed.emit(f"Could not start voice: {type(exc).__name__}: {exc}")
            return
        if not self._voice_requested or self._shutting_down:
            await session.stop()
            if self.voice is session:
                self.voice = None
            return

    async def _stop_voice(self) -> None:
        self._voice_requested = False
        voice = self.voice
        self.voice = None
        if voice is not None:
            try:
                await voice.stop()
            except Exception:  # noqa: BLE001
                logger.exception("Error stopping live voice")
        if self._voice_state not in {"idle", "error"}:
            self._voice_state = "idle"
            self.popover.set_voice_state("idle")
        if self.orb.state in (OrbState.LISTENING, OrbState.SPEAKING):
            self.orb.set_state(OrbState.IDLE)

    def _handle_voice_state(self, state: str) -> None:
        self._voice_state = state
        self.popover.set_voice_state(state)
        if state == "listening":
            self.orb.set_state(OrbState.LISTENING)
            self.popover.break_transcript_turn()
        elif state == "speaking":
            self.orb.set_state(OrbState.SPEAKING)
        elif state == "connecting":
            self.orb.set_state(OrbState.IDLE)
        elif state in {"idle", "error"}:
            if self.orb.state in (OrbState.LISTENING, OrbState.SPEAKING):
                self.orb.set_state(OrbState.IDLE)

    def _handle_voice_transcript(self, role: str, text: str) -> None:
        self.popover.append_transcript(role, text)

    def _handle_voice_level(self, level: float) -> None:
        self.popover.voice_level(level)
        self.orb.set_level(level)

    def _handle_voice_error(self, message: str) -> None:
        self.popover.voice_error(message)
        self.orb.set_state(OrbState.IDLE)
        self._voice_state = "error"

    def _on_mode_changed(self, mode: str) -> None:
        if mode == "text":
            if self.voice is not None and self.voice.active:
                asyncio.create_task(self._stop_voice())
            self.popover.focus_chat_input()

    # -------------------------------------------------------------------- chat
    def _on_text_submitted(self, text: str) -> None:
        if self.popover.current_mode == "voice":
            asyncio.create_task(self._run_voice_text(text))
            return
        asyncio.create_task(self._run_chat(text))

    async def _run_voice_text(self, text: str) -> None:
        if self.voice is None or not self.voice.active:
            self._on_voice_toggle(True)
        for _ in range(50):
            if self.voice is not None and self.voice.active:
                await asyncio.sleep(0.2)
                break
            await asyncio.sleep(0.1)
        voice = self.voice
        if voice is None or not voice.active:
            self.popover.voice_error("Voice session could not start. Check GROQ_API_KEY.")
            return
        await voice.send_text(text)

    async def _run_chat(self, text: str) -> None:
        self.popover.chat_begin()
        try:
            if not self.chat.available:
                raise RuntimeError(
                    "Text chat needs GROQ_API_KEY. Add it to .env and restart the orb."
                )
            async for token in self.chat.stream(
                text,
                thread_id=DEFAULT_THREAD,
                focus=self._focus_context(),
            ):
                self.popover.chat_chunk(token)
        except Exception as exc:  # noqa: BLE001 - shown in the bubble
            logger.exception("Chat turn failed")
            self.popover.chat_error(f"Chat error: {exc}")
            return
        self.popover.chat_end()

    # ------------------------------------------------------------------- focus
    def _focus_context(self) -> str:
        if self._focus_release is None:
            return ""
        return (
            "The user is focused on this release; answer follow-ups about it:\n"
            + self._focus_release.context_block()
        )

    def _on_focus_changed(self, release_id: int) -> None:
        asyncio.create_task(self._load_focus(release_id))

    async def _load_focus(self, release_id: int) -> None:
        try:
            release = await self.db.get_release(int(release_id))
        except Exception:  # noqa: BLE001
            logger.exception("Could not load focused release")
            return
        if release is None:
            return
        self._focus_release = release
        if self.voice is not None and self.voice.active:
            try:
                await self.voice.send_context(
                    "Conversation focus changed. The user selected this release:\n"
                    + release.context_block()
                )
            except Exception:  # noqa: BLE001
                logger.exception("Could not send focus context to live session")
        self.popover.append_transcript(
            "system", f"Focused on {release.provider} — {release.model_name}"
        )

    def _on_focus_cleared(self) -> None:
        self._focus_release = None

    # -------------------------------------------------------------------- quit
    def request_quit(self) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True
        asyncio.create_task(self._shutdown())

    async def _shutdown(self) -> None:
        logger.info("Shutting down Halo")
        try:
            if self.runner is not None:
                self.runner.stop()
            if self._runner_task is not None:
                self._runner_task.cancel()
                await asyncio.gather(self._runner_task, return_exceptions=True)
                self._runner_task = None
            await self._stop_voice()
            await self.chat.close()
            await self.db.close()
        except Exception:  # noqa: BLE001
            logger.exception("Error during shutdown")
        finally:
            try:
                self.tray.hide()
            except Exception:  # noqa: BLE001
                pass
            self.popover.hide()
            self.orb.hide()
            self.app.quit()


def main() -> int:
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    try:
        settings.ensure_dirs()
    except Exception:  # noqa: BLE001
        logger.exception("Could not create data directory")

    app = QApplication(sys.argv)
    app.setApplicationName("Halo")
    app.setApplicationDisplayName("Halo")
    app.setQuitOnLastWindowClosed(False)

    loop = qasync.QEventLoop(app)
    asyncio.set_event_loop(loop)

    controller = AssistantController(app, settings)

    async def boot() -> None:
        try:
            await controller.start()
        except Exception as exc:  # noqa: BLE001 - fail loudly on startup
            logger.exception("Startup failed")
            QMessageBox.critical(None, "Halo", f"Startup failed:\n{exc}")
            app.quit()

    loop.create_task(boot())
    try:
        with loop:
            loop.run_forever()
    finally:
        asyncio.set_event_loop(None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
