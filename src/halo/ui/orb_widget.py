"""Floating bottom-right animated orb widget and system tray controller."""

from __future__ import annotations

import math
import struct
import tempfile
import wave
from enum import StrEnum
from pathlib import Path

from PySide6.QtCore import (
    Property,
    QEasingCurve,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRectF,
    Qt,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QFont,
    QGuiApplication,
    QIcon,
    QPainter,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtMultimedia import QSoundEffect
from PySide6.QtWidgets import QMenu, QSystemTrayIcon, QWidget


class OrbState(StrEnum):
    IDLE = "idle"
    ALERT = "alert"
    LISTENING = "listening"
    SPEAKING = "speaking"


ORB_DIAMETER = 64
GLOW_MARGIN = 16
WIDGET_SIZE = ORB_DIAMETER + GLOW_MARGIN * 2
DOCK_MARGIN = 24

_STATE_COLORS: dict[OrbState, tuple[str, str]] = {
    OrbState.IDLE: ("#67e8f9", "#0284c7"),
    OrbState.ALERT: ("#fcd34d", "#dc2626"),
    OrbState.LISTENING: ("#86efac", "#0d9488"),
    OrbState.SPEAKING: ("#d8b4fe", "#7c3aed"),
}

_STATE_DURATION: dict[OrbState, int] = {
    OrbState.IDLE: 2600,
    OrbState.ALERT: 720,
    OrbState.LISTENING: 1300,
    OrbState.SPEAKING: 950,
}


def _chime_path() -> Path:
    return Path(tempfile.gettempdir()) / "halo_wake_chime.wav"


def ensure_chime_file() -> Path:
    """Synthesize a short two-tone wake chime once and cache it on disk."""
    path = _chime_path()
    if path.exists() and path.stat().st_size > 44:
        return path
    sample_rate = 44100
    duration = 1.25
    notes = ((880.0, 0.0, 0.30), (1108.73, 0.18, 0.32), (1479.98, 0.38, 0.62))
    total = int(sample_rate * duration)
    frames = bytearray()
    for index in range(total):
        t = index / sample_rate
        sample = 0.0
        for freq, start, length in notes:
            if start <= t < start + length:
                local = t - start
                attack = min(1.0, local / 0.012)
                release = max(0.0, 1.0 - local / length) ** 0.45
                env = attack * release * math.exp(-2.6 * local)
                sample += (
                    0.32
                    * env
                    * (
                        math.sin(2 * math.pi * freq * local)
                        + 0.35 * math.sin(4 * math.pi * freq * local)
                    )
                )
        value = int(max(-1.0, min(1.0, sample)) * 32767 * 0.75)
        frames.extend(struct.pack("<h", value))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(bytes(frames))
    return path


def _draw_tray_icon(size: int = 64) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    center = QRectF(6, 6, size - 12, size - 12).center()
    gradient = QRadialGradient(center, (size - 12) / 2)
    gradient.setColorAt(0.0, QColor("#7dd3fc"))
    gradient.setColorAt(0.55, QColor("#0ea5e9"))
    gradient.setColorAt(1.0, QColor("#075985"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(gradient)
    painter.drawEllipse(QRectF(6, 6, size - 12, size - 12))
    painter.setPen(QPen(QColor(255, 255, 255, 70), 2))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawEllipse(QRectF(10, 10, size - 20, size - 20))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(255, 255, 255, 220))
    painter.drawEllipse(QRectF(size / 2 - 4, size / 2 - 4, 8, 8))
    painter.end()
    return QIcon(pixmap)


class FloatingOrb(QWidget):
    """Always-on-top 64px orb that docked to the bottom-right with animated states."""

    clicked = Signal()
    moved = Signal(QPoint)
    scan_requested = Signal()
    quit_requested = Signal()

    def __init__(self, parent: QWidget | None = None, margin: int = DOCK_MARGIN) -> None:
        super().__init__(
            parent,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFixedSize(WIDGET_SIZE, WIDGET_SIZE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setWindowTitle("Halo")
        self.setToolTip("Scout — click to open the assistant")

        self._margin = margin
        self._state = OrbState.IDLE
        self._pulse = 0.0
        self._level = 0.0
        self._unread = 0
        self._hover = False
        self._alarm_enabled = True
        self._press_global: QPoint | None = None
        self._drag_origin: QPoint | None = None
        self._dragging = False
        self._sound: QSoundEffect | None = None

        self._animation = QPropertyAnimation(self, b"pulse", self)
        self._animation.setStartValue(0.0)
        self._animation.setEndValue(1.0)
        self._animation.setLoopCount(-1)
        self._animation.setEasingCurve(QEasingCurve.Type.InOutSine)
        self._apply_animation()

        self._decay_timer = QTimer(self)
        self._decay_timer.setInterval(33)
        self._decay_timer.timeout.connect(self._decay_level)
        self._decay_timer.start()

        self.dock_bottom_right()

    # --------------------------------------------------------------- properties
    def _get_pulse(self) -> float:
        return self._pulse

    def _set_pulse(self, value: float) -> None:
        self._pulse = float(value)
        self.update()

    pulse = Property(float, _get_pulse, _set_pulse)

    @property
    def state(self) -> OrbState:
        return self._state

    def set_state(self, state: OrbState | str) -> None:
        try:
            new_state = state if isinstance(state, OrbState) else OrbState(str(state))
        except ValueError:
            new_state = OrbState.IDLE
        if new_state == self._state:
            return
        self._state = new_state
        self._animation.stop()
        self._pulse = 0.0
        self._apply_animation()
        self.update()

    def _apply_animation(self) -> None:
        self._animation.setDuration(_STATE_DURATION[self._state])
        easing = (
            QEasingCurve.Type.InOutQuad
            if self._state == OrbState.ALERT
            else QEasingCurve.Type.InOutSine
        )
        self._animation.setEasingCurve(easing)
        self._animation.start()

    def set_level(self, level: float) -> None:
        self._level = max(self._level, max(0.0, min(1.0, float(level))))

    def _decay_level(self) -> None:
        if self._level > 0.001:
            self._level *= 0.90
            self.update()

    def set_unread(self, count: int) -> None:
        self._unread = max(0, int(count))
        self.update()

    def set_alarm_enabled(self, enabled: bool) -> None:
        self._alarm_enabled = bool(enabled)
        if not self._alarm_enabled:
            self.stop_chime()

    # ---------------------------------------------------------------- geometry
    def _available_geometry(self):
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            return None
        return screen.availableGeometry()

    def dock_bottom_right(self) -> None:
        geometry = self._available_geometry()
        if geometry is None:
            return
        x = geometry.right() - self.width() - self._margin + 1
        y = geometry.bottom() - self.height() - self._margin + 1
        self.move(QPoint(x, y))

    def _snap(self) -> None:
        geometry = self._available_geometry()
        if geometry is None:
            return
        x = self.x()
        y = self.y()
        right_edge = geometry.right() - self.width() + 1
        bottom_edge = geometry.bottom() - self.height() + 1
        near_right = right_edge - x <= 90
        near_bottom = bottom_edge - y <= 90
        if near_right:
            x = right_edge - self._margin + 0
        if near_bottom:
            y = bottom_edge - self._margin + 0
        x = max(geometry.left(), min(x, right_edge))
        y = max(geometry.top(), min(y, bottom_edge))
        self.move(QPoint(x, y))
        self.moved.emit(self.pos())

    def moveEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().moveEvent(event)
        if not self._dragging:
            self.moved.emit(self.pos())

    # ------------------------------------------------------------------- input
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_global = event.globalPosition().toPoint()
            self._drag_origin = self.pos()
            self._dragging = False
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._press_global is not None and event.buttons() & Qt.MouseButton.LeftButton:
            delta = event.globalPosition().toPoint() - self._press_global
            if not self._dragging and delta.manhattanLength() > 4:
                self._dragging = True
            if self._dragging and self._drag_origin is not None:
                self.move(self._drag_origin + delta)
                event.accept()
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            was_dragging = self._dragging
            self._press_global = None
            self._drag_origin = None
            self._dragging = False
            if was_dragging:
                self._snap()
            else:
                self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        menu = QMenu(self)
        open_action = menu.addAction("Open assistant")
        scan_action = menu.addAction("Scan now")
        menu.addSeparator()
        quit_action = menu.addAction("Quit")
        chosen = menu.exec(event.globalPos())
        if chosen is open_action:
            self.clicked.emit()
        elif chosen is scan_action:
            self.scan_requested.emit()
        elif chosen is quit_action:
            self.quit_requested.emit()

    # ------------------------------------------------------------------- audio
    def _ensure_sound(self) -> QSoundEffect | None:
        if self._sound is not None:
            return self._sound
        try:
            path = ensure_chime_file()
            sound = QSoundEffect(self)
            sound.setSource(QUrl.fromLocalFile(str(path)))
            sound.setVolume(0.7)
            self._sound = sound
        except Exception:  # noqa: BLE001 - chime is best effort
            self._sound = None
        return self._sound

    def play_chime(self) -> None:
        if not self._alarm_enabled:
            return
        sound = self._ensure_sound()
        if sound is not None:
            sound.play()

    def stop_chime(self) -> None:
        if self._sound is not None:
            self._sound.stop()

    # ------------------------------------------------------------------- paint
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        try:
            self._paint_orb(painter)
        finally:
            painter.end()

    def _paint_orb(self, painter: QPainter) -> None:
        rect = QRectF(GLOW_MARGIN, GLOW_MARGIN, ORB_DIAMETER, ORB_DIAMETER)
        center = rect.center()
        radius = ORB_DIAMETER / 2
        pulse = self._pulse
        level = (
            max(self._level, 0.0) if self._state in (OrbState.LISTENING, OrbState.SPEAKING) else 0.0
        )
        bright_hex, deep_hex = _STATE_COLORS[self._state]
        bright = QColor(bright_hex)
        deep = QColor(deep_hex)
        breathing = 0.5 - 0.5 * math.cos(pulse * 2 * math.pi)

        # Soft ambient glow.
        glow_radius = radius + 12 + breathing * 6 + (4 if self._hover else 0)
        glow = QRadialGradient(center, glow_radius)
        alpha = 70 + int(55 * breathing) + (20 if self._hover else 0)
        glow.setColorAt(0.52, QColor(bright.red(), bright.green(), bright.blue(), alpha))
        glow.setColorAt(0.78, QColor(bright.red(), bright.green(), bright.blue(), alpha // 3))
        glow.setColorAt(1.0, QColor(bright.red(), bright.green(), bright.blue(), 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(glow))
        painter.drawEllipse(center, glow_radius, glow_radius)

        # Alert: urgent expanding rings.
        if self._state == OrbState.ALERT:
            for offset in (0.0, 0.5):
                progress = (pulse + offset) % 1.0
                ring_radius = radius + 3 + progress * 12
                ring_color = QColor(239, 68, 68, int(190 * (1.0 - progress)))
                painter.setPen(QPen(ring_color, 2.2))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(center, ring_radius, ring_radius)

        # Body.
        scale = 1.0
        if self._state == OrbState.ALERT:
            scale = 1.0 + 0.035 * breathing
        elif self._state == OrbState.IDLE:
            scale = 1.0 + 0.02 * breathing
        body_radius = radius * scale
        body = QRadialGradient(center - QPointF(radius * 0.25, radius * 0.3), body_radius * 1.4)
        body.setColorAt(0.0, bright)
        body.setColorAt(0.55, QColor(deep).lighter(120))
        body.setColorAt(1.0, QColor(deep).darker(165))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(body))
        painter.drawEllipse(center, body_radius, body_radius)

        # Rim light.
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(255, 255, 255, 60), 1.4))
        painter.drawArc(
            QRectF(
                center.x() - body_radius + 2,
                center.y() - body_radius + 2,
                (body_radius - 2) * 2,
                (body_radius - 2) * 2,
            ),
            30 * 16,
            140 * 16,
        )

        # State decorations inside the orb.
        if self._state == OrbState.ALERT:
            self._paint_alert_icon(painter, center, pulse)
        elif self._state == OrbState.LISTENING:
            self._paint_listening(painter, center, level, pulse)
        elif self._state == OrbState.SPEAKING:
            self._paint_speaking(painter, center, level, pulse)
        else:
            self._paint_idle(painter, center, breathing)

        # Unread badge.
        if self._unread > 0:
            self._paint_badge(painter, rect)

    def _paint_idle(self, painter: QPainter, center, breathing: float) -> None:
        radius = 3.2 + breathing * 1.4
        halo = QRadialGradient(center, radius * 3)
        halo.setColorAt(0.0, QColor(255, 255, 255, 110))
        halo.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(halo))
        painter.drawEllipse(center, radius * 3, radius * 3)
        painter.setBrush(QColor(255, 255, 255, 225))
        painter.drawEllipse(center, radius, radius)

    def _paint_alert_icon(self, painter: QPainter, center, pulse: float) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255, 235))
        bar = QRectF(center.x() - 2.4, center.y() - 10, 4.8, 12)
        painter.drawRoundedRect(bar, 2.4, 2.4)
        dot_radius = 2.4 + 0.6 * abs(math.sin(pulse * math.pi))
        painter.drawEllipse(QPoint(int(center.x()), int(center.y() + 8)), dot_radius, dot_radius)

    def _paint_listening(self, painter: QPainter, center, level: float, pulse: float) -> None:
        # Reactive arc ring.
        painter.setBrush(Qt.BrushStyle.NoBrush)
        pen = QPen(QColor(255, 255, 255, int(120 + 100 * level)), 1.8 + level * 3.4)
        painter.setPen(pen)
        ring_rect = QRectF(
            center.x() - (ORB_DIAMETER / 2 - 3.5),
            center.y() - (ORB_DIAMETER / 2 - 3.5),
            (ORB_DIAMETER / 2 - 3.5) * 2,
            (ORB_DIAMETER / 2 - 3.5) * 2,
        )
        start = int(-90 * 16 + pulse * 360 * 16 / 2)
        painter.drawArc(ring_rect, start, 110 * 16)
        painter.drawArc(ring_rect, start + 180 * 16, 110 * 16)

        # Simple mic glyph.
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255, 235))
        painter.drawRoundedRect(QRectF(center.x() - 3, center.y() - 10, 6, 11), 3, 3)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(255, 255, 255, 225), 1.7))
        painter.drawArc(QRectF(center.x() - 6.5, center.y() - 6, 13, 12), 180 * 16, 180 * 16)
        painter.drawLine(
            QPoint(int(center.x()), int(center.y() + 6)),
            QPoint(int(center.x()), int(center.y() + 9)),
        )

    def _paint_speaking(self, painter: QPainter, center, level: float, pulse: float) -> None:
        painter.setBrush(Qt.BrushStyle.NoBrush)
        spin = pulse * 360
        for index in range(2):
            ring_radius = ORB_DIAMETER / 2 - 4 - index * 3
            rect = QRectF(
                center.x() - ring_radius,
                center.y() - ring_radius,
                ring_radius * 2,
                ring_radius * 2,
            )
            color = QColor(255, 255, 255, 110 - index * 40)
            painter.setPen(QPen(color, 1.4))
            painter.drawArc(rect, int(spin * 16) * (1 if index == 0 else -1), 70 * 16)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255, 235))
        bar_count = 5
        bar_width = 3.2
        gap = 2.6
        total_width = bar_count * bar_width + (bar_count - 1) * gap
        start_x = center.x() - total_width / 2
        for index in range(bar_count):
            wave = 0.5 + 0.5 * math.sin(pulse * 2 * math.pi + index * 0.9)
            height = 4 + wave * (7 + level * 12)
            x = start_x + index * (bar_width + gap)
            painter.drawRoundedRect(
                QRectF(x, center.y() - height / 2, bar_width, height),
                bar_width / 2,
                bar_width / 2,
            )

    def _paint_badge(self, painter: QPainter, rect: QRectF) -> None:
        radius = 8.0
        center = QPoint(int(rect.right() - 2), int(rect.top() + 4))
        painter.setPen(QPen(QColor(15, 23, 42, 220), 1.6))
        painter.setBrush(QColor("#ef4444"))
        painter.drawEllipse(center, radius, radius)
        painter.setPen(QColor(255, 255, 255))
        font = QFont("Segoe UI", 7)
        font.setBold(True)
        painter.setFont(font)
        text = "9+" if self._unread > 9 else str(self._unread)
        painter.drawText(
            QRectF(center.x() - radius, center.y() - radius, radius * 2, radius * 2),
            Qt.AlignmentFlag.AlignCenter,
            text,
        )


class OrbTrayIcon(QSystemTrayIcon):
    """System tray companion for the orb with show / scan / alarm / quit actions."""

    show_requested = Signal()
    scan_requested = Signal()
    alarm_toggled = Signal(bool)
    quit_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(_draw_tray_icon(), parent)
        self.setToolTip("Halo — AI launch scout")
        menu = QMenu()
        self._open_action: QAction = menu.addAction("Open assistant")
        self._scan_action: QAction = menu.addAction("Scan now")
        menu.addSeparator()
        self._alarm_action: QAction = menu.addAction("Alarm sound")
        self._alarm_action.setCheckable(True)
        self._alarm_action.setChecked(True)
        menu.addSeparator()
        self._quit_action: QAction = menu.addAction("Quit")
        self.setContextMenu(menu)

        self._open_action.triggered.connect(self.show_requested.emit)
        self._scan_action.triggered.connect(self.scan_requested.emit)
        self._quit_action.triggered.connect(self.quit_requested.emit)
        self._alarm_action.toggled.connect(self.alarm_toggled.emit)
        self.activated.connect(self._on_activated)

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.show_requested.emit()

    def set_alarm_enabled(self, enabled: bool) -> None:
        if self._alarm_action.isChecked() == enabled:
            return
        self._alarm_action.blockSignals(True)
        self._alarm_action.setChecked(enabled)
        self._alarm_action.blockSignals(False)

    def notify(self, title: str, message: str) -> None:
        try:
            self.showMessage(
                title,
                message,
                QSystemTrayIcon.MessageIcon.Information,
                6000,
            )
        except Exception:  # noqa: BLE001 - tray notifications are optional
            pass
