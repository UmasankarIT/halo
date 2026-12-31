"""Glassmorphic assistant popover: live voice transcript + streaming markdown chat."""

from __future__ import annotations

import math
from typing import Any

from PySide6.QtCore import (
    QEasingCurve,
    QPropertyAnimation,
    QRectF,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QKeySequence,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QShortcut,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

MODALITY_COLORS = {
    "llm": "#38bdf8",
    "vision": "#f472b6",
    "speech": "#34d399",
    "embedding": "#a78bfa",
    "multimodal": "#fbbf24",
    "other": "#94a3b8",
}

_QSS = """
QLabel { color: #e2e8f0; font-size: 11px; }
QLabel#titleLabel { color: #f8fafc; font-size: 14px; font-weight: 700; }
QLabel#statusLabel { color: #94a3b8; font-size: 10px; }
QLabel#sectionLabel { color: #64748b; font-size: 9px; font-weight: 700; }
QLabel#hintLabel { color: #64748b; font-size: 9px; }
QLabel#countLabel { color: #64748b; font-size: 10px; }
QLabel#voiceStatus { color: #cbd5e1; font-size: 11px; }
QLabel#voiceStatusError { color: #fca5a5; font-size: 11px; }
QLabel#focusLabel { color: #e9d5ff; font-size: 10px; font-weight: 600; }
QLabel#userBubble {
    background: rgba(45, 212, 191, 0.16);
    border: 1px solid rgba(45, 212, 191, 0.32);
    border-radius: 10px;
    padding: 8px 10px;
    color: #ecfeff;
    font-size: 11px;
}
QLabel#systemBubble { color: #64748b; font-size: 9px; }
QTextBrowser#assistantBubble {
    background: rgba(56, 189, 248, 0.10);
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 10px;
    color: #e2e8f0;
    font-size: 11px;
}
QTextBrowser#assistantBubble QScrollBar:vertical { width: 0px; }
QPushButton#iconButton {
    color: #94a3b8;
    background: rgba(148, 163, 184, 0.08);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 8px;
    padding: 4px 8px;
    font-size: 10px;
}
QPushButton#iconButton:hover { color: #e2e8f0; background: rgba(148, 163, 184, 0.18); }
QPushButton#iconButton:checked { color: #fbbf24; border-color: rgba(251, 191, 36, 0.55); }
QPushButton#modeButton {
    color: #94a3b8;
    background: rgba(148, 163, 184, 0.10);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 10px;
    padding: 5px 12px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#modeButton:hover { color: #e2e8f0; }
QPushButton#modeButton:checked {
    color: #e0f2fe;
    background: rgba(56, 189, 248, 0.22);
    border-color: rgba(56, 189, 248, 0.65);
}
QPushButton#scanButton {
    color: #bae6fd;
    background: rgba(14, 165, 233, 0.16);
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 9px;
    padding: 5px 10px;
    font-size: 10px;
    font-weight: 600;
}
QPushButton#scanButton:hover { background: rgba(14, 165, 233, 0.28); }
QPushButton#scanButton:disabled { color: #64748b; background: rgba(148, 163, 184, 0.08); }
QPushButton#primaryButton {
    color: #f0f9ff;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #0ea5e9, stop:1 #0284c7);
    border: 1px solid rgba(125, 211, 252, 0.55);
    border-radius: 10px;
    padding: 7px 14px;
    font-size: 11px;
    font-weight: 700;
}
QPushButton#primaryButton:hover { background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #38bdf8, stop:1 #0ea5e9); }
QPushButton#primaryButton:checked {
    background: rgba(239, 68, 68, 0.22);
    border-color: rgba(239, 68, 68, 0.55);
    color: #fecaca;
}
QPushButton#primaryButton:disabled { color: #64748b; background: rgba(148, 163, 184, 0.10); }
QLineEdit#chatInput {
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 10px;
    padding: 8px 10px;
    color: #f1f5f9;
    selection-background-color: rgba(56, 189, 248, 0.45);
    font-size: 11px;
}
QLineEdit#chatInput:focus { border-color: rgba(56, 189, 248, 0.65); }
QFrame#focusBanner {
    background: rgba(168, 85, 247, 0.14);
    border: 1px solid rgba(168, 85, 247, 0.38);
    border-radius: 10px;
}
QPushButton#focusClear {
    color: #d8b4fe;
    background: transparent;
    border: none;
    font-size: 12px;
    padding: 0px;
}
QPushButton#focusClear:hover { color: #f5d0fe; }
QScrollArea { background: transparent; border: none; }
QScrollArea > QWidget > QWidget { background: transparent; }
QScrollBar:vertical { background: transparent; width: 5px; margin: 0px; }
QScrollBar::handle:vertical { background: rgba(148, 163, 184, 0.35); border-radius: 2px; min-height: 20px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
QScrollBar:horizontal { background: transparent; height: 5px; }
QScrollBar::handle:horizontal { background: rgba(148, 163, 184, 0.30); border-radius: 2px; min-width: 20px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; }
QToolTip {
    background: #0f172a;
    color: #e2e8f0;
    border: 1px solid rgba(148, 163, 184, 0.35);
    padding: 5px;
}
"""


def _font(size: int, weight: int = 400) -> QFont:
    font = QFont("Segoe UI", size)
    font.setWeight(QFont.Weight(weight))
    return font


def _rgba(hex_color: str, alpha: int) -> str:
    color = QColor(hex_color)
    return f"rgba({color.red()}, {color.green()}, {color.blue()}, {alpha / 255:.3f})"


class AlertPill(QFrame):
    """Compact clickable pill showing one detected model launch."""

    clicked = Signal(int)

    def __init__(self, release: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.release = release
        self._release_id = int(release.get("id") or 0)
        self.setObjectName("alertPill")
        self.setFixedSize(200, 54)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setToolTip(
            f"{release.get('provider')} · {release.get('model_name')}\n"
            f"{release.get('summary') or ''}\n{release.get('source_url') or ''}".strip()
        )

        modality = str(release.get("modality") or "other")
        color = MODALITY_COLORS.get(modality, MODALITY_COLORS["other"])
        urgency = int(release.get("urgency_score") or 5)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(8)

        dot = QLabel()
        dot.setFixedSize(8, 8)
        dot.setStyleSheet(f"background: {color}; border-radius: 4px;")
        layout.addWidget(dot, 0, Qt.AlignmentFlag.AlignVCenter)

        text_block = QVBoxLayout()
        text_block.setSpacing(0)
        provider = QLabel(str(release.get("provider") or "Unknown").upper())
        provider.setStyleSheet("color: #94a3b8; font-size: 8px; font-weight: 700;")
        model_label = QLabel()
        model_label.setFont(_font(9, 600))
        model_label.setStyleSheet("color: #f1f5f9; font-size: 10px; font-weight: 600;")
        name = str(release.get("model_name") or "Unnamed model")
        metrics = QFontMetrics(model_label.font())
        model_label.setText(metrics.elidedText(name, Qt.TextElideMode.ElideRight, 118))
        model_label.setToolTip(name)
        text_block.addWidget(provider)
        text_block.addWidget(model_label)
        layout.addLayout(text_block, 1)

        chip = QLabel(f"{modality.upper()} · {urgency}")
        chip.setStyleSheet(
            f"background: {_rgba(color, 46)}; color: {color};"
            "border-radius: 7px; padding: 2px 5px; font-size: 8px; font-weight: 700;"
        )
        chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(chip, 0, Qt.AlignmentFlag.AlignVCenter)

        self._hovered = False
        self._apply_style()

    def _apply_style(self) -> None:
        if self._hovered:
            bg = "rgba(56, 189, 248, 0.18)"
            border = "rgba(56, 189, 248, 0.55)"
        else:
            bg = "rgba(30, 41, 59, 0.55)"
            border = "rgba(148, 163, 184, 0.18)"
        self.setStyleSheet(
            "QFrame#alertPill {"
            f"background: {bg}; border: 1px solid {border}; border-radius: 11px;"
            "}"
        )

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hovered = True
        self._apply_style()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hovered = False
        self._apply_style()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(
            event.position().toPoint()
        ):
            self.clicked.emit(self._release_id)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class AudioVisualizer(QWidget):
    """Reactive bar visualizer for the live voice page."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(62)
        self.setMaximumHeight(70)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._level = 0.0
        self._phase = 0.0
        self._state = "idle"
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    def set_level(self, level: float) -> None:
        self._level = max(self._level, max(0.0, min(1.0, float(level))))

    def set_state(self, state: str) -> None:
        mapping = {
            "connecting": "idle",
            "listening": "listening",
            "speaking": "speaking",
            "idle": "idle",
            "error": "idle",
        }
        self._state = mapping.get(state, "idle")
        self.update()

    def _tick(self) -> None:
        self._phase = (self._phase + 0.09) % (2 * math.pi)
        self._level *= 0.90
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        try:
            rect = QRectF(self.rect())
            bar_count = 34
            gap = 3.0
            width = 3.0
            total = bar_count * width + (bar_count - 1) * gap
            start_x = rect.center().x() - total / 2
            center_y = rect.center().y()
            colors = {
                "listening": ("#34d399", "#0d9488"),
                "speaking": ("#c084fc", "#7c3aed"),
                "idle": ("#475569", "#334155"),
            }
            bright, deep = colors.get(self._state, colors["idle"])
            gradient = QLinearGradient(0, rect.top(), 0, rect.bottom())
            gradient.setColorAt(0.0, QColor(bright))
            gradient.setColorAt(1.0, QColor(deep))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(gradient))
            for index in range(bar_count):
                normalized = index / (bar_count - 1)
                wave = 0.5 + 0.5 * math.sin(self._phase * 2 + normalized * 7.5)
                envelope = math.sin(normalized * math.pi) ** 0.6
                amplitude = 3.0 + (wave * 7.0 + self._level * 26.0) * envelope
                x = start_x + index * (width + gap)
                painter.drawRoundedRect(
                    QRectF(x, center_y - amplitude / 2, width, max(3.0, amplitude)),
                    1.5,
                    1.5,
                )
        finally:
            painter.end()


class _FeedScroll(QScrollArea):
    """Base scrolling feed with an auto-scroll inner layout."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.viewport().setAutoFillBackground(False)
        self._inner = QWidget()
        self._inner.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._layout = QVBoxLayout(self._inner)
        self._layout.setContentsMargins(2, 2, 2, 2)
        self._layout.setSpacing(8)
        self._layout.addStretch(1)
        self.setWidget(self._inner)

    def _append(self, widget: QWidget) -> None:
        self._layout.insertWidget(self._layout.count() - 1, widget)
        QTimer.singleShot(0, self._scroll_bottom)

    def _scroll_bottom(self) -> None:
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _clear_layout(self) -> None:
        while self._layout.count() > 1:
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()


class TranscriptFeed(_FeedScroll):
    """Append-only speaker transcript with consecutive-chunk merging."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._active_role: str | None = None
        self._active_label: QLabel | None = None
        self._active_text = ""
        self._bubbles: list[QWidget] = []

    def add_chunk(self, role: str, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        if role == "system":
            label = QLabel(text)
            label.setObjectName("systemBubble")
            label.setWordWrap(True)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._append(label)
            return
        if role == self._active_role and self._active_label is not None:
            previous = self._active_text
            if text.startswith(previous):
                self._active_text = text
            elif previous.endswith(text):
                pass
            else:
                separator = (
                    ""
                    if previous.endswith(" ") or text.startswith((" ", ".", ",", "!", "?", "'"))
                    else " "
                )
                self._active_text = previous + separator + text
            self._active_label.setText(self._active_text)
            QTimer.singleShot(0, self._scroll_bottom)
            return

        label = QLabel()
        label.setWordWrap(True)
        label.setMaximumWidth(300)
        label.setTextFormat(Qt.TextFormat.PlainText)
        if role == "user":
            label.setObjectName("userBubble")
        else:
            label.setStyleSheet(
                "background: rgba(56, 189, 248, 0.10);"
                "border: 1px solid rgba(56, 189, 248, 0.22);"
                "border-radius: 10px; padding: 8px 10px;"
                "color: #e2e8f0; font-size: 11px;"
            )
        label.setText(text)

        wrapper = QWidget()
        row = QHBoxLayout(wrapper)
        row.setContentsMargins(0, 0, 0, 0)
        if role == "user":
            row.addStretch(1)
            row.addWidget(label)
        else:
            row.addWidget(label)
            row.addStretch(1)
        self._append(wrapper)
        self._bubbles.append(wrapper)
        if len(self._bubbles) > 60:
            old = self._bubbles.pop(0)
            old.deleteLater()

        self._active_role = role
        self._active_label = label
        self._active_text = text

    def break_turn(self) -> None:
        self._active_role = None
        self._active_label = None
        self._active_text = ""

    def clear(self) -> None:
        self._clear_layout()
        self._bubbles.clear()
        self.break_turn()


class StreamingBubble(QTextBrowser):
    """Markdown-rendering assistant bubble that grows as tokens stream in."""

    def __init__(self, on_update=None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("assistantBubble")
        self.setReadOnly(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setOpenExternalLinks(True)
        self.setFixedWidth(316)
        self.setFixedHeight(36)
        self.document().setDocumentMargin(8)
        self._buffer = ""
        self._on_update = on_update
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._flush)
        self._timer.start()

    def append_text(self, text: str) -> None:
        if not text:
            return
        self._buffer += text

    def set_content(self, text: str) -> None:
        self._buffer = text
        self._flush()

    def finish(self) -> None:
        self._flush()
        self._timer.stop()

    def _flush(self) -> None:
        if not self._buffer:
            return
        self.setMarkdown(self._buffer)
        self._fit_height()
        if self._on_update:
            self._on_update()

    def _fit_height(self) -> None:
        doc = self.document()
        doc.setTextWidth(max(120, self.viewport().width()))
        height = int(doc.size().height()) + 8
        self.setFixedHeight(max(36, min(height, 340)))


class ChatFeed(_FeedScroll):
    """Chat history with user, assistant markdown and system bubbles."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bubbles: list[QWidget] = []

    def _wrap(self, widget: QWidget, align_right: bool) -> None:
        wrapper = QWidget()
        row = QHBoxLayout(wrapper)
        row.setContentsMargins(0, 0, 0, 0)
        if align_right:
            row.addStretch(1)
            row.addWidget(widget)
        else:
            row.addWidget(widget)
            row.addStretch(1)
        self._append(wrapper)
        self._bubbles.append(wrapper)
        if len(self._bubbles) > 80:
            old = self._bubbles.pop(0)
            old.deleteLater()

    def add_user(self, text: str) -> None:
        label = QLabel(text)
        label.setObjectName("userBubble")
        label.setWordWrap(True)
        label.setMaximumWidth(300)
        label.setTextFormat(Qt.TextFormat.PlainText)
        self._wrap(label, align_right=True)

    def add_assistant(self, text: str) -> None:
        bubble = StreamingBubble(on_update=self._scroll_bottom)
        bubble.set_content(text)
        bubble.finish()
        self._wrap(bubble, align_right=False)

    def add_system(self, text: str) -> None:
        label = QLabel(text)
        label.setObjectName("systemBubble")
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._append(label)

    def begin_assistant(self) -> StreamingBubble:
        bubble = StreamingBubble(on_update=self._scroll_bottom)
        self._wrap(bubble, align_right=False)
        return bubble

    def load_history(self, pairs: list[tuple[str, str]]) -> None:
        self._clear_layout()
        self._bubbles.clear()
        for role, text in pairs:
            if role == "user":
                self.add_user(text)
            elif role == "assistant":
                self.add_assistant(text)
        QTimer.singleShot(0, self._scroll_bottom)

    def clear(self) -> None:
        self._clear_layout()
        self._bubbles.clear()


class AssistantPopover(QWidget):
    """Expandable glass card with Live Voice and Text Chat modes."""

    closed_requested = Signal()
    scan_requested = Signal()
    voice_toggle_requested = Signal(bool)
    text_submitted = Signal(str)
    alarm_toggled = Signal(bool)
    focus_changed = Signal(int)
    focus_cleared = Signal()
    mode_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            parent,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.setFixedWidth(382)
        self.resize(382, 562)
        self.setWindowTitle("Halo")
        self.setStyleSheet(_QSS)

        self._releases_by_id: dict[int, dict[str, Any]] = {}
        self._focus_id: int | None = None
        self._streaming_bubble: StreamingBubble | None = None
        self._chat_busy = False
        self._voice_active = False

        self._build_ui()

        shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        shortcut.activated.connect(self.closed_requested.emit)

    # ------------------------------------------------------------------- build
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(9)

        # Header -------------------------------------------------------------
        header = QWidget()
        header_row = QHBoxLayout(header)
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(10)

        self._status_dot = QLabel()
        self._status_dot.setFixedSize(10, 10)
        self._status_dot.setStyleSheet("background: #38bdf8; border-radius: 5px;")
        header_row.addWidget(self._status_dot, 0, Qt.AlignmentFlag.AlignVCenter)

        title_block = QVBoxLayout()
        title_block.setSpacing(0)
        title = QLabel("Scout")
        title.setObjectName("titleLabel")
        self._status_label = QLabel("Booting the launch monitor…")
        self._status_label.setObjectName("statusLabel")
        title_block.addWidget(title)
        title_block.addWidget(self._status_label)
        header_row.addLayout(title_block, 1)

        self._alarm_button = QPushButton("Alarm")
        self._alarm_button.setObjectName("iconButton")
        self._alarm_button.setCheckable(True)
        self._alarm_button.setChecked(True)
        self._alarm_button.setFixedHeight(26)
        self._alarm_button.setToolTip("Toggle the wake-up chime and desktop alerts")
        self._alarm_button.toggled.connect(self._on_alarm_toggled)
        header_row.addWidget(self._alarm_button)

        minimize = QPushButton("–")
        minimize.setObjectName("iconButton")
        minimize.setFixedSize(26, 26)
        minimize.setToolTip("Minimize to the orb")
        minimize.clicked.connect(self.closed_requested.emit)
        header_row.addWidget(minimize)

        root.addWidget(header)

        # Mode row -----------------------------------------------------------
        mode_row = QHBoxLayout()
        mode_row.setSpacing(6)
        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self._voice_mode_button = QPushButton("Live Voice")
        self._voice_mode_button.setObjectName("modeButton")
        self._voice_mode_button.setCheckable(True)
        self._text_mode_button = QPushButton("Text Chat")
        self._text_mode_button.setObjectName("modeButton")
        self._text_mode_button.setCheckable(True)
        self._text_mode_button.setChecked(True)
        self._mode_group.addButton(self._voice_mode_button)
        self._mode_group.addButton(self._text_mode_button)
        self._voice_mode_button.toggled.connect(self._on_mode_toggled)
        self._text_mode_button.toggled.connect(self._on_mode_toggled)
        mode_row.addWidget(self._voice_mode_button)
        mode_row.addWidget(self._text_mode_button)
        mode_row.addStretch(1)

        self._scan_button = QPushButton("Scan Now")
        self._scan_button.setObjectName("scanButton")
        self._scan_button.setToolTip("Check all sources for new model launches immediately")
        self._scan_button.clicked.connect(self.scan_requested.emit)
        mode_row.addWidget(self._scan_button)
        root.addLayout(mode_row)

        # Focus banner -------------------------------------------------------
        self._focus_banner = QFrame()
        self._focus_banner.setObjectName("focusBanner")
        focus_row = QHBoxLayout(self._focus_banner)
        focus_row.setContentsMargins(10, 4, 6, 4)
        self._focus_label = QLabel("")
        self._focus_label.setObjectName("focusLabel")
        self._focus_label.setWordWrap(True)
        focus_row.addWidget(self._focus_label, 1)
        clear_focus = QPushButton("×")
        clear_focus.setObjectName("focusClear")
        clear_focus.setFixedSize(18, 18)
        clear_focus.setToolTip("Clear focus")
        clear_focus.clicked.connect(self._clear_focus)
        focus_row.addWidget(clear_focus, 0, Qt.AlignmentFlag.AlignTop)
        self._focus_banner.setVisible(False)
        root.addWidget(self._focus_banner)

        # Alerts strip -------------------------------------------------------
        latest_row = QHBoxLayout()
        latest = QLabel("LATEST LAUNCHES")
        latest.setObjectName("sectionLabel")
        latest_row.addWidget(latest)
        latest_row.addStretch(1)
        self._alerts_count = QLabel("0")
        self._alerts_count.setObjectName("countLabel")
        latest_row.addWidget(self._alerts_count)
        root.addLayout(latest_row)

        self._alerts_scroll = QScrollArea()
        self._alerts_scroll.setFixedHeight(64)
        self._alerts_scroll.setWidgetResizable(True)
        self._alerts_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._alerts_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._alerts_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._alerts_scroll.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._alerts_scroll.viewport().setAutoFillBackground(False)
        alerts_host = QWidget()
        alerts_host.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._alerts_layout = QHBoxLayout(alerts_host)
        self._alerts_layout.setContentsMargins(0, 0, 0, 0)
        self._alerts_layout.setSpacing(8)
        self._alerts_scroll.setWidget(alerts_host)
        self._alerts_placeholder = QLabel("No launches yet — hit Scan Now.")
        self._alerts_placeholder.setObjectName("hintLabel")
        self._alerts_layout.addWidget(self._alerts_placeholder)
        self._alerts_layout.addStretch(1)
        root.addWidget(self._alerts_scroll)

        # Pages --------------------------------------------------------------
        self._stack = QStackedWidget()
        self._stack.addWidget(self._build_voice_page())
        self._stack.addWidget(self._build_text_page())
        self._stack.setCurrentIndex(1)
        root.addWidget(self._stack, 1)

    def _build_voice_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 2, 0, 0)
        layout.setSpacing(8)

        self._visualizer = AudioVisualizer()
        layout.addWidget(self._visualizer)

        self._voice_status = QLabel("Tap start for a hands-free conversation with Scout.")
        self._voice_status.setObjectName("voiceStatus")
        self._voice_status.setWordWrap(True)
        layout.addWidget(self._voice_status)

        self._transcript = TranscriptFeed()
        layout.addWidget(self._transcript, 1)

        self._voice_button = QPushButton("Start Live Session")
        self._voice_button.setObjectName("primaryButton")
        self._voice_button.setCheckable(True)
        self._voice_button.setFixedHeight(38)
        self._voice_button.toggled.connect(self._on_voice_toggled)
        layout.addWidget(self._voice_button)

        voice_input_row = QHBoxLayout()
        voice_input_row.setSpacing(6)
        self._voice_input = QLineEdit()
        self._voice_input.setObjectName("chatInput")
        self._voice_input.setPlaceholderText("Type to Scout (it speaks back)…")
        self._voice_input.returnPressed.connect(self._submit_voice_text)
        voice_input_row.addWidget(self._voice_input, 1)

        voice_send = QPushButton("Speak")
        voice_send.setObjectName("primaryButton")
        voice_send.setFixedSize(62, 36)
        voice_send.clicked.connect(self._submit_voice_text)
        voice_input_row.addWidget(voice_send)
        layout.addLayout(voice_input_row)

        hint = QLabel("Hands-free voice · powered by Groq")
        hint.setObjectName("hintLabel")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(hint)
        return page

    def _build_text_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 2, 0, 0)
        layout.setSpacing(8)

        self._chat_feed = ChatFeed()
        layout.addWidget(self._chat_feed, 1)

        input_row = QHBoxLayout()
        input_row.setSpacing(6)
        self._chat_input = QLineEdit()
        self._chat_input.setObjectName("chatInput")
        self._chat_input.setPlaceholderText("Ask about any new model launch…")
        self._chat_input.returnPressed.connect(self._submit_text)
        input_row.addWidget(self._chat_input, 1)

        self._send_button = QPushButton("Send")
        self._send_button.setObjectName("primaryButton")
        self._send_button.setFixedSize(62, 36)
        self._send_button.clicked.connect(self._submit_text)
        input_row.addWidget(self._send_button)
        layout.addLayout(input_row)
        return page

    # -------------------------------------------------------------- appearance
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        try:
            rect = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
            path = QPainterPath()
            path.addRoundedRect(rect, 24, 24)
            gradient = QLinearGradient(rect.topLeft(), rect.bottomRight())
            gradient.setColorAt(0.0, QColor(12, 20, 36, 248))
            gradient.setColorAt(0.55, QColor(9, 14, 28, 248))
            gradient.setColorAt(1.0, QColor(15, 23, 42, 248))
            painter.fillPath(path, QBrush(gradient))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(148, 163, 184, 46), 1.2))
            painter.drawPath(path)
            accent = QLinearGradient(rect.topLeft(), rect.topRight())
            accent.setColorAt(0.0, QColor(56, 189, 248, 0))
            accent.setColorAt(0.5, QColor(56, 189, 248, 110))
            accent.setColorAt(1.0, QColor(167, 139, 250, 0))
            painter.setPen(QPen(accent, 1.6))
            painter.drawLine(
                int(rect.left() + 30),
                int(rect.top() + 1),
                int(rect.right() - 30),
                int(rect.top() + 1),
            )
        finally:
            painter.end()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.setWindowOpacity(0.0)
        animation = QPropertyAnimation(self, b"windowOpacity", self)
        animation.setDuration(160)
        animation.setStartValue(0.0)
        animation.setEndValue(1.0)
        animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        animation.start()
        self._fade_animation = animation

    # ---------------------------------------------------------------- public UI
    @property
    def current_mode(self) -> str:
        return "voice" if self._stack.currentIndex() == 0 else "text"

    @property
    def current_focus_id(self) -> int | None:
        return self._focus_id

    def set_mode(self, mode: str) -> None:
        for button in (self._voice_mode_button, self._text_mode_button):
            button.blockSignals(True)
        voice = mode == "voice"
        self._voice_mode_button.setChecked(voice)
        self._text_mode_button.setChecked(not voice)
        for button in (self._voice_mode_button, self._text_mode_button):
            button.blockSignals(False)
        self._stack.setCurrentIndex(0 if voice else 1)

    def _on_mode_toggled(self, checked: bool) -> None:
        if not checked:
            return
        if self.sender() is self._voice_mode_button:
            self._stack.setCurrentIndex(0)
            self.mode_changed.emit("voice")
        else:
            self._stack.setCurrentIndex(1)
            self.mode_changed.emit("text")

    def set_status(self, text: str) -> None:
        self._status_label.setText(text)

    def set_status_color(self, color: str) -> None:
        self._status_dot.setStyleSheet(f"background: {color}; border-radius: 5px;")

    def set_scanning(self, scanning: bool) -> None:
        self._scan_button.setDisabled(scanning)
        self._scan_button.setText("Scanning…" if scanning else "Scan Now")

    def set_alarm_enabled(self, enabled: bool) -> None:
        self._alarm_button.blockSignals(True)
        self._alarm_button.setChecked(enabled)
        self._alarm_button.blockSignals(False)
        self._alarm_button.setToolTip(
            "Wake-up chime and desktop alerts are on" if enabled else "Alarm muted"
        )

    def set_alerts(self, releases: list[dict[str, Any]]) -> None:
        while self._alerts_layout.count():
            item = self._alerts_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._releases_by_id.clear()
        if not releases:
            placeholder = QLabel("No launches yet — hit Scan Now.")
            placeholder.setObjectName("hintLabel")
            self._alerts_layout.addWidget(placeholder)
            self._alerts_layout.addStretch(1)
            self._alerts_count.setText("0")
            return
        for release in releases[:24]:
            release_id = release.get("id")
            if release_id is None:
                continue
            pill = AlertPill(release)
            pill.clicked.connect(self._on_pill_clicked)
            self._alerts_layout.addWidget(pill)
            self._releases_by_id[int(release_id)] = release
        self._alerts_layout.addStretch(1)
        self._alerts_count.setText(str(len(releases)))

    def _on_pill_clicked(self, release_id: int) -> None:
        release = self._releases_by_id.get(int(release_id))
        if not release:
            return
        self._focus_id = int(release_id)
        self._focus_label.setText(
            f"Focus · {release.get('provider')} — {release.get('model_name')} "
            f"({str(release.get('modality') or 'other').upper()})"
        )
        self._focus_banner.setVisible(True)
        self.focus_changed.emit(int(release_id))
        if self.current_mode == "text" and not self._chat_input.text().strip():
            self._chat_input.setText(f"Tell me about {release.get('model_name')}. What's notable?")
            self._chat_input.setFocus()

    def _clear_focus(self) -> None:
        self._focus_id = None
        self._focus_banner.setVisible(False)
        self._chat_input.setPlaceholderText("Ask about any new model launch…")
        self.focus_cleared.emit()

    # -------------------------------------------------------------- voice mode
    def _on_voice_toggled(self, checked: bool) -> None:
        if checked:
            self._voice_status.setObjectName("voiceStatus")
            self._voice_status.setText("Connecting voice session…")
        self.voice_toggle_requested.emit(checked)

    def _on_alarm_toggled(self, checked: bool) -> None:
        self.alarm_toggled.emit(checked)

    def set_voice_state(self, state: str) -> None:
        self._visualizer.set_state(state)
        self._voice_active = state in {"connecting", "listening", "speaking"}
        labels = {
            "connecting": "Connecting voice session…",
            "listening": "Listening — speak naturally, you can interrupt anytime.",
            "speaking": "Scout is speaking…",
            "idle": "Voice session ended. Tap start to talk again.",
            "error": "Voice session error.",
        }
        self._voice_status.setObjectName("voiceStatusError" if state == "error" else "voiceStatus")
        self._voice_status.setText(labels.get(state, state))
        self._voice_status.style().unpolish(self._voice_status)
        self._voice_status.style().polish(self._voice_status)

        self._voice_button.blockSignals(True)
        self._voice_button.setChecked(self._voice_active)
        self._voice_button.setText(
            "End Live Session" if self._voice_active else "Start Live Session"
        )
        self._voice_button.blockSignals(False)
        if state == "listening":
            self.set_status_color("#34d399")
        elif state == "speaking":
            self.set_status_color("#a78bfa")
        elif state == "connecting":
            self.set_status_color("#fbbf24")
        elif state == "error":
            self.set_status_color("#ef4444")
        else:
            self.set_status_color("#38bdf8")

    def voice_level(self, level: float) -> None:
        self._visualizer.set_level(level)

    def append_transcript(self, role: str, text: str) -> None:
        self._transcript.add_chunk(role, text)

    def voice_error(self, message: str) -> None:
        self._voice_status.setObjectName("voiceStatusError")
        self._voice_status.setText(message)
        self._voice_status.style().unpolish(self._voice_status)
        self._voice_status.style().polish(self._voice_status)
        self._transcript.add_chunk("system", message)
        self.set_voice_state("error")
        self._voice_status.setText(message)

    def _submit_voice_text(self) -> None:
        text = self._voice_input.text().strip()
        if not text:
            return
        self._voice_input.clear()
        self._transcript.add_chunk("user", text)
        self.text_submitted.emit(text)

    def clear_transcript(self) -> None:
        self._transcript.clear()

    def break_transcript_turn(self) -> None:
        self._transcript.break_turn()

    # --------------------------------------------------------------- text mode
    def _submit_text(self) -> None:
        if self._chat_busy:
            return
        text = self._chat_input.text().strip()
        if not text:
            return
        self._chat_input.clear()
        self._chat_feed.add_user(text)
        self.text_submitted.emit(text)

    def chat_begin(self) -> None:
        self._chat_busy = True
        self._chat_input.setEnabled(False)
        self._send_button.setEnabled(False)
        self._send_button.setText("…")
        self._streaming_bubble = self._chat_feed.begin_assistant()

    def chat_chunk(self, text: str) -> None:
        if self._streaming_bubble is not None:
            self._streaming_bubble.append_text(text)

    def chat_end(self) -> None:
        if self._streaming_bubble is not None:
            self._streaming_bubble.finish()
            self._streaming_bubble = None
        self._chat_busy = False
        self._chat_input.setEnabled(True)
        self._send_button.setEnabled(True)
        self._send_button.setText("Send")
        self._chat_input.setFocus()

    def chat_error(self, message: str) -> None:
        if self._streaming_bubble is not None:
            self._streaming_bubble.finish()
            self._streaming_bubble = None
        self._chat_feed.add_system(message)
        self.chat_end()

    def load_chat_history(self, pairs: list[tuple[str, str]]) -> None:
        self._chat_feed.load_history(pairs)
        if not pairs:
            self._chat_feed.add_assistant(
                "Hi — I'm Scout. I watch official feeds and hubs for new AI model launches "
                "from Google, Ollama, NVIDIA, Hugging Face, OpenAI and Anthropic. "
                "Ask me what's new, or hit Scan Now."
            )
            self._chat_feed.add_system("Tip: click a launch pill above to focus the conversation.")

    def focus_chat_input(self) -> None:
        self._chat_input.setFocus()
        self._chat_input.setPlaceholderText("Ask about any new model launch…")

    # ------------------------------------------------------------------- focus
    def focus_release(self, release: dict[str, Any]) -> None:
        release_id = release.get("id")
        if release_id is None:
            return
        self._releases_by_id[int(release_id)] = release
        self._on_pill_clicked(int(release_id))
