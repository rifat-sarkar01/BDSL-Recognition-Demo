"""UI widgets — plan §7.7 (left video / centre model panels / right word chips).

All rendering only: no pipeline logic lives here, and every widget is driven
from the UI thread by signals emitted by the worker threads
(``main_window.py``, §4.2).  Bangla text is rendered directly (Qt is
Unicode); the cp1252 restriction applies only to CLI stdout.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QCheckBox, QFrame, QHBoxLayout, QLabel,
                               QProgressBar, QPushButton, QSizePolicy, QVBoxLayout,
                               QWidget)

STATE_COLORS = {"IDLE": "#888888", "SIGNING": "#2e7d32", "PROCESSING": "#ef6c00"}


class VideoPanel(QWidget):
    """Left panel: live video + skeleton overlay, FPS, state badge (§7.7)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.image = QLabel("no signal")
        self.image.setMinimumSize(320, 240)
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setSizePolicy(QSizePolicy.Policy.Expanding,
                                 QSizePolicy.Policy.Expanding)
        self.fps = QLabel("fps: -")
        self.device = QLabel("camera: -")
        self.device.setWordWrap(True)
        self.state = QLabel("IDLE")
        self.state.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.state.setFixedSize(110, 22)
        self.set_state("IDLE")
        top = QHBoxLayout()
        top.addWidget(self.fps)
        top.addStretch(1)
        top.addWidget(self.state)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addLayout(top)
        lay.addWidget(self.image, 1)
        lay.addWidget(self.device)

    def show_frame(self, bgr: np.ndarray) -> None:
        """Render one BGR frame (called only from the UI thread)."""
        h, w = bgr.shape[:2]
        img = QImage(bgr.data, w, h, bgr.strides[0],
                     QImage.Format.Format_BGR888).copy()
        self.image.setPixmap(QPixmap.fromImage(img).scaled(
            self.image.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))

    def set_fps(self, fps: float | str) -> None:
        self.fps.setText(f"fps: {fps}" if isinstance(fps, str)
                         else f"fps: {fps:.1f}")

    def set_device(self, text: str, ok: bool = True) -> None:
        """Selected camera + connection status (ok=False marks a failure)."""
        self.device.setText(text)
        if ok:
            self.device.setStyleSheet("")
        else:
            self.device.setStyleSheet("color:#c62828; font-weight:bold;")

    def set_state(self, state: str) -> None:
        self.state.setText(state)
        color = STATE_COLORS.get(state, "#888888")
        self.state.setStyleSheet(
            f"background:{color}; color:white; font-weight:bold; border-radius:4px;")


class ModelPanel(QWidget):
    """Centre panel per model: top-5 with probability bars (§7.7)."""

    K = 5

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.title = QLabel(title)
        self.title.setStyleSheet("font-weight:bold;")
        self.agree = QLabel(" ")
        self.rows: list[tuple[QLabel, QProgressBar]] = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(self.title)
        lay.addWidget(self.agree)
        for _ in range(self.K):
            word = QLabel("-")
            word.setMinimumWidth(110)
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setTextVisible(True)
            bar.setFormat("%p%")
            row = QHBoxLayout()
            row.addWidget(word, 1)
            row.addWidget(bar, 2)
            lay.addLayout(row)
            self.rows.append((word, bar))
        lay.addStretch(1)
        self._top1: int | None = None

    def update_out(self, out: Any, labels: Sequence[str]) -> None:
        """Fill the bars from one ``ModelOut`` (Bangla gloss via ``labels``)."""
        for (word, bar), (idx, p) in zip(self.rows, out.topk[:self.K]):
            word.setText(labels[int(idx)] if 0 <= int(idx) < len(labels)
                         else f"cls{idx}")
            bar.setValue(int(round(float(p) * 100)))
        self._top1 = int(out.topk[0][0]) if out.topk else None

    def set_agreement(self, peer_top1: int | None) -> None:
        """Highlight when A and B agree/disagree on top-1 (§7.7)."""
        if self._top1 is None or peer_top1 is None:
            self.agree.setText(" ")
            return
        if self._top1 == peer_top1:
            self.agree.setText("AGREE")
            self.agree.setStyleSheet("color:#2e7d32; font-weight:bold;")
        else:
            self.agree.setText("DISAGREE")
            self.agree.setStyleSheet("color:#c62828; font-weight:bold;")


class WordChips(QWidget):
    """Right panel chips: click a chip to delete it or swap to a top-3 candidate.

    ``edited`` carries the full new chip list ``[{idx, bangla, status,
    candidates}]`` so the orchestrator buffer can be kept in sync (§7.7).
    """

    edited = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._chips: list[dict[str, Any]] = []
        self._box = QHBoxLayout()
        self._box.setContentsMargins(0, 0, 0, 0)
        self._box.addStretch(1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(self._box)
        lay.addStretch(1)

    def chips(self) -> list[dict[str, Any]]:
        return list(self._chips)

    def add_word(self, chip: dict[str, Any]) -> None:
        self._chips.append(chip)
        self._rebuild()

    def clear(self) -> None:
        self._chips.clear()
        self._rebuild()

    def apply_edit(self, index: int, new_idx: int | None) -> None:
        """``new_idx=None`` deletes; otherwise swap the chip's word."""
        if not 0 <= index < len(self._chips):
            return
        if new_idx is None:
            del self._chips[index]
        else:
            c = self._chips[index]
            c["idx"] = new_idx
            for cand_idx, name in c.get("candidates", []):
                if int(cand_idx) == int(new_idx):
                    c["bangla"] = name
                    break
        self._rebuild()
        self.edited.emit(self.chips())

    def _rebuild(self) -> None:
        while self._box.count():
            item = self._box.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        for i, chip in enumerate(self._chips):
            btn = QPushButton(str(chip.get("bangla", "?")))
            btn.setFixedHeight(24)
            btn.setStyleSheet(
                "background:#37474f; color:white; border-radius:10px; padding:4px 8px;")
            btn.clicked.connect(lambda _=False, k=i: self._menu_for(k))
            self._box.insertWidget(self._box.count() - 1, btn)

    def _menu_for(self, index: int) -> None:
        from PySide6.QtWidgets import QMenu

        if not 0 <= index < len(self._chips):
            return
        chip = self._chips[index]
        menu = QMenu(self)
        act_del = menu.addAction("Delete")
        swaps = [(int(ci), name) for ci, name in chip.get("candidates", [])
                 if int(ci) != int(chip["idx"])]
        acts = []
        for ci, name in swaps:
            acts.append((menu.addAction(f"Swap: {name}"), ci))
        chosen = menu.exec(btn_global_pos(menu))
        if chosen is None:
            return
        if chosen is act_del:
            self.apply_edit(index, None)
        else:
            for act, ci in acts:
                if act is chosen:
                    self.apply_edit(index, ci)
                    return


def btn_global_pos(menu: Any) -> Any:
    from PySide6.QtGui import QCursor
    return QCursor.pos()


class SentencePanel(QWidget):
    """Right panel bottom: corrected sentence, Speak, auto-speak, statuses (§7.7)."""

    speak_requested = Signal()
    commit_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.raw = QLabel("words: -")
        self.raw.setWordWrap(True)
        self.sentence = QLabel("sentence: -")
        self.sentence.setWordWrap(True)
        self.sentence.setStyleSheet("font-size:16px; font-weight:bold;")
        self.meta = QLabel("source: -")
        self.llm_status = QLabel("llm: idle")
        self.tts_status = QLabel("tts: idle")
        header = QHBoxLayout()
        header.addWidget(QLabel("Sentence"))
        header.addStretch(1)
        self.commit_btn = QPushButton("Commit")
        self.commit_btn.clicked.connect(self.commit_requested.emit)
        header.addWidget(self.commit_btn)
        self.speak_btn = QPushButton("Speak")
        self.speak_btn.clicked.connect(self.speak_requested.emit)
        self.auto = QCheckBox("auto-speak")
        bottom = QHBoxLayout()
        bottom.addWidget(self.speak_btn)
        bottom.addWidget(self.auto)
        bottom.addStretch(1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addLayout(header)
        lay.addWidget(self.raw)
        lay.addWidget(self.sentence)
        lay.addWidget(self.meta)
        lay.addLayout(bottom)
        lay.addWidget(self.llm_status)
        lay.addWidget(self.tts_status)
        lay.addStretch(1)

    def set_words(self, text: str) -> None:
        self.raw.setText(f"words: {text}")

    def set_sentence(self, chosen: Sequence[str], sentence: str, source: str,
                     timings: dict[str, Any]) -> None:
        self.sentence.setText(f"sentence: {sentence}")
        self.meta.setText(
            f"source: {source}  llm {timings.get('llm_wall_ms', 0):.0f} ms  "
            f"tts {timings.get('tts_ms', 0):.0f} ms  "
            f"commit-to-audio {timings.get('commit_to_audio_ms', 0):.0f} ms")

    def set_llm_status(self, text: str) -> None:
        self.llm_status.setText(f"llm: {text}")

    def set_tts_status(self, text: str) -> None:
        self.tts_status.setText(f"tts: {text}")
