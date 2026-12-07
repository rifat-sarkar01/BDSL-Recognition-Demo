"""Unit tests for the M5 UI layer (plan §4.2 threads, §7.7 UI, §7.8 logging).

Offscreen (see ``conftest.py``); no network, no real camera, no model loads.
"""

from __future__ import annotations

import json
import queue
import threading
import time

import numpy as np
import pytest

from bdsl_app.logging_utils import EventLog
from bdsl_app.models.ensemble import model_out
from bdsl_app.types import WordEvent
from bdsl_app.ui.main_window import (CaptureThread, DropOldestQueue,
                                     FramePacer, Orchestrator,
                                     OrchestratorThread, PipelineState,
                                     RunStats)

N = 550
LABELS = [f"w{i}" for i in range(N)]


def _out(top1: int, p1: float = 0.9) -> object:
    p = np.full(N, (1.0 - p1) / (N - 1), dtype=np.float32)
    p[top1] = p1
    for j in range(1, 5):
        p[(top1 + j) % N] = 0.01 * j
    return model_out("ensemble", p, ms=1.0)


def _ev(idx: int = 0, status: str = "accepted",
        t_end: float = 1.0) -> WordEvent:
    a = b = e = _out(idx)
    return WordEvent(t_start=t_end - 1.0, t_end=t_end, a=a, b=b, ens=e,
                     status=status, idx=idx)


def _orch(in_flight=lambda: False, commit_idle_s: float = 2.0) -> Orchestrator:
    return Orchestrator({"words": {"commit_idle_s": commit_idle_s}},
                        LABELS, in_flight, log=None)


# ------------------------------------------------------- DropOldestQueue ----
def test_drop_oldest_queue_drops_oldest_and_counts():
    q = DropOldestQueue(2)
    assert q.put(1) is False and q.put(2) is False
    assert q.put(3) is True               # oldest (1) evicted
    assert q.dropped == 1 and q.put_total == 3
    assert q.qsize() == 2
    assert q.get_nowait() == 2 and q.get_nowait() == 3
    assert q.empty()


def test_drop_oldest_queue_get_timeout_raises_empty():
    q = DropOldestQueue(1)
    with pytest.raises(queue.Empty):
        q.get(timeout=0.01)
    with pytest.raises(queue.Empty):
        q.get_nowait()


def test_drop_oldest_queue_is_thread_safe_and_bounded():
    q = DropOldestQueue(8)

    def worker() -> None:
        for i in range(500):
            q.put(i)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert q.put_total == 2000
    assert q.qsize() <= 8
    assert q.dropped == 2000 - q.qsize()


def test_drop_oldest_queue_clear_returns_count():
    q = DropOldestQueue(4)
    for i in range(3):
        q.put(i)
    assert q.clear() == 3 and q.empty()


# ----------------------------------------------------------- FramePacer -----
def test_frame_pacer_disabled_does_not_sleep():
    p = FramePacer(30, enabled=False)
    t0 = time.perf_counter()
    for _ in range(10):
        p.wait()
    assert time.perf_counter() - t0 < 0.05


def test_frame_pacer_paces_to_fps():
    p = FramePacer(200, enabled=True)          # 5 ms period
    t0 = time.perf_counter()
    for _ in range(4):
        p.wait()
    elapsed = time.perf_counter() - t0
    assert elapsed >= 0.015                     # 3 periods, with slack


# ------------------------------------------------------------ Orchestrator --
def test_orchestrator_add_word_emits_chip(qapp):
    orch = _orch()
    got: list = []
    orch.word_added.connect(lambda c: got.append(c))
    orch.add_word(_ev(3))
    assert len(got) == 1
    chip = got[0]
    assert chip["idx"] == 3 and chip["bangla"] == "w3"
    assert chip["status"] == "accepted"
    assert len(chip["candidates"]) == 3         # top-3 swap menu (§7.7)
    assert chip["candidates"][0][0] == 3
    assert orch.chips[0] is chip


def test_orchestrator_idle_commit_after_commit_idle_s(qapp):
    orch = _orch(commit_idle_s=2.0)
    jobs: list = []
    cleared = []
    orch.job_ready.connect(lambda j: jobs.append(j))
    orch.cleared.connect(lambda: cleared.append(1))
    orch.add_word(_ev(1, t_end=1.0))            # last word ends at t=1.0
    orch.step(t=2.5)                            # idle 1.5 s < 2.0 s
    assert jobs == []
    orch.step(t=3.1)                            # idle 2.1 s >= 2.0 s
    assert len(jobs) == 1
    job = jobs[0]
    assert job["raw"] == "w1" and job["n"] == 1
    assert job["llm"] is True
    assert job["tts_order"] == ("gtts", "mms") and job["auto"] is False
    assert orch.q_llm.qsize() == 1              # job queued for the LLM worker
    assert orch.words == [] and orch.chips == []
    assert cleared == [1]                       # chips cleared in the UI too


def test_orchestrator_in_flight_blocks_commit(qapp):
    flag = {"v": True}
    orch = _orch(in_flight=lambda: flag["v"])
    jobs: list = []
    orch.job_ready.connect(lambda j: jobs.append(j))
    orch.add_word(_ev(1, t_end=1.0))
    orch.step(t=50.0)                           # idle but still signing
    assert jobs == []
    flag["v"] = False
    orch.step(t=50.0)
    assert len(jobs) == 1                       # DEMO-011 semantics


def test_orchestrator_drains_word_queue_before_tick(qapp):
    orch = _orch()
    jobs: list = []
    orch.job_ready.connect(lambda j: jobs.append(j))
    orch.q_words.put(_ev(2, t_end=1.0))
    orch.step(t=100.0)                          # word added, then idle fires
    assert len(jobs) == 1 and jobs[0]["raw"] == "w2"
    assert orch.q_words.empty()


def test_orchestrator_control_messages(qapp):
    orch = _orch()
    orch.q_ctrl.put(("llm", False))
    orch.q_ctrl.put(("tts", ("mms",)))
    orch.q_ctrl.put(("auto", True))
    orch.step(t=0.0)
    assert orch.llm_enabled is False
    assert orch.tts_order == ("mms",)
    assert orch.auto_speak is True


def test_orchestrator_manual_commit_and_clear(qapp):
    orch = _orch()
    jobs: list = []
    orch.job_ready.connect(lambda j: jobs.append(j))
    orch.add_word(_ev(1, t_end=1.0))
    orch.q_ctrl.put(("commit", None))
    orch.step(t=1.1)                            # idle not reached: manual wins
    assert len(jobs) == 1 and jobs[0]["manual"] is True
    orch.add_word(_ev(2, t_end=2.0))
    orch.q_ctrl.put(("clear", None))
    orch.step(t=2.1)
    assert len(jobs) == 1                       # clear drops the buffer
    assert orch.words == [] and orch.q_llm.qsize() == 1


def test_orchestrator_flush_with_empty_buffer_is_noop(qapp):
    orch = _orch()
    jobs: list = []
    orch.job_ready.connect(lambda j: jobs.append(j))
    orch.step(t=10.0)
    orch.flush()
    assert jobs == [] and orch.q_llm.empty()


def test_orchestrator_chip_edit_syncs_words_and_prompt_order(qapp):
    orch = _orch()
    orch.add_word(_ev(1))
    orch.add_word(_ev(2))
    chips = [{"idx": c["idx"], "bangla": c["bangla"], "status": c["status"],
              "candidates": list(c["candidates"])} for c in orch.chips]
    swap_to = chips[0]["candidates"][1][0]      # swap word 0 to its #2 candidate
    assert swap_to != 1
    chips[0]["idx"] = swap_to
    orch.apply_chips(chips)
    assert len(orch.words) == 2
    assert orch.words[0].idx == swap_to
    # the edited word is moved to the front so the §7.5 prompt prefers it
    assert int(orch.words[0].ens.topk[0][0]) == swap_to
    # delete the second chip
    orch.apply_chips([chips[0]])
    assert len(orch.words) == 1 and orch.words[0].idx == swap_to


def test_orchestrator_thread_flushes_final_buffer_on_stop(qapp):
    orch = _orch()
    state = PipelineState()
    th = OrchestratorThread(orch, state)
    th.start()
    orch.q_words.put(_ev(5, t_end=1.0))
    time.sleep(0.15)                            # absorbed, idle not reached
    th.stop()
    th.join(timeout=5)
    assert not th.is_alive()
    assert orch.q_llm.qsize() == 1              # end-of-run flush (runner parity)
    assert orch.words == []


# ------------------------------------------------------------ CaptureThread --
class _FakeSrc:
    """Yields 3 frames then EOF (read contract of io.source)."""

    def __init__(self) -> None:
        self.i = 0

    def read(self):
        self.i += 1
        if self.i > 3:
            return False, None, 0.0
        return True, np.zeros((4, 4, 3), dtype=np.uint8), self.i / 30.0

    def release(self) -> None:
        pass


def test_capture_thread_reads_until_eof_without_loop():
    q = DropOldestQueue(2)
    th = CaptureThread(lambda: _FakeSrc(), q, FramePacer(30, enabled=False),
                       loop=False)
    th.start()
    th.join(timeout=5)
    assert not th.is_alive() and th.eof
    assert th.frames == 3 and q.qsize() <= 2    # bounded (drop-oldest)


def test_capture_thread_loops_until_source_factory_fails():
    q = DropOldestQueue(2)
    calls = {"n": 0}

    def factory():
        calls["n"] += 1
        if calls["n"] > 2:
            raise RuntimeError("stop the test")
        return _FakeSrc()

    th = CaptureThread(factory, q, FramePacer(30, enabled=False), loop=True,
                       on_restart=lambda: None)
    th.start()
    th.join(timeout=5)
    assert not th.is_alive() and th.eof
    assert calls["n"] == 3 and th.frames == 6   # two full laps


# --------------------------------------------------------------- RunStats ---
def test_run_stats_summary_percentiles_and_counts():
    s = RunStats()
    for v in (10, 20, 30, 40, 50):
        s.add_lat("infer_ms", v)
    s.inc("segments")
    s.set_count("words", 7)
    s.set_max("ui_gap", 5.0)
    s.set_max("ui_gap", 3.0)                    # max, not last
    s.set_max("frame_gap", 12.0)
    out = s.summary()
    inf = out["latency_ms"]["infer_ms"]
    assert inf == {"n": 5, "p50": 30, "p95": 50, "max": 50}
    assert out["latency_ms"]["llm_ms"]["p50"] is None   # empty stage
    assert out["counts"]["segments"] == 1 and out["counts"]["words"] == 7
    assert out["ui_max_gap_ms"] == 5.0
    assert out["frame_gap_max_ms"] == 12.0


def test_run_stats_thread_safe_under_contention():
    s = RunStats()

    def worker() -> None:
        for _ in range(200):
            s.add_lat("landmark_ms", 1.0)
            s.inc("segments")

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    out = s.summary()
    assert out["latency_ms"]["landmark_ms"]["n"] == 800
    assert out["counts"]["segments"] == 800


# --------------------------------------------------------------- EventLog ---
def test_event_log_jsonl_and_snapshots(tmp_path):
    cfg = {"a": 1, "words": {"tau": 0.2}}
    log = EventLog(runs_dir=tmp_path, tag="t", cfg=cfg)
    log.event("segment", ms=1.5, kept=True)
    log.event("word", bangla="x", status="accepted")
    assert log.n_events == 2
    log.close()
    lines = [json.loads(x) for x in
             log.path.read_text(encoding="utf-8").splitlines()]
    assert [e["kind"] for e in lines] == ["segment", "word"]
    assert all("t_mono" in e and "t_wall" in e for e in lines)   # §7.8
    assert lines[0]["ms"] == 1.5 and lines[0]["kept"] is True
    snap = log.dir / "config_snapshot.yaml"
    assert snap.exists() and "tau: 0.2" in snap.read_text(encoding="utf-8")
    env = (log.dir / "env.txt").read_text(encoding="utf-8")
    assert "pip freeze" in env and "python:" in env
    log.event("after_close")                    # ignored, never raises
    assert log.n_events == 2


def test_event_log_is_thread_safe(tmp_path):
    log = EventLog(runs_dir=tmp_path, tag="t")

    def worker() -> None:
        for _ in range(200):
            log.event("x", i=1)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert log.n_events == 800
    assert len(log.path.read_text(encoding="utf-8").splitlines()) == 800
    log.close()


# ---------------------------------------------------------------- Widgets ----
def test_video_panel_frame_fps_state(qapp):
    from bdsl_app.ui.widgets import VideoPanel

    p = VideoPanel()
    p.resize(320, 240)
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    frame[:, :] = (0, 255, 0)
    p.show_frame(frame)                         # never raises offscreen
    p.set_fps("cap 30.0 | proc 25.0")           # combined string (§7.7 FPS)
    assert p.fps.text() == "fps: cap 30.0 | proc 25.0"
    p.set_state("SIGNING")
    assert p.state.text() == "SIGNING"
    p.set_state("PROCESSING")
    assert p.state.text() == "PROCESSING"


def test_model_panel_top5_and_agreement(qapp):
    from bdsl_app.ui.widgets import ModelPanel

    labels = [f"w{i}" for i in range(N)]
    pa, pb = ModelPanel("A"), ModelPanel("B")
    pa.update_out(_out(1), labels)
    pb.update_out(_out(2), labels)
    words = [w.text() for w, _ in pa.rows]
    assert words[0] == "w1"
    assert sum(1 for w in words if w != "-") == 5
    assert pa.rows[0][1].value() == 90          # p=0.9 -> 90 %
    pa.set_agreement(2)
    pb.set_agreement(1)
    assert pa.agree.text() == "DISAGREE" and pb.agree.text() == "DISAGREE"
    pa.set_agreement(1)
    assert pa.agree.text() == "AGREE"


def test_word_chips_click_edit_flow(qapp):
    from bdsl_app.ui.widgets import WordChips

    chips = WordChips()
    got: list = []
    chips.edited.connect(lambda c: got.append([dict(x) for x in c]))
    chips.add_word({"idx": 1, "bangla": "w1", "status": "accepted",
                    "candidates": [(1, "w1"), (2, "w2"), (3, "w3")]})
    chips.add_word({"idx": 2, "bangla": "w2", "status": "uncertain",
                    "candidates": [(2, "w2"), (4, "w4"), (5, "w5")]})
    assert len(chips.chips()) == 2
    chips.apply_edit(0, None)                   # delete chip 0
    assert got[-1][0]["idx"] == 2 and len(got[-1]) == 1
    chips.apply_edit(0, 4)                      # swap to a top-3 candidate
    assert chips.chips()[0]["idx"] == 4
    assert chips.chips()[0]["bangla"] == "w4"
    assert got[-1][0]["bangla"] == "w4"
    chips.clear()
    assert chips.chips() == []


def test_sentence_panel_statuses_and_buttons(qapp):
    from bdsl_app.ui.widgets import SentencePanel

    p = SentencePanel()
    spoken: list = []
    committed: list = []
    p.speak_requested.connect(lambda: spoken.append(1))
    p.commit_requested.connect(lambda: committed.append(1))
    p.set_words("w1 w2")
    p.set_sentence(["w1"], "sentence-bn", "rule",
                   {"llm_wall_ms": 3.0, "tts_ms": 282.0,
                    "commit_to_audio_ms": 285.0})
    assert "w1 w2" in p.raw.text()
    assert "sentence-bn" in p.sentence.text() and "rule" in p.meta.text()
    assert "285" in p.meta.text()               # commit-to-audio visible
    p.set_llm_status("rule 3 ms")
    p.set_tts_status("gtts 282 ms")
    assert p.llm_status.text() == "llm: rule 3 ms"
    assert p.tts_status.text() == "tts: gtts 282 ms"
    p.speak_btn.click()
    p.commit_btn.click()
    assert spoken == [1] and committed == [1]


# ------------------------------------------------------------------ CLI -----
def test_build_parser_multi_video_loop_gap_and_soak():
    from bdsl_app.ui.main_window import build_parser

    args = build_parser().parse_args(
        ["--video", "a.mp4", "b.mp4", "c.mp4",
         "--loop-gap-s", "3", "--soak-s", "600", "--tag", "gate"])
    assert args.video == ["a.mp4", "b.mp4", "c.mp4"]
    assert args.loop_gap_s == 3.0 and args.soak_s == 600.0
    assert args.tag == "gate"
    single = build_parser().parse_args(["--webcam"])
    assert single.video is None and single.webcam is True


# ------------------------------------------------- MainWindow lifecycle -----
class _StubTts:
    """Minimal tts manager stand-in for the composition-root test."""

    class _Backend:
        name = "stub"

    backends: list = []
    last_backend = "stub"

    def speak(self, text: str) -> str | None:
        return None

    def preload(self) -> bool:
        return True


class _StubCorrector:
    def correct(self, words, labels):
        return [], "", "stub"


def _stub_recognizer():
    class _R:
        def predict(self, seg):
            raise AssertionError("no segments expected in this test")
    return _R()


def test_mainwindow_start_stop_lifecycle(qapp, tmp_path):
    """Composition root: threads start, pipeline runs, stop joins cleanly.

    Evidence for §M5 "UI thread never blocks": the stop sequence runs in a
    background thread and comes back through ``run_stopped``; the test would
    hang/timeout if any join deadlocked.  Uses a synthetic 10-frame video
    (never the corpus) and stubs for recognizer/corrector/tts (no network,
    no checkpoint load).
    """
    import cv2

    from bdsl_app.ui.main_window import MainWindow, RunStats

    vid = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"),
                             10.0, (640, 480))
    assert writer.isOpened()
    for _ in range(10):
        writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
    writer.release()

    cfg = {"source": {"target_fps": 30, "mirror_preview": False},
           "segmenter": {"mode": "gated"},
           "words": {"commit_idle_s": 2.0, "vocab_preset": "all"}}
    log = EventLog(runs_dir=tmp_path, tag="lc", cfg=cfg)
    win = MainWindow(cfg, labels=LABELS, recognizer=_stub_recognizer(),
                     corrector=_StubCorrector(), tts=_StubTts(),
                     stats=RunStats(), log=log,
                     kind="video", video=[str(vid)], loop=False,
                     tag="lc", no_play=True)
    try:
        assert win.start_run() is True
        assert win.start_run() is False           # second start refused
        # let the 10-frame video play out, then stop from the "UI thread"
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and win.capture.frames < 10:
            qapp.processEvents()
            time.sleep(0.02)
        assert win.capture.frames == 10           # full clip consumed
        stopped = {"v": False}
        win.bridge.run_stopped.connect(
            lambda: stopped.__setitem__("v", True))
        win.request_stop()
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and not stopped["v"]:
            qapp.processEvents()
            time.sleep(0.02)
        assert stopped["v"]                       # stop finished, no deadlock
        assert not win._running and not win._stopping
        summary = json.loads((log.dir / "summary.json").read_text(
            encoding="utf-8"))
        assert summary["counts"]["frames_captured"] == 10
        assert summary["run"]["video"] == [str(vid)]
        kinds = [json.loads(x)["kind"] for x in
                 log.path.read_text(encoding="utf-8").splitlines()]
        assert "run_start" in kinds and "run_end" in kinds
    finally:
        win.shutdown()
        win.deleteLater()
        qapp.processEvents()
