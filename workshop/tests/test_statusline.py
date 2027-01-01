import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).parents[2] / "deploy/mindforge/workshop/statusline.py"
spec = importlib.util.spec_from_file_location("statusline", PATH)
statusline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(statusline)

# From Qwen Code's own description of what it sends.
SENT = {"session_id": "abc-123", "version": "0.33.1", "model": {"display_name": "qwen4-35b-a3b-balanced", "reasoning_effort": "high"},
        "context_window": {"context_window_size": 262144, "used_percentage": 34.3, "remaining_percentage": 65.7, "current_usage": 45000},
        "workspace": {"current_dir": "/home/friday/friday-py"}}


@pytest.fixture(autouse=True)
def _own_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(statusline, "STARTED", tmp_path / "started")


def test_what_ccstatusline_needs_is_filled_in():
    statusline.convert(SENT, 1000.0)
    made = statusline.convert(SENT, 1754.0)
    assert made["cwd"] == "/home/friday/friday-py" and made["model"]["display_name"] == "Qwen4 35B"
    assert made["context_window"]["current_usage"]["input_tokens"] == 45000 and made["context_window"]["used_percentage"] == 34.3
    assert made["cost"] == {"total_cost_usd": 0, "total_duration_ms": 754000}
    assert SENT["context_window"]["current_usage"] == 45000


def test_sessions_are_timed_apart_and_a_bad_name_stays_in_the_folder():
    statusline.convert(SENT, 1000.0)
    assert statusline.convert({**SENT, "session_id": "../../other"}, 5000.0)["cost"]["total_duration_ms"] == 0
    assert sorted(p.name for p in statusline.STARTED.iterdir()) == ["abc-123", "other"]


def test_an_almost_empty_status():
    made = statusline.convert({}, 1.0)
    assert made["cwd"] and made["context_window"]["current_usage"]["input_tokens"] == 0


def _totals(wrote, took, **more):
    return {**SENT, "metrics": {"models": {"qwen": {"api": {"total_latency_ms": took}, "tokens": {"completion": wrote}}}}, **more}


def test_the_speed_is_the_newest_replys_and_stays_until_the_next():
    assert statusline.reply_speed(_totals(0, 0)) == "Speed: -"
    assert statusline.reply_speed(_totals(900, 10000)) == "Speed: 90 tok/s"
    assert statusline.reply_speed(_totals(900, 10000)) == "Speed: 90 tok/s"
    assert statusline.reply_speed(_totals(1100, 15000)) == "Speed: 40 tok/s"
    assert statusline.reply_speed(_totals(100, 1000, session_id="other")) == "Speed: 100 tok/s"


def test_the_speed_when_the_totals_begin_again_or_the_file_is_damaged():
    statusline.reply_speed(_totals(900, 10000))
    assert statusline.reply_speed(_totals(50, 1000)) == "Speed: 50 tok/s"
    statusline.mark_for("abc-123").with_suffix(".speed").write_text("{}")
    assert statusline.reply_speed(_totals(80, 1000)) == "Speed: 80 tok/s"


def test_no_speed_without_figures():
    assert statusline.reply_speed({}) == "Speed: -" and statusline.reply_speed({"metrics": {"models": {}}}) == "Speed: -"
