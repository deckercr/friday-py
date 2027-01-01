import io
import json
import wave

import pytest

import app as app_module
from app import FridayApp
from heat import HeatWatch, all_clear_text, warning_text
from tests.test_app import BargePlayer, FakeClient, FakeFeed, FakeListener, _send

SPOKEN = "My graphics card is at 88 degrees and has been hot for a while. You may want to check on me."
COOLED = "My graphics card has cooled down to 72 degrees. All is well again."


def _told(*readings):
    """(time, temperature) pairs -> when it said what."""
    watch = HeatWatch()
    return [(now, what) for now, temp in readings if (what := watch.reading(temp, now))]


def _watch(*readings):
    return [now for now, what in _told(*readings) if what == "hot"]


def _run(start, end, temp):
    return [(t, temp) for t in range(start, end, 10)]


def test_it_warns_after_thirty_seconds_and_not_before():
    assert _watch((0, 87), (10, 88), (20, 87), (30, 87), (40, 90)) == [30]
    assert _watch((0, 87), (10, 88), (20, 86), (30, 87), (40, 87), (50, 87)) == []


def test_it_reminds_every_ten_minutes_until_it_cools():
    hot = [(t, 88) for t in range(0, 1300, 10)]
    assert _watch(*hot) == [30, 630, 1230]


def test_the_all_clear_comes_once_after_thirty_cool_seconds_and_only_after_a_warning():
    assert _told(*_run(0, 40, 88), *_run(40, 200, 79)) == [(30, "hot"), (70, "cool")]
    assert _told(*_run(0, 30, 88), *_run(30, 200, 60)) == []
    assert _told(*_run(0, 40, 88), *_run(40, 200, 80)) == [(30, "hot")]


def test_a_short_dip_does_not_start_over_but_cooling_does():
    for dip in (82, 79):
        assert _told(*_run(0, 40, 88), (40, dip), *_run(50, 100, 88), *_run(100, 120, 79), (120, 81), *_run(130, 150, 79)) == [(30, "hot")]
    assert _told(*_run(0, 40, 88), *_run(40, 80, 79), *_run(80, 120, 88)) == [(30, "hot"), (70, "cool"), (110, "hot")]


def test_the_seconds_asleep_do_not_count_as_cool():
    assert _told(*_run(0, 40, 88), (40, 79), (3600, 50), (3610, 50), (3620, 50), (3630, 50)) == [(30, "hot"), (3630, "cool")]


def test_a_missed_reading_changes_nothing_but_a_long_gap_starts_over():
    assert _watch((0, 88), (10, None), (20, None), (30, 88)) == [30]
    assert _watch((0, 88), (3600, 88), (3610, 88)) == []  # the laptop slept


# --- the tray app ---------------------------------------------------------------


class Listener(FakeListener):
    def __init__(self, idle=True):
        super().__init__()
        self.idle = idle
        self.muted = None

    def begin_typed_turn(self):
        self.calls.append("begin")
        return self.idle

    def set_muted(self, muted):
        self.calls.append(("muted", muted))


def _wav(rate=32000, pcm=b"\x01\x00\x02\x00"):
    out = io.BytesIO()
    with wave.open(out, "wb") as sound:
        sound.setnchannels(1), sound.setsampwidth(2), sound.setframerate(rate), sound.writeframes(pcm)
    return out.getvalue()


class Page:
    """Mindforge as the tray asks it."""

    def __init__(self, temp=88, sound=None, broken=False):
        self.temp, self.sound, self.broken, self.asked = temp, _wav() if sound is None else sound, broken, []

    def fetch(self, method, path, body=None, timeout=None):
        self.asked.append((method, path, body))
        if self.broken:
            raise OSError("gone")
        if path == "/api/status":
            return json.dumps({"gpu": {"temp_c": self.temp}}).encode()
        return self.sound


def _heat_app(monkeypatch, page, idle=True):
    feed, player = FakeFeed(), BargePlayer()
    monkeypatch.setattr("app.Player", lambda: player)
    app = FridayApp(server_url="ws://test", wake_models=[], feed=feed)
    app._listener, app._page = Listener(idle), page
    app.told = []
    app._notify = app.told.append
    return app, feed, player


def _heat_up(app, start=0):
    for now in range(start, start + 40, 10):
        app._check_heat(now)


def test_a_hot_card_is_told_three_ways(monkeypatch):
    page = Page()
    app, feed, player = _heat_app(monkeypatch, page)
    _heat_up(app)
    assert app.told == [SPOKEN] == [warning_text(88)]
    assert feed.events == [{"type": "warning", "text": SPOKEN}]
    assert player.writes == []  # until its turn comes
    app._say_heat(60)
    assert player.writes == [b"\x01\x00\x02\x00"] and player.closed
    assert ("POST", "/api/heat-warning", {"temp_c": 88}) in page.asked
    assert app._listener.calls[-1] == ("finished", False)  # keeps the window it had, opens none
    app._say_heat(60)
    assert len(player.writes) == 1  # once


def test_it_waits_while_someone_talks(monkeypatch):
    app, _, player = _heat_app(monkeypatch, Page(), idle=False)
    _heat_up(app)
    app._say_heat(60)
    assert player.writes == []
    app._listener.idle = True
    app._say_heat(60)
    assert len(player.writes) == 1


def test_it_is_not_said_once_the_card_cooled(monkeypatch):
    page = Page()
    app, _, player = _heat_app(monkeypatch, page, idle=False)
    _heat_up(app)
    page.temp, app._listener.idle = 79, True
    app._check_heat(40)
    app._say_heat(60)
    assert player.writes == [] and app.told == [SPOKEN]


def _cool_down(app, page, temp=72, start=40):
    page.temp = temp
    for now in range(start, start + 40, 10):
        app._check_heat(now)


def test_the_all_clear_is_told_three_ways_too(monkeypatch):
    page = Page()
    app, feed, player = _heat_app(monkeypatch, page)
    _heat_up(app)
    app._say_heat(60)
    _cool_down(app, page)
    assert app.told == [SPOKEN, COOLED] and all_clear_text(72) == COOLED
    assert feed.events == [{"type": "warning", "text": SPOKEN}, {"type": "all_clear", "text": COOLED}]
    app._say_heat(60)
    app._say_heat(60)
    assert len(player.writes) == 2
    assert page.asked[-1] == ("POST", "/api/heat-warning", {"temp_c": 72, "cooled": True})


def test_an_all_clear_that_no_longer_holds_is_not_said(monkeypatch):
    page = Page()
    app, _, player = _heat_app(monkeypatch, page, idle=False)
    _heat_up(app)
    _cool_down(app, page)
    page.temp, app._listener.idle = 84, True
    app._check_heat(80)
    app._say_heat(60)
    assert player.writes == []


def test_a_muted_voice_only_writes_the_all_clear(monkeypatch):
    page = Page()
    app, feed, player = _heat_app(monkeypatch, page)
    app._voice_muted = True
    _heat_up(app)
    _cool_down(app, page)
    app._say_heat(60)
    assert player.writes == [] and app.told == [SPOKEN, COOLED] and len(feed.events) == 2


def test_a_muted_voice_only_writes_it(monkeypatch):
    app, feed, player = _heat_app(monkeypatch, Page())
    app._voice_muted = True
    _heat_up(app)
    app._say_heat(60)
    app._voice_muted = False
    app._say_heat(60)
    assert player.writes == [] and len(feed.events) == 1


def test_it_is_not_said_after_a_long_time_without_readings(monkeypatch):
    page = Page()
    app, _, player = _heat_app(monkeypatch, page, idle=False)
    _heat_up(app)
    page.broken = True
    app._check_heat(60)
    assert app._heat_to_say == "hot"  # a short gap changes nothing
    app._check_heat(100)
    page.broken, app._listener.idle = False, True
    app._say_heat(60)
    assert player.writes == []


@pytest.mark.parametrize("late, said", [(60, True), (61, False)])
def test_the_age_of_the_reading_counts_when_she_speaks(monkeypatch, late, said):
    page = Page()
    app, _, player = _heat_app(monkeypatch, page, idle=False)
    _heat_up(app)
    page.broken = True
    read_at = app._heat_read_at
    app._check_heat(read_at + 60)  # the next look is ten seconds away
    app._listener.idle, page.broken = True, False
    app._say_heat(read_at + late)
    assert bool(player.writes) is said
    assert app._heat_to_say is None


def test_muting_her_voice_silences_the_warning_too(monkeypatch):
    page = Page()
    app, _, player = _heat_app(monkeypatch, page)
    seen = []
    player.write = lambda pcm: (seen.append(player.silent), app._set_voice_muted(not app._voice_muted), seen.append(player.silent))
    _heat_up(app)
    app._say_heat(60)
    assert seen == [False, True]
    fetch = page.fetch
    page.fetch = lambda *a, **k: (app._set_voice_muted(True), fetch(*a, **k))[1]  # while its sound is fetched
    app._voice_muted, app._heat_to_say = False, "hot"
    app._say_heat(60)
    assert seen[2] is True


@pytest.mark.parametrize("sound", [b"not a wav", b""])
def test_no_sound_still_leaves_the_other_two(monkeypatch, sound):
    app, feed, player = _heat_app(monkeypatch, Page(sound=sound))
    _heat_up(app)
    app._say_heat(60)
    assert app.told and feed.events and player.writes == []
    assert app._listener.calls == [] or app._listener.calls[-1] == ("finished", False)


def test_mindforge_out_of_reach_or_odd_answers_never_raise(monkeypatch):
    app, feed, _ = _heat_app(monkeypatch, Page(broken=True))
    _heat_up(app)
    app._page = Page()
    for answer in (b"[]", b"{}", b'{"gpu": null}', b'{"gpu": {"temp_c": "hot"}}', b"\xff"):
        app._page.fetch = lambda *a, _answer=answer, **k: _answer
        app._check_heat(100)
    assert feed.events == [] and app.told == []


def test_a_pretend_temperature_for_trying_it_out(monkeypatch, tmp_path):
    app, feed, _ = _heat_app(monkeypatch, Page(temp=40))
    monkeypatch.setattr(app_module, "PRETEND_TEMP_PATH", tmp_path / "pretend-temp")
    (tmp_path / "pretend-temp").write_text("91\n")
    _heat_up(app)
    assert feed.events == [{"type": "warning", "text": warning_text(91)}]
    (tmp_path / "pretend-temp").write_text("nonsense")
    app._check_heat(50)
    assert app._heat_temp == 40


# --- muting because she was asked to --------------------------------------------


def _mute_app(monkeypatch, *events):
    app, feed, player = _heat_app(monkeypatch, None)
    app._client = FakeClient([("transcript", "mute"), *events, ("response_text", "Okay."), ("sample_rate", 16000),
                              ("audio", b"\x01")])
    return app, feed, player


def _switches(app):
    return app._muted, app._voice_muted


@pytest.mark.parametrize("what, expected", [("mic", (True, False)), ("voice", (False, True)), ("both", (True, True))])
def test_a_mute_waits_for_the_end_of_her_reply(monkeypatch, what, expected):
    app, feed, player = _mute_app(monkeypatch, ("mute", (what, True)))
    during = []
    write = player.write
    player.write = lambda pcm: (during.append(_switches(app)), write(pcm))
    _send(app)
    assert during == [(False, False)] and _switches(app) == expected
    if expected[0]:
        calls = app._listener.calls
        assert calls.index(("muted", True)) < calls.index(("finished", True))


@pytest.mark.parametrize("what, expected", [("mic", (False, True)), ("voice", (True, False)), ("both", (False, False))])
def test_an_unmute_counts_at_once(monkeypatch, what, expected):
    app, feed, player = _mute_app(monkeypatch, ("mute", (what, False)))
    app._muted = app._voice_muted = True
    during = []
    write = player.write
    player.write = lambda pcm: (during.append(_switches(app)), write(pcm))
    _send(app)
    assert during == [expected] and _switches(app) == expected


def test_the_last_word_counts(monkeypatch):
    app, *_ = _mute_app(monkeypatch, ("mute", ("both", True)), ("mute", ("mic", False)))
    _send(app)
    assert _switches(app) == (False, True)


def test_muting_what_is_muted_changes_nothing(monkeypatch):
    app, *_ = _mute_app(monkeypatch, ("mute", ("voice", True)))
    app._voice_muted = True
    _send(app)
    assert _switches(app) == (False, True)


def test_a_lost_connection_still_mutes(monkeypatch):
    class Dies(FakeClient):
        def stream_turn(self, outbox, mic="unknown"):
            yield ("turn_end", False)
            yield ("mute", ("both", True))
            raise OSError("gone")

    app, *_ = _mute_app(monkeypatch)
    app._client = Dies([])
    _send(app)
    assert _switches(app) == (True, True)


def test_words_spoken_over_her_are_answered_before_the_mic_goes_off(monkeypatch):
    app, *_ = _mute_app(monkeypatch)
    app._ask_mute("both", True)
    app._apply_mutes(stopped=True)
    assert _switches(app) == (False, True)
    app._apply_mutes(stopped=False)
    assert _switches(app) == (True, True)


def test_odd_mutes_are_ignored(monkeypatch):
    app, *_ = _mute_app(monkeypatch)
    for what, muted in (("tv", True), (None, True), ("mic", "yes"), (["mic"], True)):
        app._ask_mute(what, muted)
    app._apply_mutes(stopped=False)
    assert _switches(app) == (False, False)


def test_talking_over_the_warning_starts_nothing(monkeypatch):
    import numpy as np

    app, _, player = _heat_app(monkeypatch, Page())
    app._listener = FridayApp(server_url="ws://test", wake_models=[], feed=FakeFeed())._listener
    loud = (np.ones(1280, dtype=np.int16) * 6000).tobytes()
    states, lights = [], []
    monkeypatch.setattr(app, "_set_light", lambda: lights.append(app._speaking))

    def write(pcm):
        for _ in range(20):
            app._listener.process_chunk(loud)
        states.append(app._listener._state)

    player.write = write
    _heat_up(app)
    app._say_heat(60)
    assert states == ["sending"] and app._listener._state == "listening"
    assert lights == [True, False]
