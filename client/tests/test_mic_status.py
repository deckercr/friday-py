import json
import subprocess

import numpy as np

from mic_status import MicStatus, parse_devices, pactl_lister, read_state

YETI = "alsa_input.usb-Generic_Blue_Microphones_LT_2351SQ000VB862900046_111000-00.analog-stereo"
ARCTIS = "alsa_output.usb-SteelSeries_Arctis_Nova_Pro_Wireless-00.analog-stereo"


def _pactl(rows):
    """Real-shaped `pactl -f json list sources|sinks` output (trimmed fields)."""
    return json.dumps([
        {"index": i, "state": "SUSPENDED", "name": name, "description": label, "driver": "PipeWire",
         "sample_specification": "s16le 2ch 48000Hz", "properties": {"node.name": name}}
        for i, (name, label) in enumerate(rows)
    ])


SOURCES = _pactl([
    (YETI, "Blue Microphones Analog Stereo"),
    (ARCTIS + ".monitor", "Monitor of Arctis Nova Pro Wireless Analog Stereo"),
    ("alsa_input.headset", "Headset Mic"),
    ("friday-ec-source", "Echo-cancelled mic"),
])
SINKS = _pactl([
    (ARCTIS, "Arctis Nova Pro Wireless Analog Stereo"),
    ("alsa_output.hdmi", "HDMI"),
    ("friday-ec-sink", "Echo-cancelled speakers"),
])
LOUD = (np.ones(1280, dtype=np.int16) * 1000).tobytes()
ZERO = bytes(2560)


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def make(tmp_path, sources=SOURCES, sinks=SINKS, state=f"speakers={ARCTIS}\nmic={YETI}\n"):
    clock = Clock()
    lists = {"sources": sources, "sinks": sinks}

    def run_pactl(kind):
        value = lists[kind]
        if isinstance(value, Exception):
            raise value
        return value

    state_path = tmp_path / "echo-cancel.devices"
    if state is not None:
        state_path.write_text(state)
    status = MicStatus(run_pactl=run_pactl, state_path=state_path, clock=clock)
    return status, clock, lists


def test_parse_devices_drops_monitors_and_canceller_nodes():
    devices, names = parse_devices(SOURCES)
    assert devices == [
        {"name": YETI, "label": "Blue Microphones Analog Stereo"},
        {"name": "alsa_input.headset", "label": "Headset Mic"},
    ]
    assert "friday-ec-source" in names
    assert parse_devices(None) == ([], set())
    assert parse_devices("not json") == ([], set())


def test_read_state(tmp_path):
    path = tmp_path / "state"
    path.write_text(f"speakers={ARCTIS}\nmic={YETI}\n")
    assert read_state(path) == {"speakers": ARCTIS, "mic": YETI}
    assert read_state(tmp_path / "missing") == {}


def test_pactl_lister_runs_pactl_directly():
    calls = []

    class Result:
        returncode, stdout = 0, SOURCES

    def runner(command, **kwargs):
        calls.append((command, kwargs))
        return Result()

    assert pactl_lister(runner)("sources") == SOURCES
    command, kwargs = calls[0]
    assert command == ["pactl", "-f", "json", "list", "sources"]
    assert kwargs["timeout"] == 2 and "shell" not in kwargs

    Result.returncode = 1
    assert pactl_lister(runner)("sinks") is None

    def timing_out(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 2)

    assert pactl_lister(timing_out)("sources") is None


def test_working_when_chunks_have_sound(tmp_path):
    status, clock, _ = make(tmp_path)
    status.feed_chunk(LOUD)
    result = status.check()
    assert result == {
        "status": "working",
        "device": "Blue Microphones Analog Stereo",
        "current": YETI,
        "mics": [
            {"name": YETI, "label": "Blue Microphones Analog Stereo"},
            {"name": "alsa_input.headset", "label": "Headset Mic"},
        ],
        "speakers": [
            {"name": ARCTIS, "label": "Arctis Nova Pro Wireless Analog Stereo"},
            {"name": "alsa_output.hdmi", "label": "HDMI"},
        ],
        "current_speakers": ARCTIS,
        "volume": None,
        "base_volume": None,
        "speakers_volume": None,
    }


def test_no_blocks_yet_is_reconnecting(tmp_path):
    status, _, _ = make(tmp_path)
    assert status.check()["status"] == "stalled"


def test_all_zero_blocks_for_three_seconds_is_silent(tmp_path):
    status, clock, _ = make(tmp_path)
    status.feed_chunk(LOUD)
    status.feed_chunk(ZERO)
    clock.now += 2.9
    status.feed_chunk(ZERO)
    assert status.check()["status"] == "working"
    clock.now += 0.1
    status.feed_chunk(ZERO)
    assert status.check()["status"] == "silent"
    status.feed_chunk(LOUD)  # any sound at all ends it
    assert status.check()["status"] == "working"


def test_unplugged_when_the_mic_is_missing(tmp_path):
    status, _, _ = make(tmp_path, sources=_pactl([("alsa_input.headset", "Headset Mic"), ("friday-ec-source", "x")]))
    status.feed_chunk(LOUD)
    result = status.check()
    assert result["status"] == "unplugged"
    assert result["device"] == YETI  # no label to show once it's gone


def test_no_canceller_when_ec_source_is_missing(tmp_path):
    status, _, lists = make(tmp_path, sources=_pactl([(YETI, "Blue Microphones Analog Stereo")]))
    status.feed_chunk(LOUD)
    result = status.check()
    assert result["status"] == "no_canceller"
    assert result["mics"] == [{"name": YETI, "label": "Blue Microphones Analog Stereo"}]


def test_pactl_failing_reads_as_no_canceller(tmp_path):
    status, _, lists = make(tmp_path)
    status.feed_chunk(LOUD)
    lists["sources"] = None  # pactl exited non-zero
    result = status.check()
    assert result["status"] == "no_canceller" and result["mics"] == []
    lists["sources"] = OSError("no pactl")
    assert status.check()["status"] == "no_canceller"


def test_no_state_file_means_no_current_device(tmp_path):
    status, _, _ = make(tmp_path, state=None)
    status.feed_chunk(LOUD)
    result = status.check()
    assert result["current"] == "" and result["current_speakers"] == "" and result["device"] == ""
    assert result["status"] == "working"  # nothing chosen, so nothing is unplugged


def test_state_file_is_read_on_every_check(tmp_path):
    status, _, _ = make(tmp_path)
    status.feed_chunk(LOUD)
    assert status.check()["current"] == YETI
    (tmp_path / "echo-cancel.devices").write_text("speakers=alsa_output.hdmi\nmic=alsa_input.headset\n")
    result = status.check()
    assert result["current"] == "alsa_input.headset" and result["device"] == "Headset Mic"
    assert result["current_speakers"] == "alsa_output.hdmi"


def test_stalled_until_the_next_chunk(tmp_path):
    status, _, _ = make(tmp_path)
    status.feed_chunk(LOUD)
    status.on_event("stalled")
    assert status.check()["status"] == "stalled"
    status.on_event("chunk")
    status.feed_chunk(LOUD)
    assert status.check()["status"] == "working"


def _tone(rms):
    """A block whose RMS is `rms` (a square wave of +/- rms)."""
    return (np.array([rms, -rms] * 640, dtype=np.int16)).tobytes()


def test_level_maps_the_latest_block_to_a_meter_position(tmp_path):
    status, _, _ = make(tmp_path)
    assert status.level() == 0
    status.feed_chunk(ZERO)
    assert status.level() == 0
    status.feed_chunk(_tone(96))      # a quiet room
    assert status.level() < 0.05
    status.feed_chunk(_tone(3000))    # normal speech
    assert 0.3 < status.level() < 0.8
    status.feed_chunk(_tone(25000))   # shouting
    assert status.level() == 1.0
    status.feed_chunk(_tone(32767))
    assert status.level() == 1.0


def test_without_a_device_check_the_status_comes_from_the_sound(tmp_path):
    no_canceller = _pactl([(YETI, "Blue Microphones Analog Stereo")])
    status, clock, lists = make(tmp_path, sources=no_canceller)
    status.feed_chunk(LOUD)
    assert status.check(devices=True)["status"] == "no_canceller"
    result = status.check(devices=False)  # the device facts are not kept
    assert result["status"] == "working"
    assert result["mics"] == [{"name": YETI, "label": "Blue Microphones Analog Stereo"}]  # last lists kept
    lists["sources"] = None  # pactl would fail now, but it is not asked
    status.feed_chunk(ZERO)
    clock.now += 3.0
    status.feed_chunk(ZERO)
    result = status.check(devices=False)
    assert result["status"] == "silent"
    assert result["mics"] == [{"name": YETI, "label": "Blue Microphones Analog Stereo"}]
    status.on_event("stalled")
    assert status.check(devices=False)["status"] == "stalled"


def test_sound_only_never_reports_unplugged(tmp_path):
    status, _, _ = make(tmp_path, sources=_pactl([("alsa_input.headset", "Headset Mic"), ("friday-ec-source", "x")]))
    status.feed_chunk(LOUD)
    assert status.check(devices=True)["status"] == "unplugged"
    assert status.check(devices=False)["status"] == "working"


def test_a_long_stall_reads_as_silent(tmp_path):
    status, clock, _ = make(tmp_path)
    status.feed_chunk(LOUD)
    status.on_event("stalled")
    clock.now += 5.9
    assert status.check()["status"] == "stalled"
    clock.now += 0.1
    assert status.check()["status"] == "silent"
    status.on_event("stalled")  # another replacement doesn't restart the count
    assert status.check()["status"] == "silent"
    status.feed_chunk(LOUD)
    assert status.check()["status"] == "working"


def _with_volume(name, label, volumes, base):
    return {"name": name, "description": label,
            "volume": {f"ch{i}": {"value": 1, "value_percent": f"{v}%"} for i, v in enumerate(volumes)},
            "base_volume": {"value": 1, "value_percent": f"{base}%", "db": "0 dB"}} if base is not None else \
        {"name": name, "description": label}


def test_check_reports_the_current_mics_volume_and_normal_level(tmp_path):
    sources = json.dumps([
        _with_volume(YETI, "Yeti", [100, 99], 10),
        _with_volume("friday-ec-source", "ec", [100], 100),
    ])
    status, clock, lists = make(tmp_path, sources=sources)
    report = status.check()
    assert report["volume"] == 100 and report["base_volume"] == 10  # average of 100 and 99, rounded


def test_volume_is_none_when_unknown(tmp_path):
    status, clock, lists = make(tmp_path)  # no volume fields at all
    report = status.check()
    assert report["volume"] is None and report["base_volume"] is None
    status, clock, lists = make(tmp_path, state=None)
    assert status.check()["volume"] is None


def test_check_reports_the_current_speakers_volume(tmp_path):
    sinks = json.dumps([
        _with_volume(ARCTIS, "Arctis", [42, 43, 44], 100),
        _with_volume("friday-ec-sink", "ec", [100], 100),
    ])
    status, clock, lists = make(tmp_path, sinks=sinks)
    assert status.check()["speakers_volume"] == 43  # average of the channels
    status, clock, lists = make(tmp_path, sinks=json.dumps([_with_volume("other", "Other", [70], 100)]))
    assert status.check()["speakers_volume"] is None  # the speakers aren't there
    status, clock, lists = make(tmp_path, state=None)
    assert status.check()["speakers_volume"] is None


def test_current_speakers_reads_the_state_file(tmp_path):
    status, clock, lists = make(tmp_path)
    assert status.current_speakers() == ARCTIS


def test_current_mic_reads_the_state_file(tmp_path):
    status, clock, lists = make(tmp_path)
    assert status.current_mic() == YETI
    (tmp_path / "other").mkdir()
    status, clock, lists = make(tmp_path / "other", state=None)
    assert status.current_mic() == ""
