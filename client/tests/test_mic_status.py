import numpy as np

from mic_status import MicStatus, parse_list

YETI = "alsa_input.usb-Generic_Blue_Microphones-00.analog-stereo"
MICS = (
    f"{YETI}\tBlue Microphones Analog Stereo\n"
    "alsa_input.headset\tHeadset Mic\n"
    f"current\t{YETI}\n"
    "canceller\tyes\n"
)
SPEAKERS = "arctis\tArctis Nova Pro\nhdmi\tHDMI\ncurrent\tarctis\ncanceller\tyes\n"
LOUD = (np.ones(1280, dtype=np.int16) * 1000).tobytes()
ZERO = bytes(2560)


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def make(mics=MICS, speakers=SPEAKERS):
    clock = Clock()
    lists = {"mics": mics, "speakers": speakers}

    def lister(kind):
        def run():
            value = lists[kind]
            if isinstance(value, Exception):
                raise value
            return value
        return run

    status = MicStatus(list_mics=lister("mics"), list_speakers=lister("speakers"), clock=clock)
    return status, clock, lists


def test_parse_list():
    devices, current, canceller = parse_list(MICS)
    assert devices == [
        {"name": YETI, "label": "Blue Microphones Analog Stereo"},
        {"name": "alsa_input.headset", "label": "Headset Mic"},
    ]
    assert current == YETI and canceller is True
    assert parse_list(None) == ([], "", False)


def test_working_when_chunks_have_sound():
    status, clock, _ = make()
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
        "speakers": [{"name": "arctis", "label": "Arctis Nova Pro"}, {"name": "hdmi", "label": "HDMI"}],
        "current_speakers": "arctis",
    }


def test_no_blocks_yet_is_reconnecting():
    status, _, _ = make()
    assert status.check()["status"] == "stalled"


def test_all_zero_blocks_for_three_seconds_is_silent():
    status, clock, _ = make()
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


def test_unplugged_when_the_mic_is_missing():
    status, _, _ = make(mics=f"alsa_input.headset\tHeadset Mic\ncurrent\t{YETI}\ncanceller\tyes\n")
    status.feed_chunk(LOUD)
    result = status.check()
    assert result["status"] == "unplugged"
    assert result["device"] == YETI  # no label to show once it's gone


def test_no_canceller_when_ec_source_is_missing():
    status, _, lists = make(mics=MICS.replace("canceller\tyes", "canceller\tno"))
    status.feed_chunk(LOUD)
    assert status.check()["status"] == "no_canceller"
    lists["mics"] = None  # the script refused: the canceller is off
    assert status.check()["status"] == "no_canceller"
    lists["mics"] = OSError("no bash")
    assert status.check()["status"] == "no_canceller"


def test_stalled_until_the_next_chunk():
    status, _, _ = make()
    status.feed_chunk(LOUD)
    status.on_event("stalled")
    assert status.check()["status"] == "stalled"
    status.on_event("chunk")
    status.feed_chunk(LOUD)
    assert status.check()["status"] == "working"


def test_level_is_the_latest_chunks_rms():
    status, _, _ = make()
    assert status.level() == 0
    status.feed_chunk(LOUD)
    assert abs(status.level() - 1000 / 32768) < 1e-6
    status.feed_chunk(ZERO)
    assert status.level() == 0
