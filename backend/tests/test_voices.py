import base64
import json

import numpy as np
import pytest

from app.turn_stream import CHUNK_BYTES
from app.voices import FORGET_SECONDS, HER_NAME_FIRST, PIECE_CHUNKS, Piece, Voices, for_her, keep, others, only_stop, over_her, wants_quiet

ME, FRIEND, TV, STRANGER = 400, 700, 1500, 2200


def sound(freq, loud, chunks=PIECE_CHUNKS):
    t = np.arange(chunks * 1280) / 16000
    return (np.sin(2 * np.pi * freq * t) * loud * np.sqrt(2)).astype("<i2").tobytes()


class ToneVoiceId:
    """Each tone is a voice: its embedding says how much of each it holds."""
    tones = (ME, FRIEND, TV, STRANGER)
    people = {1: ME, 4: FRIEND}

    def __init__(self):
        self.broken = False

    def embed(self, pcm):
        if self.broken:
            raise OSError("down")
        s = np.frombuffer(pcm, dtype="<i2").astype(float)
        t = np.arange(len(s)) / 16000
        return [abs(np.sum(s * np.exp(-2j * np.pi * f * t))) for f in self.tones]

    def scores(self, embedding, mic):
        return {p: float(embedding[self.tones.index(f)]) for p, f in self.people.items()}


@pytest.fixture
def voices():
    return Voices(ToneVoiceId())


def judge(voices, freq, loud, limit=1500, level=4000, chunks=PIECE_CHUNKS):
    pcm = sound(freq, loud, chunks) + bytes((PIECE_CHUNKS - chunks) * CHUNK_BYTES)
    return voices.judge(pcm, 0, limit, level, "mic")


def test_only_the_voice_that_called_her_is_followed(voices):
    assert voices.join(sound(ME, 4000), "mic") and len(voices) == 1
    assert judge(voices, ME, 4000).theirs
    assert not judge(voices, TV, 4000).theirs
    assert not judge(voices, FRIEND, 4000).theirs


def test_a_second_person_joins_and_the_first_stays(voices):
    voices.join(sound(ME, 4000), "mic")
    voices.join(sound(FRIEND, 4000), "mic")
    voices.join(sound(ME, 4000), "mic")
    assert len(voices) == 2 and judge(voices, ME, 4000).theirs and judge(voices, FRIEND, 4000).theirs


def test_a_stranger_is_followed_by_what_was_just_heard(voices):
    voices.join(sound(STRANGER, 4000), "mic")
    assert judge(voices, STRANGER, 4000).theirs and not judge(voices, TV, 4000).theirs


def test_a_short_yes_counts_and_too_little_sound_cannot_be_judged(voices):
    voices.join(sound(ME, 4000), "mic")
    assert judge(voices, ME, 4000, chunks=2).theirs
    assert judge(voices, ME, 4000, chunks=1) is None
    assert judge(voices, TV, 1000) is None  # under the room's limit


def test_without_voice_id_loudness_decides(voices):
    voices.join(sound(ME, 4000), "mic")
    voices._voiceid.broken = True
    assert judge(voices, TV, 4000).theirs and not voices.join(sound(TV, 4000), "mic")


def test_a_talk_long_over_is_forgotten():
    now = [0.0]
    voices = Voices(ToneVoiceId(), clock=lambda: now[0])
    voices.join(sound(ME, 4000), "mic")
    now[0] = FORGET_SECONDS
    voices.opened()
    assert len(voices) == 1
    now[0] += 1
    voices.opened()
    assert len(voices) == 0


def test_keep_drops_the_tv_between_and_after_the_words():
    talk, tv = sound(ME, 4000), sound(TV, 1000, 60)
    kept = keep(talk + tv + talk, 1500, [])
    assert len(kept) == (12 + 6 + 6 + 12) * CHUNK_BYTES
    assert keep(talk + tv, 300, []) == talk + tv      # a quiet room changes nothing
    assert keep(sound(ME, 4000, 2), 1500, []) == sound(ME, 4000, 2)
    assert keep(b"", 1500, []) == b""


def test_keep_drops_somebody_else_as_loud_but_far_from_the_followed_voice():
    pcm = sound(ME, 4000, 12) + sound(TV, 4000, 60)
    pieces = [Piece(0, .6, 4000, .96, True), Piece(12, .05, 4000, .96, False), Piece(48, .05, 4000, .96, False)]
    assert len(keep(pcm, 300, pieces)) == 60 * CHUNK_BYTES


def test_keep_ends_with_the_followed_voice_when_the_tv_gets_loud():
    pcm = sound(ME, 4000, 12) + sound(TV, 2000, 24)
    mine, other = Piece(0, .6, 4000, .96, True), [Piece(n, .05, 2000, .96, False) for n in (12, 18, 24)]
    assert len(keep(pcm, 1500, [mine, *other])) == 18 * CHUNK_BYTES
    unsure = Piece(18, .18, 2000, .96, False)  # may still be them
    assert len(keep(pcm, 1500, [mine, other[0], unsure])) == 36 * CHUNK_BYTES


def test_one_lucky_match_among_many_is_not_enough():
    def piece(score, theirs):
        return Piece(0, score, 4000, .96, theirs)
    other = piece(.05, False)
    assert for_her([piece(.22, True)]) and for_her([piece(.22, True), other])
    assert not for_her([piece(.22, True), other, other]) and not for_her([other]) and not for_her([])
    assert for_her([piece(.31, True), other, other, other])


def test_in_a_noisy_room_somebody_with_samples_is_known_by_those_alone(voices):
    from app.voiceid import VoiceMatch
    voices.join(sound(ME, 4000), "mic")
    mixed = VoiceMatch("scored", 3.0, "mic", best_person_id=1, best_score=.6, embedding=[1, 0, 1, 0])
    voices.learn(mixed, noisy=True)
    assert not judge(voices, TV, 4000).theirs
    voices.learn(VoiceMatch("scored", 3.0, "mic", best_person_id=1, best_score=.6, embedding=[1, 0, 0, 0]))
    assert len(voices._voices[0].heard) == 1


def test_only_her_name_or_an_introduction_brings_a_voice_in(voices):
    from app.voiceid import VoiceMatch
    voices.join(sound(ME, 4000), "mic")
    voices.learn(VoiceMatch("scored", 3.0, "mic", best_person_id=4, best_score=.6, embedding=[0, 1, 0, 0]))
    assert len(voices) == 1 and not judge(voices, FRIEND, 4000).theirs
    voices.follow(4)
    voices.follow(4)
    assert len(voices) == 2 and judge(voices, FRIEND, 4000).theirs


def test_a_caller_not_known_at_first_is_known_after_a_whole_turn(voices):
    from app.voiceid import VoiceMatch
    voices.join(sound(STRANGER, 4000), "mic")
    voices.learn(VoiceMatch("scored", 3.0, "mic", best_person_id=9, best_score=.6, embedding=[0, 0, 0, 1]))
    assert [v.person_id for v in voices._voices] == [9]
    voices.learn(VoiceMatch("scored", 3.0, "mic", best_score=.1, embedding=[0, 0, 1, 0]))
    assert len(voices._voices[0].heard) == 2


def _session(voiceid=None, heard="Hello."):
    import asyncio
    from types import SimpleNamespace
    from app.server import _Session
    from tests.test_server import FakeLlm, FakeStt, FakeTts

    async def send_text(data):
        pass
    stt = FakeStt()
    stt.transcribe = lambda audio, **kw: heard
    return _Session(SimpleNamespace(send_text=send_text), stt, FakeTts(), FakeLlm([]), asyncio.Lock(), [], None, None, None, None,
                    voiceid=voiceid or ToneVoiceId())


def _stream(pcm, **about):
    from app.turn_stream import TurnStream
    stream = TurnStream(1, follow_up=True, limit=1500, level=4000, **about)
    stream.keep = lambda audio: keep(audio, stream.limit, stream.pieces)
    stream.others = lambda audio: others(audio, stream.limit, stream.pieces)
    stream.feed(pcm)
    return stream


def test_joining_is_tried_again_when_voice_id_was_away():
    import asyncio
    voiceid = ToneVoiceId()

    async def go():
        me = _session(voiceid)
        me._voices.join(sound(ME, 4000), "mic")
        me._stream = stream = _stream(sound(TV, 4000, 12) + sound(FRIEND, 4000, 12))
        voiceid.broken = True
        await me.called(1)
        assert not stream.joined and len(me._voices) == 1
        voiceid.broken = False
        stream.feed(sound(FRIEND, 4000, 12))
        await me._judge_pieces(stream, act=False)
        assert stream.joined and [v.person_id for v in me._voices._voices] == [1, 4]
    asyncio.run(go())


def test_the_end_of_a_turn_cut_off_mid_word_is_judged_too():
    import asyncio

    async def go():
        me = _session()
        me._voices.join(sound(ME, 4000), "mic")
        pcm = sound(ME, 4000, 18) + sound(TV, 4000, 36) + sound(ME, 4000, 5)
        stream = _stream(pcm)
        await me._judge_pieces(stream, act=False)
        assert stream.pieces[-1].start == stream.chunks - PIECE_CHUNKS
        count = len(stream.pieces)
        await me._judge_pieces(stream, act=False)
        assert len(stream.pieces) == count
    asyncio.run(go())


def test_words_that_turn_out_to_be_someone_elses_make_a_transcript_stale():
    stream = _stream(sound(ME, 4000, 12) + sound(TV, 2000, 24))
    before = stream.words
    assert stream.words == before
    stream.pieces.append(Piece(0, .6, 4000, .96, True))
    assert stream.words == before  # nothing was taken away
    stream.pieces += [Piece(n, .05, 2000, .96, False) for n in (12, 18, 24)]
    assert stream.words != before


def test_the_answer_uses_only_what_is_left_once_all_is_judged():
    import asyncio
    heard = []

    async def go():
        me = _session()
        me._voices.join(sound(ME, 4000), "mic")
        me.start_turn = lambda audio, **kw: heard.append((len(audio) // CHUNK_BYTES, kw["speculation"]))
        me._stream = stream = _stream(sound(ME, 4000, 12) + sound(TV, 4000, 30))
        stream.pieces.append(Piece(0, .6, 4000, .96, True))  # only the first was judged so far
        me._speculation = asyncio.ensure_future(asyncio.sleep(0, "What time is it? And now the news."))
        me._speculation_words = stream.words
        await me._end_stream("silence")
    asyncio.run(go())
    (chunks, reused), = heard
    assert chunks <= 30 and reused is None  # of 42: the news is gone, and so is its transcript


def test_quiet_words_of_someone_else_count_too():
    stream = _stream(sound(ME, 4000, 12) + sound(TV, 250, 40))
    stream.limit = 300
    stream.pieces.append(Piece(0, .6, 4000, .96, True))
    before = stream.words
    stream.feed(sound(ME, 0, 3))
    stream.pieces.append(Piece(1, .6, 4000, .96, True))
    assert stream.words == before  # more silence, nothing taken away
    stream.pieces.append(Piece(30, .05, 250, .1, False))
    assert stream.words != before


def test_a_turn_ended_by_the_cap_keeps_her_callers_last_words():
    import asyncio
    heard = []

    async def go():
        me = _session()
        me._voices.join(sound(ME, 4000), "mic")
        me.start_turn = lambda audio, **kw: heard.append(audio)
        me._stream = stream = _stream(sound(ME, 4000, 18) + sound(TV, 4000, 36) + sound(ME, 4000, 11))
        await me._end_stream("cap")
        assert stream.pieces[-1].start == stream.chunks - PIECE_CHUNKS and stream.pieces[-1].theirs
    asyncio.run(go())
    assert heard[0].endswith(sound(ME, 4000, 11))


def test_a_draft_the_client_ended_is_dropped_when_some_of_it_was_someone_else():
    import asyncio
    from app.server import _Draft
    heard = []

    async def go(pcm):
        me = _session()
        me._voices.join(sound(ME, 4000), "mic")
        me.start_turn = lambda audio, **kw: heard.append(len(audio) // CHUNK_BYTES)
        me._stream = stream = _stream(pcm)
        stream.pieces.append(Piece(0, .6, 4000, .96, True))
        me._draft = draft = _Draft(stream=stream, cancel=__import__("threading").Event(), text="x", confirmed=None, words=stream.words)
        await me.end_stream_by_client(1, "client")
        return me._draft is draft
    assert asyncio.run(go(sound(ME, 4000, 24))) and heard == []
    assert not asyncio.run(go(sound(ME, 4000, 12) + sound(TV, 4000, 36)))
    assert len(heard) == 1 and heard[0] < 48


@pytest.mark.parametrize("others_too", [False, True])
def test_a_draft_ready_to_commit_waits_for_the_judging(others_too):
    import asyncio
    sent = []

    async def go():
        me = _session(heard="What time is it?")

        async def send_text(data):
            sent.append(json.loads(data))
        me.socket.send_text = send_text
        me._voices.join(sound(ME, 4000), "mic")
        me._stream = stream = _stream(sound(ME, 4000, 12) + (sound(TV, 4000, 36) if others_too else sound(ME, 4000, 36)) + sound(ME, 0, 8))
        stream.pieces.append(Piece(0, .6, 4000, .96, True))
        stream.next_piece = 6
        me._accurate_result = (stream, stream.words, "What time is it?")
        real, going = me._judge_pieces, asyncio.Event()

        async def slowly(*args, **kw):
            going.set()
            await asyncio.sleep(0.3)  # long enough for a draft that needn't wait
            assert not any(m["type"] == "turn_end" for m in sent)
            await real(*args, **kw)
        me._judge_pieces = slowly
        me._maybe_draft(stream)
        draft = me._draft
        assert draft is not None
        await me.end_stream_by_client(1, "client")
        assert going.is_set() and draft.cancel.is_set() is others_too
        await me.wait_for_turn()
    asyncio.run(go())
    assert [m["dropped"] for m in sent if m["type"] == "turn_end"] == [False]


def test_voice_id_is_asked_no_more_once_it_failed():
    import asyncio
    voiceid = ToneVoiceId()
    asked = []

    async def go():
        me = _session(voiceid)
        me._voices.join(sound(ME, 4000), "mic")
        voiceid.broken = True
        real = voiceid.embed
        voiceid.embed = lambda pcm: (asked.append(1), real(pcm))[1]
        stream = _stream(sound(ME, 4000, 120))
        await me._judge_pieces(stream, act=False)
        assert len(stream.pieces) > 15 and all(p.theirs for p in stream.pieces)
    asyncio.run(go())
    assert len(asked) == 1


def test_more_after_stop_is_heard_without_voice_id():
    import asyncio

    async def go():
        me = _session()
        assert not len(me._voices)
        me._stream = stream = _stream(sound(ME, 4000, 36) + sound(ME, 0, 13))
        stream.interrupting = stream.stop_said = True
        assert not await me._ended_with_stop(stream) and me._stream is stream
    asyncio.run(go())


@pytest.mark.parametrize("text,answered", [("Friday, stop.", False), ("Friday, stop. What about Sunday?", True)])
def test_a_long_stop_over_her_reply_gets_no_answer(text, answered):
    import asyncio
    heard = []

    async def go():
        me = _session(heard=text)
        me.start_turn = lambda audio, **kw: heard.append(kw["transcript"])
        me._stream = stream = _stream(sound(ME, 4000, 24))
        stream.interrupting = stream.called = True
        await me._end_stream("client")
    asyncio.run(go())
    assert heard == ([text] if answered else [])


def test_a_turns_noise_is_its_own():
    import asyncio
    from app.voiceid import VoiceMatch

    async def go():
        me = _session()
        me._voices.join(sound(ME, 4000), "mic")
        done = asyncio.get_running_loop().create_future()
        done.set_result(VoiceMatch("scored", 3.0, "mic", best_person_id=1, best_score=.6, embedding=[1, 0, 1, 0]))
        me._limit = 300  # a quieter turn has begun since
        me._note_voice(done, noisy=True)
        assert not judge(me._voices, TV, 4000).theirs
    asyncio.run(go())


def test_names_and_stops():
    assert HER_NAME_FIRST.search("Hey Friday, hi") and HER_NAME_FIRST.search("Friday.")
    assert not HER_NAME_FIRST.search("See you on Friday")
    assert wants_quiet("Stop.") and wants_quiet("hold on") and not wants_quiet("They stop there")


def test_only_stop():
    for words in ("Stop.", "Okay, stop.", "Friday, stop talking please.", "Wait.", "Be quiet.", "Stop, stop.", "Never mind."):
        assert only_stop(words), words
    for words in ("Stop. What about Sunday?", "Stop Qwen Code.", "Wait, I have a question.", "Okay.", "Friday.", ""):
        assert not only_stop(words), words


def test_a_noise_over_her_needs_a_real_match_in_a_noisy_room():
    noise, soft = Piece(0, .17, 2200, .24, True), Piece(0, .21, 2200, .24, True)
    assert not over_her([noise], 1500) and over_her([soft], 1500) and over_her([noise], 300)


# -- whole turns, through the server

def _turns(monkeypatch, steps, transcript="What time is it?", over=None):
    import json
    from fastapi.testclient import TestClient
    from app.server import create_app
    from tests.test_server import FakeLlm, FakeStt, FakeTts, FakeVoiceId

    class Both(ToneVoiceId, FakeVoiceId):
        def __init__(self):
            ToneVoiceId.__init__(self)
            FakeVoiceId.__init__(self)

        def identify(self, pcm, mic, limit=300):
            return FakeVoiceId.identify(self, pcm, mic)

    stt = FakeStt()
    stt.transcribe = lambda audio, **kw: transcript(audio) if callable(transcript) else transcript
    app, verdicts = create_app(stt, FakeTts(), FakeLlm(["Hi there."]), voiceid=Both()), []
    with TestClient(app).websocket_connect("/ws/session") as ws:
        for n, (follow_up, pcm, extra) in enumerate(steps, 1):
            if over is not None and n == 2:  # said over her first reply
                ws.send_text(json.dumps({"type": "maybe_interrupt", "limit": 1500, "level": 4000,
                                         "audio": base64.b64encode(over).decode()}))
                while "interrupt_confirmed" not in (ws.receive().get("text") or ""):
                    pass
            ws.send_text(json.dumps({"type": "turn_start", "turn_id": n, "follow_up": follow_up, "limit": 1500, "level": 4000}))
            half = len(pcm) // 2 // CHUNK_BYTES * CHUNK_BYTES
            for i in range(0, half, CHUNK_BYTES):
                ws.send_bytes(pcm[i:i + CHUNK_BYTES])
            if extra:
                ws.send_text(json.dumps({"type": extra, "turn_id": n}))
            for i in range(half, len(pcm), CHUNK_BYTES):
                ws.send_bytes(pcm[i:i + CHUNK_BYTES])
            ws.send_text(json.dumps({"type": "end_utterance", "turn_id": n}))
            while True:
                message = ws.receive()
                if message.get("text"):
                    parsed = json.loads(message["text"])
                    if parsed["type"] == "turn_end":
                        verdicts.append("dropped" if parsed["dropped"] else "answered")
                    if parsed["type"] == "response_complete":
                        break
    return verdicts


def test_follow_ups_come_only_from_followed_voices(monkeypatch):
    rest = sound(TV, 1000, 40)
    assert _turns(monkeypatch, [
        (False, sound(ME, 4000, 24) + rest, None),
        (True, sound(TV, 4000, 30) + rest, None),
        (True, sound(FRIEND, 4000, 30) + rest, None),
        (True, sound(ME, 4000, 24) + rest, None),
        (True, sound(ME, 4000, 4) + rest, None),
    ], transcript="Yes.") == ["answered", "dropped", "dropped", "answered", "answered"]


@pytest.mark.parametrize("then,verdict", [
    (sound(TV, 1000, 40), "dropped"),                          # quiet, for this room
    (sound(TV, 4000, 40), "dropped"),                          # the TV goes on, loud
    (sound(ME, 4000, 24) + sound(TV, 1000, 40), "answered"),   # there was more to say
], ids=["quiet", "loud tv", "more"])
def test_stop_over_her_reply_gets_no_answer(monkeypatch, then, verdict):
    stop = sound(ME, 4000, 8) + sound(TV, 1000, 4)
    assert _turns(monkeypatch, [
        (False, sound(ME, 4000, 24) + sound(TV, 1000, 40), None), (True, stop + then, None),
    ], transcript=lambda audio: "Stop." if len(audio) < 26 * 1280 else "Stop. What about Sunday?", over=stop) == ["answered", verdict]


def test_a_stop_after_her_name_gets_no_answer_either(monkeypatch):
    def heard(audio):
        return "Friday, wait." if len(audio) < 15 * 1280 else "Friday, stop."
    rest = sound(TV, 1000, 40)
    assert _turns(monkeypatch, [(False, sound(ME, 4000, 24) + rest, None), (True, sound(ME, 4000, 24) + rest, None)],
                  transcript=heard, over=sound(ME, 4000, 12)) == ["answered", "dropped"]


def test_somebody_new_joins_by_calling_her(monkeypatch):
    rest = sound(TV, 1000, 40)
    assert _turns(monkeypatch, [
        (False, sound(ME, 4000, 24) + rest, None),
        (True, sound(FRIEND, 4000, 60), "called"),
        (True, sound(FRIEND, 4000, 24) + rest, None),
        (True, sound(ME, 4000, 24) + rest, None),
    ])[-2:] == ["answered", "answered"]


@pytest.mark.parametrize("freq,text,extra,answer", [
    (ME, "What about tomorrow?", {}, "interrupt_confirmed"),
    (TV, "What about tomorrow?", {}, "resume"),
    (FRIEND, "Stop.", {}, "interrupt_confirmed"),
    (TV, "Friday, wait", {}, "interrupt_confirmed"),
    (TV, "", {"called": True}, "interrupt_confirmed"),
])
def test_who_may_interrupt_her(freq, text, extra, answer):
    import asyncio, base64, json
    from types import SimpleNamespace
    from app.server import _Session
    from tests.test_server import FakeLlm, FakeStt, FakeTts
    sent = []

    async def go():
        async def send_text(data):
            sent.append(json.loads(data)["type"])
        stt = FakeStt()
        stt.transcribe = lambda audio, **kw: text
        me = _Session(SimpleNamespace(send_text=send_text), stt, FakeTts(), FakeLlm([]), asyncio.Lock(), [], None, None, None, None, voiceid=ToneVoiceId())
        me._voices.join(sound(ME, 4000), "mic")
        await me.probe(base64.b64encode(sound(freq, 4000, 14)).decode(), {"limit": 1500, "level": 4000, **extra})
    asyncio.run(go())
    assert sent == [answer]


def test_an_ignored_voice_ends_the_household_carry():
    import asyncio

    async def go():
        me = _session()
        me._voices.join(sound(ME, 4000), "mic")
        me._stream = _stream(sound(TV, 4000, 30))
        assert not me._identity_carry.stranger
        await me._end_stream("silence")
        assert me._identity_carry.stranger
    asyncio.run(go())


def test_every_finished_voice_check_reaches_the_carry():
    import asyncio
    from app.voiceid import VoiceMatch

    async def go(best, score):
        me = _session()
        match = VoiceMatch("scored", 2.0, "mic", best_person_id=best, best_score=score, scores={best: score}, embedding=[1.0] * 4)
        task = asyncio.ensure_future(asyncio.sleep(0, match))
        await task
        me._note_voice(task)
        return me._identity_carry.stranger
    assert asyncio.run(go(2, 0.05))


@pytest.mark.parametrize("more,verdict", [(True, "answered"), (False, "dropped")], ids=["more", "only stop"])
def test_a_late_voice_check_loses_nothing_said_after_stop(monkeypatch, more, verdict):
    import time
    real = Voices.judge

    def slow(self, pcm, start, *args, **kw):
        if start >= 6:
            time.sleep(0.1)  # the quiet after it has long been heard by then
        return real(self, pcm, start, *args, **kw)

    monkeypatch.setattr(Voices, "judge", slow)
    stop = sound(ME, 4000, 8) + sound(TV, 1000, 4)
    then = (sound(ME, 4000, 24) if more else b"") + sound(TV, 1000, 40)
    assert _turns(monkeypatch, [
        (False, sound(ME, 4000, 24) + sound(TV, 1000, 40), None), (True, stop + then, None),
    ], transcript=lambda audio: "Stop." if len(audio) < 26 * 1280 else "Stop. What about Sunday?", over=stop) == ["answered", verdict]
