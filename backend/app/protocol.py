import json
from dataclasses import asdict, dataclass, field

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # bytes per sample (16-bit PCM)


@dataclass
class TranscriptMessage:
    text: str
    type: str = "transcript"


@dataclass
class ResponseTextMessage:
    text: str
    sample_rate: int = SAMPLE_RATE  # rate of the audio that follows, for this sentence only
    type: str = "response_text"


@dataclass
class ErrorMessage:
    message: str
    type: str = "error"


@dataclass
class EndUtteranceMessage:
    type: str = "end_utterance"


@dataclass
class TextTurnMessage:
    """Client -> server: a typed turn, answered like a spoken one. files: the
    ids (POST /api/files) of the pictures that go with it."""
    text: str
    type: str = "text_turn"
    files: list[str] = field(default_factory=list)


@dataclass
class FilesMessage:
    """Server -> client: the pictures that were part of this turn, for the chat.
    Only for a client that said `files=1`."""
    ids: list[str]
    type: str = "files"


@dataclass
class ResponseCompleteMessage:
    type: str = "response_complete"
    # Everything the model wrote for the reply, code included; empty for fixed
    # replies and ignored turns.
    written: str = ""
    # Notes of the tools that ran this turn, in order, each once ("checked the weather").
    tools: list[str] = field(default_factory=list)


@dataclass
class MindMessage:
    """Server -> client, for the lights under her avatar: what she is doing,
    what she took from her memory, and what her own checks stopped. turn is
    the number her conscience answers under (GET /api/conscience)."""
    turn: int
    mode: str = ""  # "answering", "thinking" or "tool"
    facts: int = 0
    chats: int = 0
    changed: bool = False  # her memory was changed
    caught: int = 0  # sentences the truth check stopped
    type: str = "mind"


@dataclass
class ReadingMessage:
    """Server -> client: a sentence to read out so she learns a voice, or with
    no sentence that the reading is over. Only for a client that said `readings=1`."""
    note: str  # what she says before it
    sentence: str
    done: int  # of them read already
    of: int
    type: str = "reading"


@dataclass
class WindowMessage:
    """Server -> client: open, close or refresh the Qwen Code pane."""
    qwen: str
    type: str = "window"


@dataclass
class MuteMessage:
    """Server -> client: mute (once this reply has been played) or unmute (now)
    her "voice", the "mic" or "both". Only for a client that said `mutes=1`."""
    what: str
    muted: bool
    type: str = "mute"


@dataclass
class MaybeInterruptMessage:
    """Client -> server: the user started talking over the reply. Playback is
    paused; audio is about 1 s of their voice, base64 16 kHz mono int16."""
    audio: str
    type: str = "maybe_interrupt"


@dataclass
class PlayedMessage:
    """Client -> server: how much of the last reply was heard. sentences counts
    the response_text sentences whose audio started playing (numbered from 0 in
    the order they arrived); complete says the whole reply played."""
    sentences: int
    complete: bool
    type: str = "played"


@dataclass
class InterruptConfirmedMessage:
    """Server -> client: the probe held words; drop the rest of the reply.
    No response_text or reply audio follows it; response_complete (or error)
    still ends the turn if one is running."""
    type: str = "interrupt_confirmed"


@dataclass
class ResumeMessage:
    """Server -> client: the probe held no words; carry on playing."""
    type: str = "resume"


@dataclass
class PartialTranscriptMessage:
    """Server -> client: an in-progress transcript of streamed turn turn_id."""
    turn_id: int
    text: str
    type: str = "partial_transcript"


@dataclass
class TurnEndMessage:
    """Server -> client: the backend ended streamed turn turn_id. A dropped turn
    is followed by response_complete and nothing else; a kept one by the
    transcript, the reply and response_complete."""
    turn_id: int
    dropped: bool
    type: str = "turn_end"


@dataclass
class ScreenMessage:
    """Server -> client: the user asked her to look at the screen; the tray
    sends one picture of it to /api/screen/<ticket>."""
    ticket: str
    type: str = "screen"


def encode(message) -> str:
    return json.dumps(asdict(message))


def decode(raw: str) -> dict:
    return json.loads(raw)


@dataclass
class VoiceIdMessage:
    """Server -> client: who a turn sounded like. name is the best match (the
    user is "you" when unnamed), or None when no enrolled voice matched well."""
    turn_id: int | None
    reason: str
    name: str | None
    score: float | None
    second_name: str | None
    second_score: float | None
    mic: str
    type: str = "voice_id"
