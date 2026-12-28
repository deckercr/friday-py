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
    """Client -> server: a typed turn, answered like a spoken one."""
    text: str
    type: str = "text_turn"


@dataclass
class ResponseCompleteMessage:
    type: str = "response_complete"
    # Everything the model wrote for the reply, code included; empty for fixed
    # replies and ignored turns.
    written: str = ""
    # Notes of the tools that ran this turn, in order, each once ("checked the weather").
    tools: list[str] = field(default_factory=list)


@dataclass
class WindowMessage:
    """Server -> client: open, close or refresh the Qwen Code pane."""
    qwen: str
    type: str = "window"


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
