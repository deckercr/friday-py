"""Fixes to gsv-tts-lite's English pronunciation step, checked against 0.4.8.

The library strips every apostrophe before it looks words up in the CMU
dictionary, so "he's" becomes "hes" (spelled out H-E-S), "you'd" becomes
"youd" ("you D") and "I'll", "we're", "she'll" turn into "ill", "were",
"shell". The dictionary already has the contractions; keeping apostrophes
inside words lets it find them. Measured on Friday's voice: word errors in
contraction-heavy sentences fell from 11.9% to 2.3%.

PRONUNCIATIONS adds words the dictionary lacks or guesses wrong."""
import re
from importlib import metadata
from pathlib import Path

CHECKED_VERSION = "0.4.8"
PRONUNCIATIONS = Path(__file__).with_name("pronunciations.txt")

_LONE_APOSTROPHE = re.compile(r"(?<![a-zA-Z])'|'(?![a-zA-Z])")


# The library writes 26 as "twentysix", which no dictionary has.
_TWO_PART = re.compile(
    r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)-?"
    r"(one|two|three|four|five|six|seven|eight|nine|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)\b",
    re.IGNORECASE)


def split_numbers(text: str) -> str:
    return _TWO_PART.sub(r"\1 \2", text)


def strip_for_g2p(text: str, pause_chars: str) -> str:
    """The library's character filter, but apostrophes inside words survive;
    quote marks around words ('quoted', the kids' toys) still go."""
    text = re.sub(rf"[^a-zA-Z'\s{re.escape(pause_chars)}]", "", text)
    text = _LONE_APOSTROPHE.sub("", text)
    return re.sub(r"\s+", " ", text)


def load_pronunciations(path: Path, valid_phones: set[str]) -> dict[str, list[str]]:
    """Read "WORD  PH1 PH2 ..." lines (CMU dictionary format; # comments)."""
    entries: dict[str, list[str]] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        word, *phones = line.split()
        if not phones:
            raise ValueError(f"{path.name}: {word} has no phones")
        unknown = [p for p in phones if p not in valid_phones]
        if unknown:
            raise ValueError(f"{path.name}: {word} has unknown phones {unknown}")
        entries[word.lower()] = phones
    return entries


def install() -> None:
    """Patch the loaded English G2P. Call after TTS.init_language_module("en").

    Fails loudly on any other gsv-tts-lite version: the patch replaces one of
    its internal methods, so an upgrade must be re-checked first."""
    version = metadata.version("gsv-tts-lite")
    if version != CHECKED_VERSION:
        raise RuntimeError(
            f"voice_server.g2p was checked against gsv-tts-lite {CHECKED_VERSION}, "
            f"found {version}; re-check its English text_normalize before upgrading"
        )
    from gsv_tts.Config import global_config
    from gsv_tts.GPT_SoVITS.G2P import Symbols
    from gsv_tts.GPT_SoVITS.G2P.English import english
    from gsv_tts.GPT_SoVITS.G2P.Pause import pause_map

    g2p = global_config.english_g2p
    if g2p is None:
        raise RuntimeError("English G2P not loaded; call init_language_module('en') first")
    pauses = "".join(pause_map)

    def text_normalize(text: str) -> str:
        return strip_for_g2p(split_numbers(english.normalize(text.replace("’", "'"))), pauses)

    g2p.text_normalize = text_normalize
    for word, phones in load_pronunciations(PRONUNCIATIONS, set(Symbols.symbols)).items():
        g2p.cmu[word] = [phones]
