"""Text fixes applied before GPT-SoVITS speaks a sentence."""
import re

# GPT-SoVITS often blurs "I'm" into "M"; "I am" is always clear.
_IM = re.compile(r"\bI['’]m\b")


def prepare(text: str) -> str:
    return " ".join(_IM.sub("I am", text).split())
