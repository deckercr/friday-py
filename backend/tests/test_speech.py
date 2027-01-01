import pytest

from app.speech import FenceFilter, NoteFilter, ToolCallFilter, strip_notes, to_speech


def _run(deltas):
    f = FenceFilter()
    return "".join(f.feed(d) for d in deltas) + f.flush()


def test_fence_filter_drops_code_block():
    out = _run(["Run this:\n```python\nprint(1)\n```\nDone."])
    assert "print" not in out and "python" not in out
    assert "Run this:" in out and "Done." in out


def test_fence_filter_handles_backticks_split_across_deltas():
    out = _run(["See ``", "`py\nx=1\n`", "``", " ok"])
    assert "See" in out and "ok" in out
    assert "x=1" not in out and "`" not in out


def test_fence_filter_flush_drops_unclosed_block():
    assert _run(["Hi ```\ncode"]) == "Hi "


def test_fence_filter_longer_fence_ignores_shorter_inner_fence():
    out = _run(["Hi.\n````md\n```py\nx=1\n```\nstill code\n````\nBye."])
    assert out == "Hi.\n\nBye."


def test_fence_filter_drops_tilde_fenced_block():
    out = _run(["Hi.\n~~", "~\nsecret code\n~~~\nBye."])
    assert out == "Hi.\n\nBye."


def test_fence_filter_tilde_fence_ignores_backtick_lines():
    assert _run(["A\n~~~\n```\ncode\n~~~\nB"]) == "A\n\nB"


def test_fence_filter_passes_short_tilde_runs_through():
    assert _run(["About ~5 files in ~/src"]) == "About ~5 files in ~/src"


def test_fence_filter_passes_single_backticks_through():
    assert _run(["Use `pyt", "est` now"]) == "Use `pytest` now"


def test_to_speech_keeps_inline_code_and_link_text():
    assert to_speech("Use `pytest`, see [the docs](http://x).") == "Use pytest, see the docs."


def test_to_speech_strips_headings_bullets_emphasis():
    assert to_speech("# Title\n- **one**\n- _two_") == "Title one two"


def test_to_speech_drops_unpaired_emphasis_left_by_sentence_splits():
    assert to_speech("**Yes.") == "Yes."
    assert to_speech("** Done.") == "Done."
    assert to_speech("Call snake_case now") == "Call snake_case now"


def test_to_speech_keeps_identifiers_with_several_underscores():
    assert to_speech("Set my_var_name and __init__ here") == "Set my_var_name and __init__ here"


def _strip_tool_calls(deltas):
    f = ToolCallFilter()
    out = "".join(f.feed(d) for d in deltas) + f.flush()
    return out, f.dropped


def test_tool_call_filter_drops_a_whole_tool_call():
    out, dropped = _strip_tool_calls([
        "<tool_call> <function=memory_search> <parameter=query> Rick dog pet past\n",
        "</parameter> </function> </tool_call>",
    ])
    assert out.strip() == ""
    assert dropped


def test_tool_call_filter_keeps_the_words_around_it():
    out, dropped = _strip_tool_calls(["Let me think. <tool_", "call>x</tool", "_call> It was a pitbull mix."])
    assert out == "Let me think.  It was a pitbull mix."
    assert dropped


def test_tool_call_filter_drops_an_unclosed_tool_call():
    out, dropped = _strip_tool_calls(["Sure. <tool_call> <function=memory_search>"])
    assert out == "Sure. "
    assert dropped


def test_tool_call_filter_leaves_other_angle_brackets_alone():
    out, dropped = _strip_tool_calls(["If a < b and b ", "> c then a < c. <b>bold</b>"])
    assert out == "If a < b and b > c then a < c. <b>bold</b>"
    assert not dropped


NOTE = "[After looking at their file]"


@pytest.mark.parametrize("text, kept", [
    (NOTE + " Thing One flew a kite.", " Thing One flew a kite."),
    ("[Your answer about their file is not shown here.] Yes.", " Yes."),
    ("It is a cat. [Looking at the screen again] It is black.", "It is a cat.  It is black."),
    ("Dear [Name], [your full address here]", "Dear [Name], [your full address here]"),
    ("See [read the file here](https://example.com/file).", "See [read the file here](https://example.com/file)."),
    ("Dear [Name], [name of the file you read]", "Dear [Name], [name of the file you read]"),
    ("[I looked at your screen] Yes.", " Yes."), ("[read the file]", "[read the file]"),
    ("Use `[looking at the file]` as the text.", "Use `[looking at the file]` as the text."),
    ("Use `x` here. [Looking at the file] Yes.", "Use `x` here.  Yes."),
    ("A stray ` here.\n[Looking at the file] Yes.", "A stray ` here.\n Yes."),
    ("Use prices[0] and [1, 2].", "Use prices[0] and [1, 2]."),
    ("An open [bracket about looking at a file", "An open [bracket about looking at a file"),
    ("[looking at the file\nnext line]", "[looking at the file\nnext line]"),
])
def test_notes_to_herself_are_left_out(text, kept):
    for size in (1, 3, 1000):
        notes = NoteFilter()
        pieces = [notes.feed(text[i:i + size]) for i in range(0, len(text), size)]
        assert "".join([*pieces, notes.flush()]) == kept
    assert strip_notes(text) == kept


def test_a_note_in_code_is_code():
    code = f"{NOTE} Here:\n```python\nprint('{NOTE}')\n```\nDone."
    assert strip_notes(code) == f" Here:\n```python\nprint('{NOTE}')\n```\nDone."


def test_a_long_bracket_is_not_waited_for():
    notes = NoteFilter()
    assert notes.feed("[looking at the file " + "x" * 400).startswith("[looking")
