import json
import os
import struct
import subprocess
import sys
import time

import pytest

from app import documents
from app.documents import NotADocument, clean_document, kind_of

WORDS = "Café costs £5 — “quoted”.\nSecond line.\n"


def text_of(document) -> str:
    return "".join(part.text for part in document.parts)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-16-le", "cp1252"])
def test_plain_text_is_read(encoding):
    document = clean_document(WORDS.encode(encoding))
    assert document.kind == "text"
    assert text_of(document) == WORDS
    assert (document.hidden, document.pictures, document.cut) == (False, 0, False)


def test_a_long_text_is_cut_into_parts_at_line_ends():
    text = "".join(f"line {n} " + "word " * (n % 30) + "\n" for n in range(2000))
    document = clean_document(text.encode())
    assert text_of(document) == text
    assert all(part.text.endswith("\n") for part in document.parts)
    assert all(1500 <= len(part.text) <= 3000 for part in document.parts[:-1])
    assert [part.label for part in document.parts[:3]] == ["part 1", "part 2", "part 3"]


def test_one_endless_line_is_cut_too():
    document = clean_document(b"x" * 20_000)
    assert text_of(document) == "x" * 20_000
    assert max(len(part.text) for part in document.parts) <= 3000


def test_a_code_file_keeps_its_indentation():
    code = "def one():\n    if True:\n\t\treturn 1\n"
    assert text_of(clean_document(code.encode())) == code


def test_the_headings_of_a_markdown_file_are_listed():
    document = clean_document(("# Start\n" + "words\n" * 1000 + "## Costs\nmore\n").encode())
    assert [title for title, _ in document.headings] == ["Start", "Costs"]
    assert document.headings[0][1] == "part 1"
    assert document.headings[1][1] == document.parts[-1].label


@pytest.mark.parametrize("data", [b"\x7fELF\x02\x01\x01" + bytes(range(256)) * 20, b"abc\0def" * 50],
                         ids=["program", "nul"])
def test_binary_is_refused(data):
    with pytest.raises(NotADocument, match="I can't read that kind of file."):
        clean_document(data)


@pytest.mark.parametrize("data", [b"", b" \n\n\t ", b"\xef\xbb\xbf"])
def test_an_empty_file_says_so(data):
    with pytest.raises(NotADocument, match="That file is empty."):
        clean_document(data)


def test_an_old_word_file_asks_for_a_newer_copy():
    with pytest.raises(NotADocument) as refused:
        clean_document(bytes.fromhex("D0CF11E0A1B11AE1") + bytes(600))
    assert str(refused.value) == ("I can't read that older kind of Office file, or it is locked. "
                                  "Please save a newer copy without a password.")


def test_more_than_is_kept_is_marked_cut():
    document = clean_document(b"some words here\n" * 200_000)
    assert document.cut
    assert len(document.parts) <= documents.MAX_PARTS
    assert 1_900_000 < len(text_of(document)) <= documents.MAX_CHARACTERS


def test_control_characters_are_dropped():
    text = "a\u200bb\u202ec\u2066d\x07e\ufefff\u00adg\U000e0041h\tend\r\nnext\rlast"
    assert text_of(clean_document(text.encode())) == "abcdefgh\tend\nnext\nlast"


@pytest.mark.parametrize("data, kind", [
    (b"%PDF-1.7\n", "pdf"), (b"\n\n%PDF-1.4\n", "pdf"), (b"PK\x03\x04rest", "zip"), (b"{\\rtf1 hello}", "rtf"),
    (bytes.fromhex("D0CF11E0A1B11AE1"), "old"), (b"<!DOCTYPE html><p>x", "html"), (b"  <html lang='en'>", "html"),
    (b"just words", "text"), (b"", "text"), (b"\x7fELF\0\0\0", "")])
def test_the_kind_is_told_by_content(data, kind):
    assert kind_of(data) == kind


def test_the_worker_has_no_network_and_no_secrets(monkeypatch):
    monkeypatch.setenv("FRIDAY_DATABASE_URL", "postgresql:///secret")
    check = f"""
import os, runpy, socket
worker = runpy.run_path({str(documents.WORKER_FILE)!r}, run_name="worker")
worker["lock_down"](2 * 1024 ** 3, 20)
assert "FRIDAY_DATABASE_URL" not in os.environ
try:
    socket.create_connection(("1.1.1.1", 53), timeout=2)
except OSError as exc:
    print("no network:", exc.errno)
"""
    done = documents.run_worker([sys.executable, "-I", "-c", check], b"", 10.0)
    assert done.returncode == 0, done.stderr
    assert b"no network: 101" in done.stdout


def test_a_worker_that_cannot_lock_itself_down_reads_nothing():
    stub = f"""
import os, runpy
def unshare(flags): raise OSError("not allowed")
os.unshare = unshare
runpy.run_path({str(documents.WORKER_FILE)!r}, run_name="__main__")
"""
    done = documents.run_worker([sys.executable, "-I", "-c", stub], b"words", 10.0)
    assert done.returncode == 4 and done.stdout == b""


def test_the_files_are_shut_out_before_the_document_is_read():
    stub = f"""
import runpy, sys
names = runpy.run_path({str(documents.WORKER_FILE)!r}, run_name="worker")
def refuse(): raise OSError("no such lock")
names["main"].__globals__["shut_out_files"] = refuse
sys.exit(names["main"]())
"""
    done = documents.run_worker([sys.executable, "-I", "-c", stub], b"words", 10.0)
    assert done.returncode == 4 and done.stdout == b""


def test_the_worker_reaches_no_file_once_it_reads_the_document(tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("0000")
    check = f"""
import runpy
worker = runpy.run_path({str(documents.WORKER_FILE)!r}, run_name="worker")
worker["load_readers"]()
worker["shut_out_files"]()
try:
    print("could", open({str(secret)!r}).read())
except OSError:
    print("no read")
"""
    done = documents.run_worker([sys.executable, "-I", "-c", check], b"", 10.0)
    assert done.stdout == b"no read\n", done.stderr


def test_the_locks_hold_for_all_of_the_worker():
    """A lock holds only the thread that asks for it and those it starts later."""
    check = f"""
import os, runpy
worker = runpy.run_path({str(documents.WORKER_FILE)!r}, run_name="worker")
worker["lock_down"]()
worker["load_readers"]()
print(len(os.listdir("/proc/self/task")))
"""
    done = documents.run_worker([sys.executable, "-I", "-c", check], b"", 10.0)
    assert done.stdout == b"1\n", done.stderr


def test_a_stuck_worker_is_killed(monkeypatch):
    marker = f"stuck-document-{os.getpid()}"
    monkeypatch.setattr(documents, "WORKER", [sys.executable, "-c", "import time; time.sleep(60)", marker])
    started = time.monotonic()
    with pytest.raises(NotADocument, match="took too long"):
        clean_document(b"anything", timeout_s=0.5)
    assert time.monotonic() - started < 5
    assert subprocess.run(["pgrep", "-f", marker], capture_output=True).stdout == b""


@pytest.mark.parametrize("answer", [
    b"<html>hello there</html>",
    struct.pack("<I", 9999) + b"{}",
    struct.pack("<I", 2) + b"{}",
    b"",
], ids=["words", "short", "nothing in it", "silence"])
def test_an_answer_in_another_shape_is_refused(monkeypatch, answer):
    monkeypatch.setattr(documents, "WORKER",
                        [sys.executable, "-c", f"import sys; sys.stdout.buffer.write({answer!r})"])
    with pytest.raises(NotADocument):
        clean_document(b"anything")


def test_a_worker_that_was_taken_over_cannot_give_more_than_is_kept(monkeypatch):
    found = {"kind": "text", "parts": [["part 1", "x" * 3_000_000, 0]], "headings": [], "hidden": False,
             "pictures": 0, "cut": False}
    body = json.dumps(found).encode()
    script = (f"import json, struct, sys; body = json.dumps({{**{ {k: v for k, v in found.items() if k != 'parts'} !r},"
              " 'parts': [['part 1', 'x' * 3_000_000, 0]]}).encode();"
              " sys.stdout.buffer.write(struct.pack('<I', len(body)) + body)")
    assert len(body) > 3_000_000
    monkeypatch.setattr(documents, "WORKER", [sys.executable, "-c", script])
    with pytest.raises(NotADocument):
        clean_document(b"anything")


def test_telling_the_kind_never_takes_long():
    """The backend does this itself, so a file made to keep it busy would stop everything."""
    import subprocess
    import sys
    code = ("from app.filekinds import kind_of\n"
            "assert kind_of(b'<!---->' * 1000 + b'x') == 'text'\n"
            "assert kind_of(b'<!--' * 2000) == 'text'\n"
            "assert kind_of(b'<?xml ?>' * 1000 + b'x') == 'text'\n"
            "assert kind_of(b' <!-- a --> <!-- b -->\\n<html><p>x') == 'html'\n")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=5)


def test_a_page_behind_a_long_comment_is_still_a_page():
    from app.filekinds import kind_of
    page = b"<!--" + b"licence " * 2000 + b"-->\n<html><body><p>Shop</p></body></html>"
    assert kind_of(page) == "html"
    assert "licence" not in "".join(p.text for p in clean_document(page).parts)


def test_one_very_long_line_is_read_quickly():
    import time
    from app.document_common import in_parts
    started = time.monotonic()
    parts = in_parts("x" * 25_000_000)
    assert sum(len(p[1]) for p in parts) == 25_000_000 and time.monotonic() - started < 1.5


def _worker(monkeypatch, code: str):
    import sys
    monkeypatch.setattr("app.documents.WORKER", [sys.executable, "-c", "import sys,struct\n" + code])


@pytest.mark.parametrize("pictures", ["Infinity", "-1", "1.5", '"3"', "true"])
def test_an_answer_with_a_senseless_count_is_refused(monkeypatch, pictures):
    body = '{"kind":"text","parts":[["part 1","x",0]],"headings":[],"hidden":false,"cut":false,"pictures":%s}' % pictures
    _worker(monkeypatch, f"b={body.encode()!r}\nsys.stdout.buffer.write(struct.pack('<I',len(b))+b)")
    with pytest.raises(NotADocument, match="damaged"):
        clean_document(b"words")


def test_an_answer_without_end_is_cut_off_and_refused(monkeypatch):
    """A reader a file took over could fill the backend's memory."""
    import time
    monkeypatch.setattr("app.documents.MAX_ANSWER", 1_000_000)
    _worker(monkeypatch, "while True: sys.stdout.buffer.write(b'x'*65536)")
    started = time.monotonic()
    with pytest.raises(NotADocument, match="too big"):
        clean_document(b"words", timeout_s=20)
    assert time.monotonic() - started < 5


def test_a_reader_that_hangs_is_stopped(monkeypatch):
    _worker(monkeypatch, "import time\nsys.stdout.close()\ntime.sleep(30)")
    with pytest.raises(NotADocument, match="too long"):
        clean_document(b"words" * 100_000, timeout_s=0.5)


@pytest.mark.parametrize("held", ["0", "1"])
def test_what_a_reader_leaves_behind_holds_nobody_up(held):
    """A process it started may keep its input or output open, also in a group of its own."""
    import sys
    import time
    from app.pictures import run_worker
    code = (f"import os,time\nif os.fork()==0:\n  os.setsid(); os.close({1 - int(held)}); time.sleep(4); os._exit(0)\n")
    started = time.monotonic()
    try:
        run_worker([sys.executable, "-c", code], b"x" * 1_000_000, 0.5)
    except subprocess.TimeoutExpired:
        pass
    assert time.monotonic() - started < 2
