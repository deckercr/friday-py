import io
import os
import stat
import subprocess
from pathlib import Path

import pytest
from PIL import Image

import screenshot
from screenshot import NoScreenshot, take


def png(size, noisy=False) -> bytes:
    out = io.BytesIO()
    (Image.effect_noise(size, 90).convert("RGB") if noisy else Image.new("RGB", size, "navy")).save(out, "PNG")
    return out.getvalue()


class Laptop:
    """Stands in for subprocess.run."""

    def __init__(self, picture=b"", locked="b false\n", fails=None):
        self.picture, self.locked, self.fails = picture, locked, fails
        self.shots, self.timeouts, self.modes = [], [], []

    def __call__(self, command, **how):
        if command[0] == "busctl":
            if self.locked is None:
                raise FileNotFoundError("busctl")
            return subprocess.CompletedProcess(command, 0 if self.locked else 1, self.locked, "")
        self.shots.append(command)
        self.timeouts.append(how.get("timeout"))
        target = Path(command[-1])
        self.modes.append(stat.S_IMODE(os.stat(target.parent).st_mode))
        if self.picture:
            target.write_bytes(self.picture)
        if self.fails:
            raise self.fails
        return subprocess.CompletedProcess(command, 0)


def test_it_is_taken_into_a_folder_of_its_own_and_deleted(tmp_path):
    laptop = Laptop(png((640, 400)))
    assert take(run=laptop, folder=tmp_path) == laptop.picture
    (command,) = laptop.shots
    assert command[:-1] == ["spectacle", "-b", "-n", "-m", "-i", "-o"]
    assert Path(command[-1]).parent.parent == tmp_path
    assert laptop.modes == [0o700] and laptop.timeouts == [5]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("laptop", [
    Laptop(png((64, 64)), fails=subprocess.TimeoutExpired("spectacle", 5)),
    Laptop(fails=FileNotFoundError("spectacle")), Laptop(), Laptop(b"no picture"), Laptop(b"x" * 1_100_000),
    Laptop(png((1200, 900), noisy=True)[:1_100_000]),
], ids=["hangs", "missing", "no file", "broken", "broken and big", "cut off"])
def test_when_it_fails_nothing_is_left_behind(tmp_path, laptop):
    with pytest.raises(NoScreenshot):
        take(run=laptop, folder=tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("locked", ["b true\n", "", "something else", None])
def test_not_while_the_laptop_is_locked_or_might_be(tmp_path, locked):
    laptop = Laptop(png((64, 64)), locked=locked)
    with pytest.raises(NoScreenshot):
        take(run=laptop, folder=tmp_path)
    assert laptop.shots == []


def test_only_in_memory_never_on_the_disk(monkeypatch):
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    laptop = Laptop(png((64, 64)))
    with pytest.raises(NoScreenshot):
        take(run=laptop)
    assert laptop.shots == []


def test_the_folder_is_the_one_in_memory(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    laptop = Laptop(png((64, 64)))
    take(run=laptop)
    assert Path(laptop.shots[0][-1]).parent.parent == tmp_path


def test_a_big_one_goes_as_a_jpeg(tmp_path):
    big = png((1200, 900), noisy=True)
    assert len(big) > screenshot.MOST_AS_PNG
    sent = take(run=Laptop(big), folder=tmp_path)
    picture = Image.open(io.BytesIO(sent))
    assert (picture.format, picture.size) == ("JPEG", (1200, 900)) and len(sent) < len(big)
    assert picture.layer[1][1:3] == (1, 1)  # its colours are as sharp as its light


def test_a_huge_one_is_made_to_fit_the_way(tmp_path, monkeypatch):
    monkeypatch.setattr(screenshot, "MOST_AS_JPEG", 200_000)
    sent = take(run=Laptop(png((1600, 1200), noisy=True)), folder=tmp_path)
    assert len(sent) <= 200_000 and Image.open(io.BytesIO(sent)).format == "JPEG"
