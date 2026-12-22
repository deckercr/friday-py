"""
Reads the default microphone and writes raw int16 mono blocks to stdout.

The tray runs this as a child process because PortAudio streams cannot be
recovered in-process after PipeWire restarts (close() and abort() hang), but a
child process can simply be killed and replaced.

    python -u mic_helper.py --rate 16000 --block 1280
"""
import argparse
import signal
import sys


def _open_stream(rate: int, block: int):
    import sounddevice as sd

    # Raw: bytes, no numpy (importing it costs ~0.8 s of CPU per helper start).
    return sd.RawInputStream(samplerate=rate, channels=1, dtype="int16", blocksize=block)


def main(argv=None, open_stream=_open_stream, out=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", type=int, default=16000)
    parser.add_argument("--block", type=int, default=1280)
    args = parser.parse_args(argv)
    out = out if out is not None else sys.stdout.buffer
    try:
        with open_stream(args.rate, args.block) as stream:
            while True:
                data, _overflowed = stream.read(args.block)
                out.write(bytes(data))
                out.flush()
    except (BrokenPipeError, KeyboardInterrupt, EOFError):
        return 0
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        sys.exit(main())
    except BrokenPipeError:
        sys.exit(0)
