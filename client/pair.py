"""Pair this laptop with Mindforge, over SSH.

uv run python pair.py [ssh-host] [--address IP]
"""
import argparse
import re
import socket
import subprocess
import sys

import pairing

REMOTE = "cd ~/Projects/friday/backend && ~/.local/bin/uv run python -m app.pairing add {name}"


def device_name(hostname: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "-", hostname).strip("-_.")[:64] or "laptop"


def pair(host: str, address: str | None = None, run=subprocess.run, name: str | None = None) -> pairing.Pairing:
    """Ask Mindforge for a key and save it. ValueError, worded for the user, if that fails."""
    command = ["ssh", *(["-o", f"HostName={address}"] if address else []), "--", host,
               REMOTE.format(name=name or device_name(socket.gethostname()))]
    # Its messages (a password, Tailscale's link) go straight to the terminal.
    result = run(command, stdout=subprocess.PIPE, text=True, check=False)
    if result.returncode != 0:
        raise ValueError("Mindforge did not pair this laptop (see above)")
    lines = result.stdout.strip().splitlines()
    try:
        made = pairing.parse(lines[-1] if lines else "")
    except ValueError as exc:
        raise ValueError(f"Mindforge's answer made no sense ({exc})") from None
    pairing.save(made)
    return made


def main() -> int:
    parser = argparse.ArgumentParser(description="Pair this laptop with Mindforge")
    parser.add_argument("host", nargs="?", default="mindforge", help="the ssh host (default: mindforge)")
    parser.add_argument("--address", help="use this address for it, e.g. the Tailscale one")
    args = parser.parse_args()
    try:
        made = pair(args.host, args.address)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"Paired as {made.device}. If this was the first device, lock Mindforge now by restarting Friday there:\n"
          "  systemctl --user restart friday-backend")
    return 0


if __name__ == "__main__":
    sys.exit(main())
