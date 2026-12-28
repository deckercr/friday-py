"""Pair this laptop with Mindforge, over SSH.

uv run python pair.py [ssh-host] [--address IP]
"""
import argparse
import hashlib
import re
import socket
import subprocess
import sys
import uuid
from pathlib import Path

import pairing

REMOTE = "cd ~/Projects/friday/backend && ~/.local/bin/uv run python -m app.pairing add {name}"


def machine_id() -> str:
    """Something that stays the same on this computer and differs on others."""
    try:
        return Path("/etc/machine-id").read_text().strip() or str(uuid.getnode())
    except OSError:
        return str(uuid.getnode())


def device_name(hostname: str, machine: str) -> str:
    """The computer's name plus a short ID, so two with the same name don't
    replace each other's key, while pairing again replaces this one's."""
    name = re.sub(r"[^A-Za-z0-9_.-]", "-", hostname).strip("-_.")[:50] or "laptop"
    return f"{name}-{hashlib.sha256(b'friday ' + machine.encode()).hexdigest()[:6]}"


def pair(host: str, address: str | None = None, run=subprocess.run, name: str | None = None) -> pairing.Pairing:
    """Ask Mindforge for a key and save it. ValueError, worded for the user, if that fails."""
    command = ["ssh", *(["-o", f"HostName={address}"] if address else []), "--", host,
               REMOTE.format(name=name or device_name(socket.gethostname(), machine_id()))]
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
    print(f"Paired as {made.device}. If this was the first device, restart Friday on Mindforge once:\n"
          "  systemctl --user restart friday-backend")
    return 0


if __name__ == "__main__":
    sys.exit(main())
