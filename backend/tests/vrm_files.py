"""Tiny avatars for the tests: a binary glTF with a VRM part and nothing to see."""
import json
import struct

BONES = ("hips", "spine", "head", "leftHand", "rightHand")


def chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack("<I4s", len(data), kind) + data


def pack(text: bytes, binary: bytes = b"\0" * 8, total: int | None = None, more: bytes = b"") -> bytes:
    text += b" " * (-len(text) % 4)
    chunks = chunk(b"JSON", text) + chunk(b"BIN\0", binary) + more
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunks) if total is None else total) + chunks


def make_vrm(vrm1: bool = False, bones=BONES, more: bytes = b"", **changes) -> bytes:
    if vrm1:
        part = {"VRMC_vrm": {"specVersion": "1.0", "humanoid": {"humanBones": {b: {"node": i} for i, b in enumerate(bones)}}}}
    else:
        part = {"VRM": {"humanoid": {"humanBones": [{"bone": b, "node": i} for i, b in enumerate(bones)]},
                        "meta": {"otherLicenseUrl": "https://x.test/license"}}}
    return pack(json.dumps({"asset": {"version": "2.0"}, "nodes": [{"name": b} for b in BONES], "extensions": part, **changes}).encode(), more=more)
