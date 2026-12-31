"""Is this file an avatar she can wear, and does it keep to itself?

A glTF may name files by address, and whatever opens it fetches them. Friday's
window would then ask the internet, or this machine, for whatever a stranger's
file says, so only files with everything inside are let in."""
import json
import re
import struct
from pathlib import Path

MAX_JSON_BYTES = 20 * 1024 * 1024
BONES = ("head", "leftHand", "rightHand")  # what her view and her movements need


INSIDE = re.compile(r"data:[^,\r\n\u2028\u2029]*,[^\r\n\u2028\u2029]*")  # the loader takes anything else for a path


class NotAnAvatar(ValueError):
    """Says to the user what is wrong."""


NO_VRM = "That isn't a VRM file she can wear."
DAMAGED = "That VRM file is damaged or incomplete."
FETCHES = "That VRM file loads parts from outside itself, so she won't open it."


def _description(path: Path) -> dict:
    size = path.stat().st_size
    with path.open("rb") as file:
        head = file.read(20)
        if head[:4] != b"glTF":
            raise NotAnAvatar(NO_VRM)
        if len(head) < 20:
            raise NotAnAvatar(DAMAGED)
        version, total, length, kind = struct.unpack("<II I4s", head[4:])
        if version != 2 or kind != b"JSON":
            raise NotAnAvatar(NO_VRM)
        if total != size or length > min(size - 20, MAX_JSON_BYTES):
            raise NotAnAvatar(DAMAGED)
        text = file.read(length)
        # One description and at most one body: a loader would take the last description.
        rest = size - 20 - length
        if rest:
            body = file.read(8)
            if len(body) < 8 or body[4:] != b"BIN\0" or struct.unpack("<I", body[:4])[0] != rest - 8:
                raise NotAnAvatar(DAMAGED)
    try:
        found = json.loads(text)
    except (ValueError, RecursionError):
        raise NotAnAvatar(DAMAGED) from None
    if not isinstance(found, dict):
        raise NotAnAvatar(NO_VRM)
    return found


def _fetches(found: dict) -> bool:
    left = [found]
    while left:
        part = left.pop()
        if isinstance(part, dict):
            if "uri" in part and not (isinstance(part["uri"], str) and INSIDE.fullmatch(part["uri"])):
                return True
            left.extend(part.values())
        elif isinstance(part, list):
            left.extend(part)
    return False


def _bones(found: dict) -> dict:
    """Bone name -> number of its node, from either kind of VRM."""
    parts = found.get("extensions")
    if not isinstance(parts, dict):
        return {}
    for name in ("VRMC_vrm", "VRM"):
        part = parts.get(name)
        humanoid = part.get("humanoid") if isinstance(part, dict) else None
        bones = humanoid.get("humanBones") if isinstance(humanoid, dict) else None
        if isinstance(bones, dict):
            return {bone: at.get("node") for bone, at in bones.items() if isinstance(at, dict)}
        if isinstance(bones, list):
            return {at["bone"]: at.get("node") for at in bones if isinstance(at, dict) and isinstance(at.get("bone"), str)}
    return {}


def check_vrm(path: Path) -> None:
    """NotAnAvatar if the file at `path` is none, or would fetch anything."""
    found = _description(path)
    if _fetches(found):
        raise NotAnAvatar(FETCHES)
    bones, nodes = _bones(found), found.get("nodes")
    count = len(nodes) if isinstance(nodes, list) else 0
    if not bones:
        raise NotAnAvatar(NO_VRM)
    if not all(type(bones.get(bone)) is int and 0 <= bones[bone] < count for bone in BONES):
        raise NotAnAvatar("That VRM file has no head or hands she could move.")
