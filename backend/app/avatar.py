import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response

AVATAR_PATH = Path(os.environ.get("FRIDAY_AVATAR_PATH", "~/.config/friday/avatar/friday.vrm")).expanduser()


def _matches(header: str, etag: str) -> bool:
    for candidate in header.split(","):
        candidate = candidate.strip().removeprefix("W/")
        if candidate == "*" or candidate == etag:
            return True
    return False


def avatar_router(path: Path) -> APIRouter:
    router = APIRouter()

    @router.get("/api/avatar")
    def get_avatar(request: Request) -> Response:
        try:
            stat = path.stat()
        except OSError:
            raise HTTPException(status_code=404, detail="avatar not found")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="avatar not found")
        # The model is 25 MB: let the window keep it, but check before reuse.
        headers = {"Cache-Control": "no-cache", "ETag": f'"{stat.st_size:x}-{stat.st_mtime_ns:x}"'}
        if _matches(request.headers.get("if-none-match", ""), headers["ETag"]):
            return Response(status_code=304, headers=headers)
        return FileResponse(path, media_type="model/gltf-binary", headers=headers)

    return router
