import os
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

AVATAR_PATH = Path(os.environ.get("FRIDAY_AVATAR_PATH", "~/.config/friday/avatar/friday.vrm")).expanduser()


def avatar_router(path: Path) -> APIRouter:
    router = APIRouter()

    @router.get("/api/avatar")
    def get_avatar() -> FileResponse:
        if not path.is_file():
            raise HTTPException(status_code=404, detail="avatar not found")
        return FileResponse(path, media_type="model/gltf-binary")

    return router
