"""The heat warning and its all clear in her voice. The tray app decides when; the words are fixed here."""
import io
import wave

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field


class Heat(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    temp_c: int = Field(ge=0, le=120)
    cooled: bool = False


def heat_router(tts) -> APIRouter:
    router = APIRouter()

    @router.post("/api/heat-warning")
    def heat_warning(heat: Heat) -> Response:
        pieces = list(tts.speak(
            f"My graphics card has cooled down to {heat.temp_c} degrees. All is well again." if heat.cooled else
            f"My graphics card is at {heat.temp_c} degrees and has been hot for a while. You may want to check on me."))
        if not pieces:
            raise HTTPException(503, "No sound came back")
        out = io.BytesIO()
        with wave.open(out, "wb") as sound:
            sound.setnchannels(1)
            sound.setsampwidth(2)
            sound.setframerate(pieces[0][0])
            sound.writeframes(b"".join(pcm for _, pcm in pieces))
        return Response(out.getvalue(), media_type="audio/wav")

    return router
