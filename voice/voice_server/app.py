"""HTTP API: POST /speak streams one sentence of speech as raw PCM."""
import threading

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from voice_server.pcm import to_pcm16
from voice_server.text import prepare


class SpeakRequest(BaseModel):
    text: str


def create_app(engine, gain_db: float = 8.5) -> FastAPI:
    """`engine` has `sample_rate: int` and `stream(text) -> Iterator[np.ndarray]`."""
    app = FastAPI()
    lock = threading.Lock()  # one synthesis at a time on the GPU

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/speak")
    def speak(request: SpeakRequest):
        text = prepare(request.text)
        if not text:
            raise HTTPException(status_code=400, detail="text is empty")

        def body():
            with lock:  # released when the stream ends or the client goes away
                for samples in engine.stream(text):
                    yield to_pcm16(samples, gain_db)

        return StreamingResponse(
            body(),
            media_type="application/octet-stream",
            headers={"X-Sample-Rate": str(engine.sample_rate)},
        )

    return app
