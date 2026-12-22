"""HTTP API: POST /speak streams one sentence of speech as raw PCM."""
import logging
import queue
import threading

from anyio import to_thread
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from voice_server.pcm import to_pcm16
from voice_server.text import prepare


log = logging.getLogger(__name__)
_DONE = object()  # ends a chunk queue, also after an error


class SpeakRequest(BaseModel):
    text: str
    speed: float | None = Field(default=None, ge=0.5, le=1.5)


def create_app(engine, gain_db: float = 8.5) -> FastAPI:
    """`engine` has `sample_rate: int` and `stream(text, speed=None) -> Iterator[np.ndarray]`."""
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

        chunks: queue.Queue = queue.Queue()
        stop = threading.Event()

        def produce():
            # The producer owns the lock and the engine's generator, so a client
            # that goes away mid-chunk cannot leave either held.
            try:
                with lock:
                    gen = engine.stream(text, request.speed)
                    try:
                        for samples in gen:
                            chunks.put(to_pcm16(samples, gain_db))
                            if stop.is_set():
                                break
                    finally:
                        gen.close()
            except Exception:
                log.exception("speech synthesis failed")
            finally:
                chunks.put(_DONE)

        async def body():
            try:
                while (chunk := await to_thread.run_sync(chunks.get)) is not _DONE:
                    yield chunk
            finally:
                stop.set()

        threading.Thread(target=produce, daemon=True).start()
        return StreamingResponse(
            body(),
            media_type="application/octet-stream",
            headers={"X-Sample-Rate": str(engine.sample_rate)},
        )

    return app
