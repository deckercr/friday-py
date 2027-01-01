import numpy as np
from fastapi import FastAPI, HTTPException, Request

SAMPLE_RATE = 16000
MIN_SECONDS = 0.5
MAX_SECONDS = 60.0
DIM = 256


def create_app(embedder) -> FastAPI:
    app = FastAPI(title="friday-voiceid")

    @app.get("/health")
    def health():
        return {"status": "ok", "model": embedder.model_name, "dim": DIM}

    @app.post("/embed")
    async def embed(request: Request):
        pcm = await request.body()
        if not pcm or len(pcm) % 2:
            raise HTTPException(400, "audio must be whole 16-bit samples")
        seconds = len(pcm) / 2 / SAMPLE_RATE
        if seconds < MIN_SECONDS:
            raise HTTPException(400, "audio shorter than 0.5 s")
        if seconds > MAX_SECONDS:
            raise HTTPException(413, "audio longer than 60 s")
        vec = np.asarray(embedder.embed(pcm), dtype=np.float32)
        vec = vec / max(float(np.linalg.norm(vec)), 1e-12)
        return {
            "embedding": vec.tolist(),
            "model": embedder.model_name,
            "seconds": seconds,
        }

    return app
