"""Whether Friday's services are up, and a restart for her voice server."""
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import psycopg
from fastapi import APIRouter
from fastapi.responses import JSONResponse

CHECK_TIMEOUT = 1.0
CACHE_SECONDS = 2.0
DETAILS_CACHE_SECONDS = 60.0
DETAILS_NULL_CACHE_SECONDS = 5.0
RESTART_TIMEOUT = 30
VOICE_RESTART_COMMAND = ["systemctl", "--user", "restart", "friday-voice"]


class ServiceChecks:
    def __init__(self, llm_url, voice_url, embed_url, database_url, voiceid_url="", get=httpx.get,
                 connect=psycopg.connect, run=subprocess.run, clock=time.monotonic):
        self._llm_url = llm_url.rstrip("/")
        self._voice_url = voice_url.rstrip("/")
        self._embed_url = embed_url.rstrip("/")
        self._database_url = database_url
        self._voiceid_url = voiceid_url.rstrip("/") if voiceid_url else ""
        self._get = get
        self._connect = connect
        self._run = run
        self._clock = clock
        self._cache_lock = threading.Lock()
        self._cached: dict[str, str] | None = None
        self._cached_at = 0.0
        self._restart_lock = threading.Lock()
        self._details_lock = threading.Lock()
        self._details_cached: dict[str, str | None] | None = None
        self._details_at = 0.0

    def _http(self, url: str) -> str:
        try:
            self._get(url, timeout=CHECK_TIMEOUT).raise_for_status()
            return "up"
        except Exception:
            return "down"

    def _database(self) -> str:
        if not self._database_url:
            return "off"
        try:
            conn = self._connect(self._database_url, connect_timeout=1)
            try:
                conn.execute("select 1")
            finally:
                conn.close()
            return "up"
        except Exception:
            return "down"

    @staticmethod
    def _readable(model_id) -> str | None:
        """A model id as a name to show: a path becomes its last part without .gguf/.strata."""
        if not isinstance(model_id, str) or not model_id.strip():
            return None
        name = model_id.strip().replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        for extension in (".gguf", ".strata"):
            if name.lower().endswith(extension):
                name = name[: -len(extension)]
        return name or None

    def _model_name(self, base_url: str) -> str | None:
        try:
            answer = self._get(f"{base_url}/v1/models", timeout=CHECK_TIMEOUT)
            answer.raise_for_status()
            return self._readable(answer.json()["data"][0]["id"])
        except Exception:
            return None

    def _health_model(self, base_url: str) -> str | None:
        try:
            answer = self._get(f"{base_url}/health", timeout=CHECK_TIMEOUT)
            answer.raise_for_status()
            model = answer.json().get("model")
            return model if isinstance(model, str) and model.strip() else None
        except Exception:
            return None

    def _database_version(self) -> str | None:
        if not self._database_url:
            return None
        try:
            conn = self._connect(self._database_url, connect_timeout=1)
            try:
                server = conn.execute("show server_version").fetchone()[0]
                vector = conn.execute("select extversion from pg_extension where extname = 'vector'").fetchone()
            finally:
                conn.close()
            text = f"PostgreSQL {str(server).split()[0]}"
            if vector and vector[0]:
                text += f" + pgvector {vector[0]}"
            return text
        except Exception:
            return None

    def details(self) -> dict[str, str | None]:
        """Which model, embedding model and database are behind the dots.
        Good answers are cached a minute, nulls only a few seconds (so a service
        that just started gets its name soon). Only services status() reports as
        up are asked, and a failed lookup never touches status()."""
        up = self.status()
        with self._details_lock:
            now = self._clock()
            lookups = {"model": lambda: self._model_name(self._llm_url),
                       "embed": lambda: self._model_name(self._embed_url),
                       "database": self._database_version}
            if self._voiceid_url:
                lookups["voiceid"] = lambda: self._health_model(self._voiceid_url)
            cached = self._details_cached or {}
            stale = {}
            for key, lookup in lookups.items():
                entry = cached.get(key)
                if entry is not None:
                    value, at = entry
                    if now - at < (DETAILS_CACHE_SECONDS if value is not None else DETAILS_NULL_CACHE_SECONDS):
                        continue
                stale[key] = lookup
            if stale:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    futures = {k: pool.submit(f) if up.get(k) == "up" else None for k, f in stale.items()}
                    fresh = {k: (fut.result() if fut else None) for k, fut in futures.items()}
                self._details_cached = {**cached, **{k: (v, self._clock()) for k, v in fresh.items()}}
            return {k: self._details_cached[k][0] for k in lookups}

    def status(self) -> dict[str, str]:
        with self._cache_lock:
            now = self._clock()
            if self._cached is not None and now - self._cached_at < CACHE_SECONDS:
                return dict(self._cached)
            with ThreadPoolExecutor(max_workers=5) as pool:
                model = pool.submit(self._http, f"{self._llm_url}/v1/models")
                voice = pool.submit(self._http, f"{self._voice_url}/health")
                embed = pool.submit(self._http, f"{self._embed_url}/health")
                database = pool.submit(self._database)
                voiceid = (pool.submit(self._http, f"{self._voiceid_url}/health")
                           if self._voiceid_url else None)
                result = {"model": model.result(), "voice": voice.result(),
                          "embed": embed.result(), "database": database.result()}
                if voiceid is not None:
                    result["voiceid"] = voiceid.result()
            self._cached, self._cached_at = result, self._clock()
            return dict(result)

    def restart_voice(self) -> tuple[bool, str]:
        if not self._restart_lock.acquire(blocking=False):
            return False, "already restarting"
        try:
            try:
                done = self._run(VOICE_RESTART_COMMAND, capture_output=True, text=True, timeout=RESTART_TIMEOUT)
            except Exception as error:
                return False, f"restart failed: {error}"
            if done.returncode != 0:
                return False, (done.stderr or "").strip() or f"restart failed (exit {done.returncode})"
            with self._cache_lock:
                self._cached = None
            return True, "voice server restarted"
        finally:
            self._restart_lock.release()


def services_router(checks: ServiceChecks) -> APIRouter:
    router = APIRouter()

    @router.get("/api/services")
    def services():
        status = checks.status()
        try:
            details = checks.details()
        except Exception:
            details = {"model": None, "embed": None, "database": None}
        return {"services": status, "details": details}

    @router.post("/api/services/voice/restart")
    def restart_voice():
        ok, message = checks.restart_voice()
        if ok:
            return {"ok": True, "message": message}
        code = 409 if message == "already restarting" else 500
        return JSONResponse({"ok": False, "message": message}, status_code=code)

    return router
