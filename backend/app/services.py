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
RESTART_TIMEOUT = 30
VOICE_RESTART_COMMAND = ["systemctl", "--user", "restart", "friday-voice"]


class ServiceChecks:
    def __init__(self, llm_url, voice_url, embed_url, database_url, get=httpx.get,
                 connect=psycopg.connect, run=subprocess.run, clock=time.monotonic):
        self._llm_url = llm_url.rstrip("/")
        self._voice_url = voice_url.rstrip("/")
        self._embed_url = embed_url.rstrip("/")
        self._database_url = database_url
        self._get = get
        self._connect = connect
        self._run = run
        self._clock = clock
        self._cache_lock = threading.Lock()
        self._cached: dict[str, str] | None = None
        self._cached_at = 0.0
        self._restart_lock = threading.Lock()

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

    def status(self) -> dict[str, str]:
        with self._cache_lock:
            now = self._clock()
            if self._cached is not None and now - self._cached_at < CACHE_SECONDS:
                return dict(self._cached)
            with ThreadPoolExecutor(max_workers=4) as pool:
                model = pool.submit(self._http, f"{self._llm_url}/v1/models")
                voice = pool.submit(self._http, f"{self._voice_url}/health")
                embed = pool.submit(self._http, f"{self._embed_url}/health")
                database = pool.submit(self._database)
                result = {"model": model.result(), "voice": voice.result(),
                          "embed": embed.result(), "database": database.result()}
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
        return {"services": checks.status()}

    @router.post("/api/services/voice/restart")
    def restart_voice():
        ok, message = checks.restart_voice()
        if ok:
            return {"ok": True, "message": message}
        code = 409 if message == "already restarting" else 500
        return JSONResponse({"ok": False, "message": message}, status_code=code)

    return router
