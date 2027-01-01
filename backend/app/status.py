import logging
import time

from fastapi import APIRouter

logger = logging.getLogger(__name__)

_MIB = 1024 * 1024
_UNSET = object()


class SystemStatus:
    """Reports the host's GPU, RAM and CPU load, cached for a short interval."""

    def __init__(self, nvml=_UNSET, psutil_module=None, clock=time.monotonic, min_interval=0.5):
        if psutil_module is None:
            import psutil as psutil_module
        self._psutil = psutil_module
        self._clock = clock
        self._min_interval = min_interval
        self._nvml = self._init_nvml() if nvml is _UNSET else nvml
        self._handle = None
        self._cached = None
        self._cached_at = 0.0

    @staticmethod
    def _init_nvml():
        try:
            import pynvml

            pynvml.nvmlInit()
            return pynvml
        except Exception as exc:
            logger.warning("GPU status unavailable (NVML failed to start): %s", exc)
            return None

    def _gpu(self):
        if self._nvml is None:
            return None
        try:
            if self._handle is None:
                self._handle = self._nvml.nvmlDeviceGetHandleByIndex(0)
            memory = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
            load = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
            return {
                "vram_used_mb": int(memory.used // _MIB),
                "vram_total_mb": int(memory.total // _MIB),
                "load_pct": int(load.gpu),
                "temp_c": self._temperature(),
            }
        except Exception as exc:
            logger.debug("GPU status query failed: %s", exc)
            return None

    def _temperature(self) -> int | None:
        try:
            return int(self._nvml.nvmlDeviceGetTemperature(self._handle, self._nvml.NVML_TEMPERATURE_GPU))
        except Exception as exc:  # the rest of the block still shows
            logger.debug("GPU temperature query failed: %s", exc)
            return None

    def snapshot(self) -> dict:
        now = self._clock()
        if self._cached is not None and now - self._cached_at < self._min_interval:
            return self._cached
        memory = self._psutil.virtual_memory()
        self._cached = {
            "gpu": self._gpu(),
            "ram": {
                "used_mb": int((memory.total - memory.available) // _MIB),
                "total_mb": int(memory.total // _MIB),
            },
            "cpu": {
                "load_pct": round(float(self._psutil.cpu_percent(interval=None)), 1),
                "threads": int(self._psutil.cpu_count(logical=True)),
            },
        }
        self._cached_at = now
        return self._cached


def status_router(status: SystemStatus) -> APIRouter:
    router = APIRouter()

    @router.get("/api/status")
    def get_status() -> dict:
        return status.snapshot()

    return router
