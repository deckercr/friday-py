from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.status import SystemStatus, status_router

MIB = 1024 * 1024


def make_nvml(raises=None):
    state = {"raises": raises}

    def memory_info(handle):
        if state["raises"]:
            raise state["raises"]
        return SimpleNamespace(total=24576 * MIB, used=17719 * MIB)

    nvml = SimpleNamespace(
        nvmlDeviceGetHandleByIndex=lambda i: f"gpu{i}",
        nvmlDeviceGetMemoryInfo=memory_info,
        nvmlDeviceGetUtilizationRates=lambda h: SimpleNamespace(gpu=41),
        nvmlDeviceGetTemperature=lambda h, sensor: 56,
        NVML_TEMPERATURE_GPU=0,
    )
    return nvml, state


class FakePsutil:
    def __init__(self):
        self.cpu_calls = 0

    def virtual_memory(self):
        return SimpleNamespace(total=48081 * MIB, available=27664 * MIB)

    def cpu_percent(self, interval=None):
        self.cpu_calls += 1
        return 28.04

    def cpu_count(self, logical=True):
        return 32


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_snapshot_reports_gpu_ram_cpu():
    nvml, _ = make_nvml()
    status = SystemStatus(nvml=nvml, psutil_module=FakePsutil(), clock=FakeClock())
    assert status.snapshot() == {
        "gpu": {"vram_used_mb": 17719, "vram_total_mb": 24576, "load_pct": 41, "temp_c": 56},
        "ram": {"used_mb": 20417, "total_mb": 48081},
        "cpu": {"load_pct": 28.0, "threads": 32},
    }


def test_status_without_nvml_reports_gpu_null():
    status = SystemStatus(nvml=None, psutil_module=FakePsutil(), clock=FakeClock())
    snap = status.snapshot()
    assert snap["gpu"] is None
    assert snap["ram"] == {"used_mb": 20417, "total_mb": 48081}
    assert snap["cpu"] == {"load_pct": 28.0, "threads": 32}


def test_status_when_nvml_query_raises():
    nvml, state = make_nvml(raises=RuntimeError("nvml gone"))
    clock = FakeClock()
    status = SystemStatus(nvml=nvml, psutil_module=FakePsutil(), clock=clock)
    assert status.snapshot()["gpu"] is None
    state["raises"] = None
    clock.now += 1.0
    assert status.snapshot()["gpu"]["vram_total_mb"] == 24576


def test_no_temperature_leaves_the_rest_of_the_gpu_block():
    nvml, _ = make_nvml()
    del nvml.nvmlDeviceGetTemperature
    gpu = SystemStatus(nvml=nvml, psutil_module=FakePsutil(), clock=FakeClock()).snapshot()["gpu"]
    assert gpu["temp_c"] is None and gpu["load_pct"] == 41


def test_snapshots_within_interval_are_cached():
    fake = FakePsutil()
    clock = FakeClock()
    status = SystemStatus(nvml=None, psutil_module=fake, clock=clock)
    status.snapshot()
    clock.now += 0.2
    status.snapshot()
    assert fake.cpu_calls == 1
    clock.now += 0.4
    status.snapshot()
    assert fake.cpu_calls == 2


def test_api_status_route():
    snap = {
        "gpu": None,
        "ram": {"used_mb": 1, "total_mb": 2},
        "cpu": {"load_pct": 3.0, "threads": 4},
    }
    app = FastAPI()
    app.include_router(status_router(SimpleNamespace(snapshot=lambda: snap)))
    response = TestClient(app).get("/api/status")
    assert response.status_code == 200
    assert response.json() == snap
