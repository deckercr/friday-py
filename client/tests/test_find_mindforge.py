import json
import subprocess

import pytest

from find_mindforge import find_local, find_remote, local_networks

ADDRS = json.dumps([
    {"ifname": "lo", "operstate": "UNKNOWN", "addr_info": [{"local": "127.0.0.1", "prefixlen": 8}]},
    {"ifname": "wlan0", "operstate": "UP", "addr_info": [{"local": "192.168.0.126", "prefixlen": 24}]},
    {"ifname": "eth0", "operstate": "UP", "addr_info": [{"local": "10.1.2.3", "prefixlen": 8}]},
    {"ifname": "eth1", "operstate": "DOWN", "addr_info": [{"local": "192.168.9.2", "prefixlen": 24}]},
    {"ifname": "eth2", "operstate": "UP", "addr_info": [{"local": "8.8.8.8", "prefixlen": 24}]},
    {"ifname": "tailscale0", "operstate": "UNKNOWN", "addr_info": [{"local": "100.64.0.5", "prefixlen": 32}]},
    {"ifname": "docker0", "operstate": "UP", "addr_info": [{"local": "172.17.0.1", "prefixlen": 16}]},
    {"ifname": "br-abc", "operstate": "UP", "addr_info": [{"local": "172.18.0.1", "prefixlen": 16}]},
])


def runner(stdout="", returncode=0, error=None):
    def run(command, **kwargs):
        if error:
            raise error
        return subprocess.CompletedProcess(command, returncode, stdout, "")
    return run


def test_only_the_laptops_own_private_networks():
    nets = local_networks(runner(ADDRS))
    assert [(str(net), own) for net, own in nets] == [("192.168.0.0/24", "192.168.0.126"), ("10.1.2.0/24", "10.1.2.3")]


def test_the_name_is_tried_before_scanning():
    asked = []
    assert find_local(probe=lambda h: asked.append(h) or True, resolve=lambda n: "10.0.0.4", run=runner(ADDRS)) == ["10.0.0.4"]
    assert asked == ["10.0.0.4"]


def test_scan_finds_mindforge_and_skips_the_laptop():
    asked = []

    def probe(host):
        asked.append(host)
        return host in ("192.168.0.23", "192.168.0.126")

    assert find_local(probe=probe, resolve=lambda n: None, run=runner(ADDRS)) == ["192.168.0.23"]
    assert "192.168.0.126" not in asked and len(asked) == 253 * 2


def test_nothing_found_is_an_empty_list():
    assert find_local(probe=lambda h: False, resolve=lambda n: None, run=runner(ADDRS)) == []


def tailscale(peers, state="Running"):
    return runner(json.dumps({"BackendState": state, "Peer": {str(i): p for i, p in enumerate(peers)}}))


def peer(name, ips, online=True):
    return {"HostName": name, "TailscaleIPs": ips, "Online": online}


def test_remote_prefers_the_online_mindforge_and_ipv4():
    run = tailscale([peer("family-hub", ["100.64.0.1"]), peer("mindForge", ["100.64.0.2"], online=False),
                     peer("mindForge", ["fd7a::1", "100.64.0.3"])])
    assert find_remote(run) == ["100.64.0.3", "100.64.0.2"]


@pytest.mark.parametrize("run, words", [
    (runner(error=FileNotFoundError()), "installed"),
    (runner(error=subprocess.TimeoutExpired("tailscale", 5)), "answer"),
    (runner("", returncode=1), "running"),
    (runner("nonsense"), "running"),
    (tailscale([], state="Stopped"), "running"),
    (runner(json.dumps({"BackendState": "Running", "Peer": None})), "mindforge"),
])
def test_remote_problems_are_explained(run, words):
    with pytest.raises(ValueError, match=words):
        find_remote(run)
