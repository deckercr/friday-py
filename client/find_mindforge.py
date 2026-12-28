"""Look for Mindforge on the local network and on Tailscale.

Run it: uv run python find_mindforge.py
"""
import ipaddress
import json
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor

import connection

MACHINE = "mindforge"
LOCAL_NAME = "mindForge.local"
SCAN_TIMEOUT_SECONDS = 1.0
SCAN_THREADS = 64
# Networks that live inside this laptop, and Tailscale's own.
_SKIP = ("lo", "docker", "br-", "veth", "virbr", "tailscale")


def local_networks(run=subprocess.run) -> list[tuple[ipaddress.IPv4Network, str]]:
    """Each private network the laptop is on, as (at most a /24 around it, its own address)."""
    result = run(["ip", "-j", "-4", "addr"], capture_output=True, text=True, timeout=5, check=False)
    found = []
    for interface in json.loads(result.stdout or "[]"):
        if interface.get("operstate") != "UP" or interface.get("ifname", "").startswith(_SKIP):
            continue
        for address in interface.get("addr_info", []):
            own = ipaddress.ip_address(address["local"])
            if own.is_private:
                prefix = max(24, address["prefixlen"])
                found.append((ipaddress.ip_network(f"{own}/{prefix}", strict=False), str(own)))
    return found


def _resolve(name: str) -> str | None:
    try:
        return socket.getaddrinfo(name, None, socket.AF_INET, socket.SOCK_STREAM)[0][4][0]
    except OSError:
        return None


def _quick_probe(host: str) -> bool:
    return connection.probe(host, timeout=SCAN_TIMEOUT_SECONDS)


def find_local(probe=_quick_probe, resolve=_resolve, run=subprocess.run) -> list[str]:
    """Addresses on this network where Friday answers."""
    named = resolve(LOCAL_NAME)
    if named and probe(named):
        return [named]
    hosts = [str(host) for network, own in local_networks(run) for host in network.hosts() if str(host) != own]
    with ThreadPoolExecutor(SCAN_THREADS) as pool:
        return [host for host, answers in zip(hosts, pool.map(probe, hosts)) if answers]


def find_remote(run=subprocess.run) -> list[str]:
    """Mindforge's Tailscale addresses, online ones first. ValueError, worded for the user, if there are none."""
    try:
        result = run(["tailscale", "status", "--json"], capture_output=True, text=True, timeout=5, check=False)
    except FileNotFoundError:
        raise ValueError("Tailscale isn't installed on this laptop") from None
    except subprocess.TimeoutExpired:
        raise ValueError("Tailscale didn't answer") from None
    try:
        status = json.loads(result.stdout)
    except ValueError:
        status = {}
    if status.get("BackendState") != "Running":
        raise ValueError("Tailscale isn't running on this laptop")
    peers = [p for p in (status.get("Peer") or {}).values() if p.get("HostName", "").lower() == MACHINE]
    peers.sort(key=lambda p: not p.get("Online"))
    hosts = [ip for p in peers for ip in p.get("TailscaleIPs") or [] if ":" not in ip]
    if not hosts:
        raise ValueError("No machine called mindforge is on your Tailscale network")
    return hosts


def main() -> None:
    print("Local network: searching...")
    print("  " + (", ".join(find_local()) or "Mindforge wasn't found"))
    try:
        hosts = find_remote()
    except ValueError as exc:
        print(f"Tailscale: {exc}")
        return
    print("Tailscale:")
    for host in hosts:
        print(f"  {host} ({'Friday answers' if connection.probe(host) else 'Friday is not answering'})")


if __name__ == "__main__":
    main()
