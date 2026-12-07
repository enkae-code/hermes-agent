"""Peer-UID gate: a loopback TCP client owned by another Unix user is refused before any route runs.

``hermes serve`` on a shared host: any local account can GET ``/`` and read the session token. The
gate asks the kernel which uid owns the client socket (``/proc/net/tcp{,6}``) and must equal ours.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import ipaddress
import os
import socket
import subprocess
import sys
import threading

import pytest

from tests.waiting import async_wait_until

_TABLE_HEADER = (
    "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode"
)


def _hex_addr(ip: str, byteorder: str = sys.byteorder) -> str:
    """Kernel /proc encoding: each 32-bit address word uses host byte order."""
    addr = ipaddress.ip_address(ip)
    packed = addr.packed
    return "".join(
        int.from_bytes(packed[i:i + 4], "big").to_bytes(4, byteorder).hex().upper()
        for i in range(0, len(packed), 4)
    )


def _row(local: tuple[str, int], remote: tuple[str, int], uid: int, inode: int = 12345) -> str:
    return (
        f"   0: {_hex_addr(local[0])}:{local[1]:04X} {_hex_addr(remote[0])}:{remote[1]:04X} "
        f"01 00000000:00000000 00:00000000 00000000 {uid:5d}        0 {inode} 1 "
        "0000000000000000 100 0 0 10 0"
    )


def _table(*rows: str) -> str:
    return "\n".join([_TABLE_HEADER, *rows]) + "\n"


def test_boundary_import_does_not_require_starlette():
    result = subprocess.run(
        [sys.executable, "-c", "import sys; sys.modules['starlette'] = None; import hermes_cli.web_server_boundary"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_hex_encoding_matches_kernel_layout():
    """Pin both host byte orders against the same canonical address."""
    assert _hex_addr("127.0.0.1", "little") == "0100007F"
    assert _hex_addr("127.0.0.1", "big") == "7F000001"
    assert _hex_addr("::1", "little") == "00000000000000000000000001000000"
    assert _hex_addr("::1", "big") == "00000000000000000000000000000001"


def test_parser_finds_owner_uid_in_tcp_and_tcp6():
    from hermes_cli.web_server_boundary import proc_net_socket_uid

    server = ("127.0.0.1", 9119)
    v4 = _table(
        _row(("127.0.0.1", 40000), server, 1002),  # client socket, owned by uid 1002
        _row(server, ("127.0.0.1", 40000), 1001),  # the server's own end: must not match
    )
    assert proc_net_socket_uid(("127.0.0.1", 40000), server, [v4]) == 1002
    # Kernel reports the mapped client in tcp6 with the same port: still matched.
    v6_mapped = _table(_row(("::ffff:127.0.0.1", 40001), ("::ffff:127.0.0.1", 9119), 1003))
    assert proc_net_socket_uid(("::ffff:127.0.0.1", 40001), ("::ffff:127.0.0.1", 9119), [v6_mapped]) == 1003
    # ::1 client over tcp6.
    v6 = _table(_row(("::1", 40002), ("::1", 9119), 1004))
    assert proc_net_socket_uid(("::1", 40002), ("::1", 9119), [v6]) == 1004
    # Client IP as a mapped string against a plain tcp6 row (different addresses, same socket).
    assert proc_net_socket_uid(("::ffff:127.0.0.1", 40002), ("::1", 9119), [v6]) is None


def test_parser_fails_closed_without_a_matching_row():
    from hermes_cli.web_server_boundary import proc_net_socket_uid

    table = _table(_row(("127.0.0.1", 40000), ("127.0.0.1", 9119), 1002))
    assert proc_net_socket_uid(("127.0.0.1", 40009), ("127.0.0.1", 9119), [table]) is None
    assert proc_net_socket_uid(("127.0.0.1", 40000), ("127.0.0.1", 9120), [table]) is None
    assert proc_net_socket_uid(("127.0.0.1", 40000), None, [table]) is None
    assert proc_net_socket_uid(("127.0.0.1", 40000), ("127.0.0.1", 9119), []) is None


def test_time_wait_row_with_uid_zero_is_not_matched():
    """inode 0 (TIME_WAIT, orphaned FIN_WAIT2) reports uid 0 whoever the peer is: never an owner."""
    from hermes_cli.web_server_boundary import proc_net_socket_uid

    client, server = ("127.0.0.1", 40000), ("127.0.0.1", 9119)
    time_wait = _table(_row(client, server, 0, inode=0))
    assert proc_net_socket_uid(client, server, [time_wait]) is None
    # A live row after it still wins: the skip continues the scan rather than stopping it.
    live = _table(_row(client, server, 0, inode=0), _row(client, server, 1002))
    assert proc_net_socket_uid(client, server, [live]) == 1002


def test_gate_reads_both_tables_because_the_client_family_is_not_visible(monkeypatch):
    """Both tables, always: a dual-stack server sees an IPv4 client as ``::ffff:`` but the client's
    socket is AF_INET, listed in tcp. Reading tcp6 alone refuses the owner's own client."""
    import io

    import hermes_cli.web_server_boundary as boundary

    opened = []

    def _fake_open(path, *_, **__):
        opened.append(path)
        return io.StringIO("")

    monkeypatch.setattr(boundary, "open", _fake_open, raising=False)
    assert boundary._proc_net_tables() == ["", ""]
    assert opened == ["/proc/net/tcp", "/proc/net/tcp6"]


def _uvicorn_server_scope(app):
    """Starlette's WebSocket test transport reports the server as ``testserver``; uvicorn reports the
    bound address. Without this the gate fails closed and the foreign-uid test passes for the wrong reason."""

    async def shim(scope, receive, send):
        if scope["type"] == "websocket":
            scope = {**scope, "server": ("127.0.0.1", 9119)}
        await app(scope, receive, send)

    return shim


@pytest.fixture
def serve_app(monkeypatch):
    import hermes_cli.web_server as ws
    import hermes_cli.web_server_boundary as boundary

    monkeypatch.setattr(ws.app.state, "bound_host", "127.0.0.1", raising=False)
    monkeypatch.setattr(ws.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr(ws, "_DASHBOARD_EMBEDDED_CHAT_ENABLED", True)
    monkeypatch.setattr("hermes_constants.is_wsl", lambda: False)
    return ws


def _set_owner(monkeypatch, boundary, uid: int) -> None:
    """Make /proc report the client socket (127.0.0.1:40000 -> server 127.0.0.1:9119) as owned by *uid*."""
    table = _table(_row(("127.0.0.1", 40000), ("127.0.0.1", 9119), uid))
    monkeypatch.setattr(boundary, "_proc_net_tables", lambda: [table])


@pytest.mark.platforms("linux")
def test_peer_uid_lookup_survives_default_executor_starvation(serve_app, monkeypatch):
    """A real loopback request must not queue its UID lookup behind asyncio's default executor."""
    import httpx
    import uvicorn

    async def run():
        release, blocked = threading.Event(), asyncio.Event()
        loop = asyncio.get_running_loop()
        loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(max_workers=1))

        def occupy():
            loop.call_soon_threadsafe(blocked.set)
            release.wait(30)

        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            host, port = listener.getsockname()
            monkeypatch.setattr(serve_app.app.state, "bound_port", port, raising=False)
            server = uvicorn.Server(uvicorn.Config(serve_app.app, lifespan="off", log_level="error"))
            serving = asyncio.create_task(server.serve(sockets=[listener]))
            blocker = loop.run_in_executor(None, occupy)
            try:
                await async_wait_until(lambda: server.started and blocked.is_set(), what="server up, executor blocked")
                async with httpx.AsyncClient(
                    base_url=f"http://{host}:{port}", trust_env=False, timeout=5,
                    headers={serve_app._SESSION_HEADER_NAME: serve_app._SESSION_TOKEN},
                ) as client:
                    assert (await client.get("/api/status")).status_code == 200
            finally:
                release.set()
                await blocker
                server.should_exit = True
                await asyncio.wait_for(serving, 10)

    asyncio.run(run())


@pytest.mark.platforms("linux")
def test_http_request_from_foreign_uid_is_refused_before_route(serve_app, monkeypatch):
    import hermes_cli.web_server_boundary as boundary
    from fastapi.testclient import TestClient

    _set_owner(monkeypatch, boundary, os.getuid() + 1)
    client = TestClient(serve_app.app, client=("127.0.0.1", 40000), base_url="http://127.0.0.1:9119")
    resp = client.get("/api/status", headers={serve_app._SESSION_HEADER_NAME: serve_app._SESSION_TOKEN})
    assert resp.status_code == 403


@pytest.mark.platforms("linux")
def test_http_request_from_own_uid_is_served(serve_app, monkeypatch):
    import hermes_cli.web_server_boundary as boundary
    from fastapi.testclient import TestClient

    _set_owner(monkeypatch, boundary, os.getuid())
    client = TestClient(serve_app.app, client=("127.0.0.1", 40000), base_url="http://127.0.0.1:9119")
    resp = client.get("/api/status", headers={serve_app._SESSION_HEADER_NAME: serve_app._SESSION_TOKEN})
    assert resp.status_code == 200


@pytest.mark.platforms("linux")
def test_websocket_from_foreign_uid_is_closed_before_accept(serve_app, monkeypatch):
    import hermes_cli.web_server_boundary as boundary
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    _set_owner(monkeypatch, boundary, os.getuid() + 1)
    client = TestClient(_uvicorn_server_scope(serve_app.app), client=("127.0.0.1", 40000), base_url="http://127.0.0.1:9119")
    url = f"/api/events?token={serve_app._SESSION_TOKEN}&channel=peer-uid-test"
    headers = {"Host": "127.0.0.1:9119", "Origin": "http://127.0.0.1:9119"}
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect(url, headers=headers):
            pass
    assert exc.value.code == 4403


@pytest.mark.platforms("linux")
def test_websocket_from_own_uid_is_accepted(serve_app, monkeypatch):
    import hermes_cli.web_server_boundary as boundary
    from fastapi.testclient import TestClient

    _set_owner(monkeypatch, boundary, os.getuid())
    client = TestClient(_uvicorn_server_scope(serve_app.app), client=("127.0.0.1", 40000), base_url="http://127.0.0.1:9119")
    url = f"/api/events?token={serve_app._SESSION_TOKEN}&channel=peer-uid-test"
    headers = {"Host": "127.0.0.1:9119", "Origin": "http://127.0.0.1:9119"}
    with client.websocket_connect(url, headers=headers):
        pass


@pytest.mark.platforms("linux")
def test_non_loopback_peer_of_loopback_listener_is_checked(serve_app, monkeypatch):
    import hermes_cli.web_server_boundary as boundary
    from fastapi.testclient import TestClient

    client = TestClient(serve_app.app, client=("192.0.2.7", 40000), base_url="http://127.0.0.1:9119")
    headers = {serve_app._SESSION_HEADER_NAME: serve_app._SESSION_TOKEN}
    for uid, status in ((os.getuid() + 1, 403), (os.getuid(), 200)):
        table = _table(_row(("127.0.0.1", 9119), ("192.0.2.7", 40000), 0), _row(("192.0.2.7", 40000), ("127.0.0.1", 9119), uid))
        monkeypatch.setattr(boundary, "_proc_net_tables", lambda table=table: [table])
        assert client.get("/api/status", headers=headers).status_code == status


@pytest.mark.platforms("linux")
def test_missing_peer_of_loopback_listener_is_refused(serve_app, monkeypatch):
    import hermes_cli.web_server_boundary as boundary
    from fastapi.testclient import TestClient

    monkeypatch.setattr(boundary, "_proc_net_tables", list)
    client = TestClient(serve_app.app, client=None, base_url="http://127.0.0.1:9119")
    resp = client.get("/api/status", headers={serve_app._SESSION_HEADER_NAME: serve_app._SESSION_TOKEN})
    assert resp.status_code == 403


@pytest.mark.platforms("linux")
def test_native_linux_refuses_root_and_unattributed_peers(serve_app, monkeypatch):
    """Off WSL only the owner's own sockets pass: root and lookup misses are refused."""
    import hermes_cli.web_server_boundary as boundary
    from fastapi.testclient import TestClient

    monkeypatch.setattr(os, "getuid", lambda: 4242)  # a non-root server, whoever runs the suite

    client = TestClient(serve_app.app, client=("127.0.0.1", 40000), base_url="http://127.0.0.1:9119")
    headers = {serve_app._SESSION_HEADER_NAME: serve_app._SESSION_TOKEN}
    for uid in (0, None):
        monkeypatch.setattr(boundary, "proc_net_socket_uid", lambda *_, uid=uid: uid)
        assert client.get("/api/status", headers=headers).status_code == 403


@pytest.mark.platforms("linux")
def test_wsl_admits_the_relay_but_not_another_linux_account(serve_app, monkeypatch):
    """Under WSL2 the Windows browser's connection belongs to root (the localhost relay)."""
    import hermes_cli.web_server_boundary as boundary
    from fastapi.testclient import TestClient

    monkeypatch.setattr(os, "getuid", lambda: 4242)  # uid 0 must pass as the relay, not as the owner
    monkeypatch.setattr("hermes_constants.is_wsl", lambda: True)
    client = TestClient(serve_app.app, client=("127.0.0.1", 40000), base_url="http://127.0.0.1:9119")
    headers = {serve_app._SESSION_HEADER_NAME: serve_app._SESSION_TOKEN}
    # relay (root): admitted; unattributed peer or another Linux account: refused
    for uid, status in ((0, 200), (None, 403), (4243, 403)):
        monkeypatch.setattr(boundary, "proc_net_socket_uid", lambda *_, uid=uid: uid)
        assert client.get("/api/status", headers=headers).status_code == status


@pytest.mark.platforms("linux")
def test_non_loopback_listener_is_not_checked(serve_app, monkeypatch):
    import hermes_cli.web_server_boundary as boundary
    from fastapi.testclient import TestClient

    def _boom():
        raise AssertionError("/proc must not be read for a non-loopback listener")

    monkeypatch.setattr(boundary, "_proc_net_tables", _boom)
    monkeypatch.setattr(serve_app.app.state, "bound_host", "192.0.2.1", raising=False)
    client = TestClient(serve_app.app, client=("192.0.2.7", 40000), base_url="http://192.0.2.1:9119")
    resp = client.get("/api/status", headers={serve_app._SESSION_HEADER_NAME: serve_app._SESSION_TOKEN})
    assert resp.status_code == 200
    # A non-IP listener address (unix socket, in-process "testserver") has no TCP row to check.
    monkeypatch.setattr(serve_app.app.state, "bound_host", None)  # Host check would 400 "testserver"
    client = TestClient(serve_app.app, client=("127.0.0.1", 40000))
    resp = client.get("/api/status", headers={serve_app._SESSION_HEADER_NAME: serve_app._SESSION_TOKEN})
    assert resp.status_code == 200


def test_in_process_selftest_is_not_refused(serve_app, monkeypatch):
    """The dashboard self-test calls the app in-process from a fake loopback client: no socket to
    check, so the gate must not refuse it (it would mark the dashboard as failing every minute)."""
    import hermes_cli.web_server_boundary as boundary
    from hermes_cli.web_server import DASHBOARD_HEALTH

    def _boom():
        raise AssertionError("/proc must not be read for an in-process request")

    monkeypatch.setattr(boundary, "_proc_net_tables", _boom)
    monkeypatch.setattr(DASHBOARD_HEALTH, "selftest_http_status", None)
    asyncio.run(serve_app._dashboard_selftest_once())
    # The self-test swallows exceptions: a gate that reads /proc records None, not a status. So
    # require a real response status, and that it is not the gate's 403.
    assert DASHBOARD_HEALTH.selftest_http_status is not None
    assert DASHBOARD_HEALTH.selftest_http_status != 403


@pytest.mark.platforms("not linux")
def test_non_linux_is_unchanged(serve_app, monkeypatch):
    from fastapi.testclient import TestClient

    client = TestClient(serve_app.app, client=("127.0.0.1", 40000), base_url="http://127.0.0.1:9119")
    resp = client.get("/api/status", headers={serve_app._SESSION_HEADER_NAME: serve_app._SESSION_TOKEN})
    assert resp.status_code == 200


def test_gated_mode_is_not_checked(serve_app, monkeypatch):
    """Gated mode withholds the token and a loopback reverse proxy may run as another account."""
    import hermes_cli.web_server_boundary as boundary
    from fastapi.testclient import TestClient

    def _boom():
        raise AssertionError("/proc must not be read in gated mode")

    monkeypatch.setattr(boundary, "_proc_net_tables", _boom)
    # setitem on the backing dict: setattr's undo would delattr a key State never had.
    monkeypatch.setitem(serve_app.app.state._state, "auth_required", True)
    client = TestClient(serve_app.app, client=("127.0.0.1", 40000), base_url="http://127.0.0.1:9119")
    resp = client.get("/api/status")
    assert resp.status_code != 403
