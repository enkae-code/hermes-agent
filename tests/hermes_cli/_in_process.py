"""Mark socketless dashboard calls (HTTPX ASGITransport, Starlette TestClient) as in-process.

They carry a synthetic peer with no kernel socket, so the peer-UID gate would rightly refuse them.
"""

import httpx


def in_process_app(app):
    async def marked_app(scope, receive, send):
        await app(scope | {"hermes_in_process": True}, receive, send)

    return marked_app


def in_process_transport(app, **kw):
    return httpx.ASGITransport(app=in_process_app(app), **kw)
