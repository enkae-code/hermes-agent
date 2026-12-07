"""HTTPX transport for socketless dashboard calls that exercise ASGI routes."""

import httpx


def in_process_transport(app, **kw):
    async def marked_app(scope, receive, send):
        await app(scope | {"hermes_in_process": True}, receive, send)

    return httpx.ASGITransport(app=marked_app, **kw)
