"""Bound request ingestion and log forecast request outcomes."""

import asyncio
import logging
from time import monotonic
from uuid import uuid4

from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

MAX_BODY_BYTES = 512 * 1024
BODY_TIMEOUT_SECONDS = 10.0
FORECAST_ROUTES = frozenset({"/v1/forecast", "/v1/backtest"})
logger = logging.getLogger("uvicorn.error.forecast")


class RequestLimits:
    """Enforce request-body limits before JSON decoding."""

    def __init__(
        self,
        app: ASGIApp,
        max_bytes: int = MAX_BODY_BYTES,
        body_timeout: float = BODY_TIMEOUT_SECONDS,
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.body_timeout = body_timeout

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        route = scope["path"]
        root = scope.get("root_path", "")
        if root and route.startswith(f"{root}/"):
            route = route[len(root) :]
        if route not in FORECAST_ROUTES:
            await self.app(scope, receive, send)
            return

        started = monotonic()
        request_id = uuid4().hex
        body = bytearray()
        status = 500

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = [
                    (key, value)
                    for key, value in message.get("headers", [])
                    if key.lower() not in {b"x-request-id", b"cache-control"}
                ]
                headers.extend(
                    [(b"x-request-id", request_id.encode()), (b"cache-control", b"no-store")]
                )
                message = {**message, "headers": headers}
            await send(message)

        delivered = False

        async def replay() -> Message:
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            payload = bytes(body)
            body.clear()
            return {"type": "http.request", "body": payload, "more_body": False}

        async def reject(code: int, detail: str) -> None:
            response = JSONResponse({"detail": detail}, status_code=code)
            await response(scope, receive, send_with_id)

        try:
            oversized = False
            try:
                async with asyncio.timeout(self.body_timeout):
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            status = 499
                            return
                        chunk = message.get("body", b"")
                        if len(body) + len(chunk) > self.max_bytes:
                            oversized = True
                            break
                        body.extend(chunk)
                        if not message.get("more_body", False):
                            break
            except TimeoutError:
                await reject(408, "Request body timed out")
                return

            if oversized:
                await reject(413, "Request body too large")
                return
            await self.app(scope, replay, send_with_id)
        finally:
            logger.info(
                "forecast_request route=%s status=%d duration_ms=%.2f request_id=%s",
                route,
                status,
                (monotonic() - started) * 1000,
                request_id,
            )
