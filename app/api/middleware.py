"""Request correlation middleware."""

import re
import uuid
from contextvars import ContextVar
from typing import Any

REQUEST_ID_HEADER = "X-Request-ID"
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

request_id_context: ContextVar[str | None] = ContextVar(
    "request_id",
    default=None,
)


def get_request_id() -> str | None:
    """Return the request ID for the current context."""
    return request_id_context.get()


class RequestIdMiddleware:
    """Pure ASGI middleware that adds correlation IDs to HTTP responses."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        request_id: str | None = None
        for name, value in scope.get("headers", []):
            if name.lower() == REQUEST_ID_HEADER.encode("ascii").lower():
                try:
                    candidate = value.decode("ascii")
                except UnicodeDecodeError:
                    break
                if REQUEST_ID_PATTERN.fullmatch(candidate):
                    request_id = candidate
                break

        if request_id is None:
            request_id = str(uuid.uuid4())

        token = request_id_context.set(request_id)

        async def send_with_request_id(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                headers = [
                    (name, value)
                    for name, value in message.get("headers", [])
                    if name.lower() != REQUEST_ID_HEADER.encode("ascii").lower()
                ]
                headers.append(
                    (
                        REQUEST_ID_HEADER.encode("ascii").lower(),
                        request_id.encode("ascii"),
                    )
                )
                message = {**message, "headers": headers}
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            request_id_context.reset(token)
