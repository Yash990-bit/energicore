"""Phase 10 ASGI API security, streaming payload-size, rate-limit, and request-ID middleware."""

from __future__ import annotations

import hmac
import threading
import time
import uuid
from collections import OrderedDict, deque
from typing import Any, Callable

from fastapi.responses import JSONResponse

from energicore.config.runtime import RuntimeConfig

_PUBLIC_PROBE_PATHS = frozenset({"/health", "/health/live", "/health/ready", "/observability/metrics"})
_HEALTH_PROBE_PATHS = frozenset({"/health", "/health/live", "/health/ready"})


class _PayloadTooLargeError(Exception):
    """Internal sentinel raised when a streamed/chunked request body exceeds max_request_bytes."""


class RequestHardeningMiddleware:
    """Pure ASGI middleware enforcing request-ID, Content-Length & chunked body limits, API key auth, and bounded rate limiting."""

    def __init__(self, app: Any, config: RuntimeConfig, max_tracked_clients: int = 4096) -> None:
        self.app = app
        self.config = config
        self.max_tracked_clients = max(64, int(max_tracked_clients))
        self._lock = threading.Lock()
        self._requests_by_client: OrderedDict[str, deque[float]] = OrderedDict()

    def _prune_idle_clients_locked(self, cutoff: float) -> None:
        empty_keys: list[str] = []
        for k, dq in self._requests_by_client.items():
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if not dq:
                empty_keys.append(k)
        for k in empty_keys:
            del self._requests_by_client[k]
        while len(self._requests_by_client) > self.max_tracked_clients:
            self._requests_by_client.popitem(last=False)

    def _is_rate_limited(self, client_id: str, now: float) -> bool:
        rpm = self.config.rate_limit_rpm
        if rpm <= 0:
            return False
        cutoff = now - 60.0
        with self._lock:
            dq = self._requests_by_client.get(client_id)
            if dq is None:
                if len(self._requests_by_client) >= self.max_tracked_clients:
                    self._prune_idle_clients_locked(cutoff)
                    if len(self._requests_by_client) >= self.max_tracked_clients:
                        self._requests_by_client.popitem(last=False)
                dq = deque()
                self._requests_by_client[client_id] = dq
            else:
                self._requests_by_client.move_to_end(client_id)
                while dq and dq[0] <= cutoff:
                    dq.popleft()
            if len(dq) >= rpm:
                return True
            dq.append(now)
            return False

    def _extract_client_ip(self, scope: dict[str, Any], headers: dict[bytes, bytes]) -> str:
        peer = scope.get("client")
        peer_ip = str(peer[0]) if peer and len(peer) >= 1 else "unknown"
        if self.config.trusted_proxies and peer_ip in self.config.trusted_proxies:
            xff = headers.get(b"x-forwarded-for", b"").decode("latin-1").strip()
            if xff:
                return xff.split(",")[0].strip() or peer_ip
        return peer_ip

    def _is_authorized(self, method: str, path: str, headers: dict[bytes, bytes]) -> bool:
        if not self.config.require_api_key:
            return True
        if method.upper() == "OPTIONS":
            return True
        if path in _PUBLIC_PROBE_PATHS:
            return True
        expected = self.config.api_key or ""
        provided = headers.get(b"x-api-key", b"").decode("latin-1").strip()
        if not provided:
            auth = headers.get(b"authorization", b"").decode("latin-1").strip()
            if auth.lower().startswith("bearer "):
                provided = auth[7:].strip()
        if not provided or not expected:
            return False
        return hmac.compare_digest(provided, expected)

    async def __call__(self, scope: dict[str, Any], receive: Callable, send: Callable) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        request_id = headers.get(b"x-request-id", b"").decode("latin-1").strip() or uuid.uuid4().hex[:16]
        path = str(scope.get("path", ""))
        method = str(scope.get("method", "GET")).upper()

        async def _send_json_error(status_code: int, detail: str) -> None:
            resp = JSONResponse(
                status_code=status_code,
                content={"detail": detail, "request_id": request_id},
                headers={"X-Request-ID": request_id},
            )
            await resp(scope, receive, send)

        # 1. Payload size guard (Content-Length fast-path)
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                if int(content_length.decode("latin-1")) > self.config.max_request_bytes:
                    await _send_json_error(413, "Request payload too large.")
                    return
            except ValueError:
                await _send_json_error(400, "Invalid Content-Length header.")
                return

        # 2. Optional API key check (OPTIONS preflight & public probes exempted)
        if not self._is_authorized(method, path, headers):
            await _send_json_error(401, "Unauthorized.")
            return

        # 3. Optional per-client sliding-window rate limit
        if method != "OPTIONS" and path not in _HEALTH_PROBE_PATHS and self.config.rate_limit_rpm > 0:
            client_ip = self._extract_client_ip(scope, headers)
            if self._is_rate_limited(client_ip, time.monotonic()):
                await _send_json_error(429, "Rate limit exceeded.")
                return

        # 4. Streaming/chunked body-size guard at ASGI receive boundary
        received_bytes = 0
        max_bytes = self.config.max_request_bytes
        response_started = False

        async def guarded_receive() -> dict[str, Any]:
            nonlocal received_bytes
            message = await receive()
            if message.get("type") == "http.request":
                body = message.get("body", b"")
                received_bytes += len(body)
                if received_bytes > max_bytes:
                    raise _PayloadTooLargeError()
            return message

        async def send_with_request_id(message: dict[str, Any]) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
                raw_headers = list(message.get("headers", []))
                if not any(k.lower() == b"x-request-id" for k, _ in raw_headers):
                    raw_headers.append((b"x-request-id", request_id.encode("latin-1")))
                message["headers"] = raw_headers
            await send(message)

        try:
            await self.app(scope, guarded_receive, send_with_request_id)
        except _PayloadTooLargeError:
            if not response_started:
                await _send_json_error(413, "Request payload too large.")
