"""Framework-neutral WebSocket connection interface and adapters."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


class ConnectionClosed(Exception):
    """The peer closed the connection or it was lost."""


@runtime_checkable
class WebSocketConnection(Protocol):
    """The three operations the Live WebSocket handler needs.

    ``receive_text`` must raise :class:`ConnectionClosed` once the peer is
    gone. Wrap framework objects with the adapters below.
    """

    async def send_text(self, data: str) -> None: ...

    async def receive_text(self) -> str: ...

    async def close(self, code: int = 1000, reason: str = "") -> None: ...


class StarletteWebSocketConnection:
    """Adapter for an accepted ``starlette``/``fastapi`` WebSocket."""

    def __init__(self, websocket: Any):
        self.websocket = websocket

    async def send_text(self, data: str) -> None:
        from starlette.websockets import WebSocketDisconnect, WebSocketState

        if self.websocket.application_state != WebSocketState.CONNECTED:
            raise ConnectionClosed()
        try:
            await self.websocket.send_text(data)
        except (WebSocketDisconnect, RuntimeError) as e:
            raise ConnectionClosed() from e

    async def receive_text(self) -> str:
        from starlette.websockets import WebSocketDisconnect

        try:
            return await self.websocket.receive_text()
        except (WebSocketDisconnect, RuntimeError) as e:
            raise ConnectionClosed() from e

    async def close(self, code: int = 1000, reason: str = "") -> None:
        from starlette.websockets import WebSocketState

        if self.websocket.application_state == WebSocketState.CONNECTED:
            try:
                await self.websocket.close(code=code, reason=reason)
            except RuntimeError:
                pass


class WebsocketsConnection:
    """Adapter for a server connection of the ``websockets`` library."""

    def __init__(self, websocket: Any):
        self.websocket = websocket

    async def send_text(self, data: str) -> None:
        from websockets.exceptions import ConnectionClosed as WsClosed

        try:
            await self.websocket.send(data)
        except WsClosed as e:
            raise ConnectionClosed() from e

    async def receive_text(self) -> str:
        from websockets.exceptions import ConnectionClosed as WsClosed

        try:
            message = await self.websocket.recv()
        except WsClosed as e:
            raise ConnectionClosed() from e
        return message.decode("utf-8") if isinstance(message, bytes) else message

    async def close(self, code: int = 1000, reason: str = "") -> None:
        await self.websocket.close(code=code, reason=reason)
