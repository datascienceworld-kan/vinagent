"""FastAPI integration: expose a LiveChatRoom as a WebSocket endpoint.

Requires ``fastapi`` (not a dependency of vinagent itself)::

    from fastapi import FastAPI
    from vinagent.live.transports.fastapi import create_live_router

    app = FastAPI()
    app.include_router(create_live_router(room, authenticate=my_auth))

Clients connect to ``ws://host/live/ws?session_id=<optional>`` and speak the
protocol described in :mod:`vinagent.live.transports.protocol`.
"""

# No ``from __future__ import annotations`` here: FastAPI must see the real
# ``WebSocket`` class (imported inside create_live_router) in the endpoint
# signature, not a string it cannot resolve.
import uuid
from typing import TYPE_CHECKING, Awaitable, Callable, Optional

from vinagent.live.transports.base import StarletteWebSocketConnection
from vinagent.live.transports.websocket import (
    CLOSE_POLICY_VIOLATION,
    LiveWebSocketHandler,
)

if TYPE_CHECKING:
    from fastapi import APIRouter, WebSocket

    from vinagent.live.room import LiveChatRoom

Authenticator = Callable[["WebSocket"], Awaitable[Optional[str]]]


def create_live_router(
    room: "LiveChatRoom",
    path: str = "/live/ws",
    handler: Optional[LiveWebSocketHandler] = None,
    authenticate: Optional[Authenticator] = None,
    allow_query_user_id: bool = False,
) -> "APIRouter":
    """Build an APIRouter with one WebSocket route serving ``room``.

    Args:
        authenticate: Returns the user id of an incoming connection (e.g.
            from a token header or cookie), or None to refuse it. Strongly
            recommended in production.
        allow_query_user_id: Without ``authenticate``, take the user id from
            the ``user_id`` query parameter. Anyone can then claim any id, so
            use it only for development. Otherwise every connection gets an
            anonymous id and cannot resume earlier sessions.
    """
    try:
        from fastapi import APIRouter, WebSocket
    except ImportError as e:  # pragma: no cover - depends on environment
        raise ImportError(
            "create_live_router needs fastapi: pip install fastapi uvicorn"
        ) from e

    handler = handler or LiveWebSocketHandler(room)
    router = APIRouter()

    @router.websocket(path)
    async def live_endpoint(
        websocket: WebSocket,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> None:
        if authenticate is not None:
            user = await authenticate(websocket)
        elif allow_query_user_id and user_id:
            user = user_id
        else:
            user = f"guest-{uuid.uuid4().hex[:12]}"
        if not user:
            await websocket.close(code=CLOSE_POLICY_VIOLATION)
            return
        await websocket.accept()
        await handler.serve(
            StarletteWebSocketConnection(websocket), user, session_id=session_id
        )

    return router
