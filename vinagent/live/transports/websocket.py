"""Serve a LiveChatRoom over WebSocket connections.

One connection carries one user in one session. The handler

* opens the session (new, rejoined while active, or resumed from the room's
  store) and sends ``session.ready`` with the recent transcript;
* forwards every session event to the client, dropping the connection
  (close code 1013) when the client falls more than ``max_queue`` events
  behind;
* turns client messages into room actions: ``text.input`` is routed by the
  room's orchestrator in the background, so ``turn.cancel`` stays responsive
  while an agent is answering.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Dict, Iterable, Optional, Set, Tuple, Union

from vinagent.live.events import LiveEvent, LiveEventType
from vinagent.live.participant import HumanParticipant, Participant
from vinagent.live.state import TransportType
from vinagent.live.transports.base import ConnectionClosed, WebSocketConnection
from vinagent.live.transports.protocol import (
    PING,
    PONG,
    PROTOCOL_ERROR,
    SESSION_END,
    TEXT_INPUT,
    TURN_CANCEL,
    ProtocolError,
    encode_control,
    encode_event,
    parse_client_message,
    session_ready,
)

if TYPE_CHECKING:
    from vinagent.live.room import LiveChatRoom
    from vinagent.live.session import LiveSession

logger = logging.getLogger(__name__)

CLOSE_NORMAL = 1000
CLOSE_POLICY_VIOLATION = 1008
CLOSE_INTERNAL_ERROR = 1011
CLOSE_TRY_AGAIN_LATER = 1013

_DISCONNECTED = "disconnected"
_ENDED = "ended"


class LiveWebSocketHandler:
    """Connects WebSocket clients to the sessions of one room.

    Args:
        room: The room to serve.
        max_queue: Events a client may fall behind before it is dropped.
        max_message_chars: Longest accepted ``text.input`` content.
        transcript_replay: Events of the transcript sent in ``session.ready``.
        allow_shared_sessions: Let users other than the owner join an active
            session by id. Off by default.
        end_session_on_disconnect: End the session when its last connection
            closes. By default the session stays active so the user can
            reconnect; the user only leaves it.
        drain_timeout: Seconds to keep sending queued events after the
            session ended.
    """

    def __init__(
        self,
        room: "LiveChatRoom",
        max_queue: int = 1000,
        max_message_chars: int = 16_000,
        transcript_replay: int = 200,
        allow_shared_sessions: bool = False,
        end_session_on_disconnect: bool = False,
        drain_timeout: float = 5.0,
    ):
        self.room = room
        self.max_queue = max_queue
        self.max_message_chars = max_message_chars
        self.transcript_replay = transcript_replay
        self.allow_shared_sessions = allow_shared_sessions
        self.end_session_on_disconnect = end_session_on_disconnect
        self.drain_timeout = drain_timeout
        self._connections: Dict[Tuple[str, str], int] = {}
        # background tasks (turns keep running after their connection
        # closes); references are held so they are not garbage collected
        self._tasks: Set[asyncio.Task] = set()

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------
    async def serve(
        self,
        conn: WebSocketConnection,
        user: Union[str, Participant],
        session_id: Optional[str] = None,
        agents: Optional[Iterable[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional["LiveSession"]:
        """Run one connection until the client leaves or the session ends."""
        if isinstance(user, str):
            user = HumanParticipant(user)
        try:
            session = await self.open_session(user, session_id, agents, metadata)
        except PermissionError as e:
            await self._reject(conn, str(e), CLOSE_POLICY_VIOLATION)
            return None
        except (ValueError, RuntimeError) as e:
            await self._reject(conn, str(e), CLOSE_INTERNAL_ERROR)
            return None

        key = (session.session_id, user.participant_id)
        self._connections[key] = self._connections.get(key, 0) + 1
        loop = asyncio.get_running_loop()
        subscription = session.subscribe(
            max_queue=self.max_queue,
            on_overflow=lambda: self._track(loop.create_task(self._close_slow(conn))),
        )
        lock = asyncio.Lock()
        close_code = CLOSE_NORMAL
        try:
            replay = list(session.transcript)[-self.transcript_replay :]
            await self._send(conn, lock, session_ready(session.to_dict(), replay))
            pump = asyncio.create_task(self._pump(conn, lock, subscription))
            receiver = asyncio.create_task(self._receive(conn, lock, session, user))
            await asyncio.wait({pump, receiver}, return_when=asyncio.FIRST_COMPLETED)
            if receiver.done() and receiver.result() == _ENDED:
                # let the pump deliver the events that closed the session
                await asyncio.wait({pump}, timeout=self.drain_timeout)
            for task in (pump, receiver):
                task.cancel()
            await asyncio.gather(pump, receiver, return_exceptions=True)
            if subscription.overflowed:
                close_code = CLOSE_TRY_AGAIN_LATER
        except ConnectionClosed:
            pass
        finally:
            subscription.close()
            await self._release(session, user, key)
            try:
                await conn.close(
                    code=close_code,
                    reason="client too slow" if close_code != CLOSE_NORMAL else "",
                )
            except Exception:
                logger.debug("Closing connection failed", exc_info=True)
        return session

    async def open_session(
        self,
        user: Participant,
        session_id: Optional[str] = None,
        agents: Optional[Iterable[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "LiveSession":
        """New session, rejoin of an active one, or resume from the store."""
        if session_id is not None and session_id in self.room.sessions:
            session = self.room.get_session(session_id)
            if (
                user.participant_id != session.owner_id
                and not self.allow_shared_sessions
            ):
                raise PermissionError(f"Session {session_id!r} belongs to another user")
            if user.participant_id not in session.participants:
                await session.add_participant(user)
            return session
        return await self.room.create_session(
            user=user,
            agents=list(agents) if agents is not None else None,
            transport_type=TransportType.WEBSOCKET,
            metadata=metadata,
            session_id=session_id,
            resume=session_id is not None,
        )

    # ------------------------------------------------------------------
    # Loops
    # ------------------------------------------------------------------
    async def _pump(self, conn, lock, subscription) -> None:
        async for event in subscription:
            if event.type == LiveEventType.AUDIO_DELTA:
                continue  # binary audio needs an audio transport (WebRTC)
            await self._send(conn, lock, encode_event(event))

    async def _receive(self, conn, lock, session, user) -> str:
        while True:
            try:
                raw = await conn.receive_text()
            except ConnectionClosed:
                return _DISCONNECTED
            if not session.is_active:
                return _ENDED
            try:
                message = parse_client_message(raw, self.max_message_chars)
            except ProtocolError as e:
                await self._error(conn, lock, str(e))
                continue

            if message.type == PING:
                await self._send(conn, lock, encode_control(PONG))
            elif message.type == TEXT_INPUT:
                event = LiveEvent(
                    type=LiveEventType.TEXT_INPUT,
                    session_id=session.session_id,
                    sender_id=user.participant_id,
                    content=message.content,
                    turn_id=message.turn_id,
                    metadata=message.metadata,
                )
                self._track(asyncio.create_task(self._run_turn(conn, lock, event)))
            elif message.type == TURN_CANCEL:
                if not await session.cancel(message.turn_id):
                    await self._error(
                        conn, lock, "No running turn with this id", message.turn_id
                    )
            elif message.type == SESSION_END:
                if session.is_active:
                    await self.room.end_session(session.session_id)
                return _ENDED

    async def _run_turn(self, conn, lock, event: LiveEvent) -> None:
        try:
            await self.room.send(event)
        except (PermissionError, ValueError, RuntimeError) as e:
            await self._error(conn, lock, str(e), event.turn_id)
        except Exception:
            logger.exception("Turn %s failed", event.turn_id)
            await self._error(conn, lock, "Internal error", event.turn_id)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    async def _release(self, session, user, key) -> None:
        remaining = self._connections.get(key, 1) - 1
        if remaining > 0:
            self._connections[key] = remaining
            return
        self._connections.pop(key, None)
        if not session.is_active:
            return
        if self.end_session_on_disconnect:
            await session.end()
        else:
            await session.remove_participant(user.participant_id)

    def _track(self, task: asyncio.Task) -> asyncio.Task:
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    @staticmethod
    async def _close_slow(conn) -> None:
        try:
            await conn.close(code=CLOSE_TRY_AGAIN_LATER, reason="client too slow")
        except Exception:
            logger.debug("Closing slow connection failed", exc_info=True)

    @staticmethod
    async def _send(conn, lock, data: str) -> None:
        async with lock:
            await conn.send_text(data)

    async def _error(self, conn, lock, message: str, turn_id=None) -> None:
        try:
            await self._send(
                conn,
                lock,
                encode_control(PROTOCOL_ERROR, message=message, turn_id=turn_id),
            )
        except ConnectionClosed:
            pass

    @staticmethod
    async def _reject(conn, message: str, code: int) -> None:
        try:
            await conn.send_text(encode_control(PROTOCOL_ERROR, message=message))
            await conn.close(code=code, reason=message[:120])
        except ConnectionClosed:
            pass
