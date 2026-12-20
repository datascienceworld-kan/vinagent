import asyncio
import json

import pytest

from vinagent.adapters import ChatAgent
from vinagent.live import (
    HumanParticipant,
    InMemoryConversationStore,
    LiveChatRoom,
    LiveEvent,
    LiveEventType,
    SessionStatus,
)
from vinagent.live.transports import ConnectionClosed, LiveWebSocketHandler

from fakes import FakeAgent


class FakeConnection:
    """In-memory WebSocket: the test plays the client."""

    def __init__(self, block_sends: bool = False):
        self.incoming: asyncio.Queue = asyncio.Queue()
        self.sent = []
        self.close_calls = []
        self._closed = asyncio.Event()
        self._unblocked = asyncio.Event()
        if not block_sends:
            self._unblocked.set()

    # server side -------------------------------------------------------
    async def send_text(self, data):
        if self._closed.is_set():
            raise ConnectionClosed()
        if not self._unblocked.is_set():
            waiter = asyncio.ensure_future(self._unblocked.wait())
            closer = asyncio.ensure_future(self._closed.wait())
            await asyncio.wait({waiter, closer}, return_when=asyncio.FIRST_COMPLETED)
            waiter.cancel()
            closer.cancel()
            if self._closed.is_set():
                raise ConnectionClosed()
        self.sent.append(json.loads(data))

    async def receive_text(self):
        item = await self.incoming.get()
        if item is None:
            self.incoming.put_nowait(None)
            raise ConnectionClosed()
        return item

    async def close(self, code=1000, reason=""):
        self.close_calls.append((code, reason))
        self._closed.set()
        self.incoming.put_nowait(None)

    # client side -------------------------------------------------------
    def send(self, **message):
        self.incoming.put_nowait(json.dumps(message))

    def send_raw(self, raw):
        self.incoming.put_nowait(raw)

    def disconnect(self):
        self.incoming.put_nowait(None)

    @property
    def close_code(self):
        return self.close_calls[0][0] if self.close_calls else None

    def of_type(self, msg_type):
        return [m for m in self.sent if m["type"] == msg_type]

    async def wait_for(self, predicate, timeout=1.0):
        async def poll():
            while True:
                for message in self.sent:
                    if predicate(message):
                        return message
                await asyncio.sleep(0.005)

        return await asyncio.wait_for(poll(), timeout)

    async def wait_type(self, msg_type, timeout=1.0):
        return await self.wait_for(lambda m: m["type"] == msg_type, timeout)


def start(handler, conn, user="alice", **kwargs):
    return asyncio.create_task(handler.serve(conn, user, **kwargs))


@pytest.fixture
def room():
    room = LiveChatRoom(name="Support", store=InMemoryConversationStore())
    room.register(ChatAgent(FakeAgent(), participant_id="chat"))
    return room


# ---------------------------------------------------------------------------
# Basic conversation
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_new_session_conversation_ping_and_disconnect(room):
    handler = LiveWebSocketHandler(room)
    conn = FakeConnection()
    serving = start(handler, conn)

    ready = await conn.wait_type("session.ready")
    session_id = ready["session"]["session_id"]
    assert ready["session"]["transport_type"] == "websocket"
    assert ready["session"]["owner_id"] == "alice"

    conn.send(type="text.input", content="hello", turn_id="t1")
    done = await conn.wait_type("text.done")
    assert done["content"] == "echo:hello" and done["turn_id"] == "t1"
    echo = conn.of_type("text.input")[0]
    assert echo["sender_id"] == "alice" and echo["content"] == "hello"
    assert len(conn.of_type("text.delta")) == len("echo:hello")

    conn.send(type="ping")
    await conn.wait_type("pong")
    conn.send_raw("{broken")
    error = await conn.wait_type("protocol.error")
    assert "JSON" in error["message"]

    conn.disconnect()
    session = await asyncio.wait_for(serving, 1)
    assert session.session_id == session_id
    assert session.status == SessionStatus.ACTIVE  # kept for reconnection
    assert "alice" not in session.participants
    assert conn.close_code == 1000


@pytest.mark.asyncio
async def test_too_long_message_and_no_agent_error(room):
    room.unregister("chat")
    handler = LiveWebSocketHandler(room, max_message_chars=10)
    conn = FakeConnection()
    serving = start(handler, conn, agents=[])
    await conn.wait_type("session.ready")

    conn.send(type="text.input", content="x" * 11)
    assert "longer" in (await conn.wait_type("protocol.error"))["message"]

    conn.send(type="text.input", content="hi")
    error_event = await conn.wait_type("error")
    assert "No agent" in error_event["content"]
    conn.disconnect()
    await asyncio.wait_for(serving, 1)


# ---------------------------------------------------------------------------
# Rejoin and resume
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_reconnect_to_active_session_replays_transcript(room):
    handler = LiveWebSocketHandler(room)
    first = FakeConnection()
    serving = start(handler, first)
    session_id = (await first.wait_type("session.ready"))["session"]["session_id"]
    first.send(type="text.input", content="before")
    await first.wait_type("text.done")
    first.disconnect()
    await asyncio.wait_for(serving, 1)

    second = FakeConnection()
    serving = start(handler, second, session_id=session_id)
    ready = await second.wait_type("session.ready")
    replay = [(m["type"], m["content"]) for m in ready["transcript"]]
    assert ("text.input", "before") in replay and ("text.done", "echo:before") in replay
    assert ("text.delta", "e") not in replay

    second.send(type="text.input", content="after")
    await second.wait_for(lambda m: m.get("content") == "echo:after")
    session = room.get_session(session_id)
    assert [m.content for m in session.history.get_history()] == [
        "before",
        "echo:before",
        "after",
        "echo:after",
    ]
    second.disconnect()
    await asyncio.wait_for(serving, 1)


@pytest.mark.asyncio
async def test_other_user_cannot_join_active_session(room):
    handler = LiveWebSocketHandler(room)
    owner = FakeConnection()
    serving = start(handler, owner)
    session_id = (await owner.wait_type("session.ready"))["session"]["session_id"]

    intruder = FakeConnection()
    result = await asyncio.wait_for(
        handler.serve(intruder, "mallory", session_id=session_id), 1
    )
    assert result is None
    assert intruder.close_code == 1008
    assert "another user" in intruder.of_type("protocol.error")[0]["message"]

    shared = LiveWebSocketHandler(room, allow_shared_sessions=True)
    guest = FakeConnection()
    guest_serving = start(shared, guest, user="bob", session_id=session_id)
    await guest.wait_type("session.ready")
    assert "bob" in room.get_session(session_id).participants
    guest.disconnect()
    owner.disconnect()
    await asyncio.wait_for(asyncio.gather(serving, guest_serving), 1)


@pytest.mark.asyncio
async def test_resume_ended_session_from_store(room):
    handler = LiveWebSocketHandler(room)
    conn = FakeConnection()
    serving = start(handler, conn, session_id="conv-9")
    await conn.wait_type("session.ready")
    conn.send(type="text.input", content="remember me")
    await conn.wait_type("text.done")
    conn.send(type="session.end")
    await asyncio.wait_for(serving, 1)
    assert "conv-9" not in room.sessions

    again = FakeConnection()
    serving = start(handler, again, session_id="conv-9")
    ready = await again.wait_type("session.ready")
    assert any(m.get("content") == "echo:remember me" for m in ready["transcript"])
    session = room.get_session("conv-9")
    assert session.resumed
    assert [m.content for m in session.history.get_history()] == [
        "remember me",
        "echo:remember me",
    ]
    again.disconnect()
    await asyncio.wait_for(serving, 1)

    stranger = FakeConnection()
    await room.end_session("conv-9")
    assert await handler.serve(stranger, "mallory", session_id="conv-9") is None
    assert stranger.close_code == 1008


# ---------------------------------------------------------------------------
# Turn control and session end
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_cancel_running_turn():
    gate = asyncio.Event()
    room = LiveChatRoom(name="Slow")
    room.register(ChatAgent(FakeAgent(block_event=gate), participant_id="slow"))
    handler = LiveWebSocketHandler(room)
    conn = FakeConnection()
    serving = start(handler, conn)
    await conn.wait_type("session.ready")

    conn.send(type="text.input", content="long task", turn_id="t1")
    await conn.wait_type("text.input")
    conn.send(type="turn.cancel", turn_id="t1")
    cancelled = await conn.wait_type("turn.cancelled")
    assert cancelled["turn_id"] == "t1"

    conn.send(type="turn.cancel", turn_id="nope")
    assert (await conn.wait_type("protocol.error"))["turn_id"] == "nope"
    conn.disconnect()
    await asyncio.wait_for(serving, 1)


@pytest.mark.asyncio
async def test_session_end_message_closes_everything(room):
    handler = LiveWebSocketHandler(room)
    conn = FakeConnection()
    serving = start(handler, conn)
    await conn.wait_type("session.ready")

    conn.send(type="session.end")
    session = await asyncio.wait_for(serving, 1)

    assert conn.sent[-1]["type"] == "session.ended"
    assert session.status == SessionStatus.ENDED
    assert room.sessions == {}
    assert conn.close_code == 1000


@pytest.mark.asyncio
async def test_session_ended_elsewhere_closes_connection(room):
    handler = LiveWebSocketHandler(room)
    conn = FakeConnection()
    serving = start(handler, conn)
    session_id = (await conn.wait_type("session.ready"))["session"]["session_id"]

    await room.end_session(session_id)
    await asyncio.wait_for(serving, 1)
    assert conn.of_type("session.ended")
    assert conn.close_code == 1000


@pytest.mark.asyncio
async def test_two_connections_same_user(room):
    handler = LiveWebSocketHandler(room)
    tab1 = FakeConnection()
    serving1 = start(handler, tab1)
    session_id = (await tab1.wait_type("session.ready"))["session"]["session_id"]
    tab2 = FakeConnection()
    serving2 = start(handler, tab2, session_id=session_id)
    await tab2.wait_type("session.ready")

    tab1.send(type="text.input", content="from tab1")
    await tab2.wait_for(lambda m: m.get("content") == "echo:from tab1")

    tab1.disconnect()
    await asyncio.wait_for(serving1, 1)
    session = room.get_session(session_id)
    assert "alice" in session.participants  # tab2 still connected
    tab2.disconnect()
    await asyncio.wait_for(serving2, 1)
    assert "alice" not in session.participants


@pytest.mark.asyncio
async def test_end_session_on_disconnect(room):
    handler = LiveWebSocketHandler(room, end_session_on_disconnect=True)
    conn = FakeConnection()
    serving = start(handler, conn)
    await conn.wait_type("session.ready")
    conn.disconnect()
    session = await asyncio.wait_for(serving, 1)
    assert session.status == SessionStatus.ENDED


# ---------------------------------------------------------------------------
# Backpressure
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_slow_client_is_disconnected(room):
    handler = LiveWebSocketHandler(room, max_queue=3)
    conn = FakeConnection(block_sends=True)  # client never reads
    serving = start(handler, conn)
    await asyncio.sleep(0.02)  # session.ready is stuck in send
    session = next(iter(room.sessions.values()))

    alice_event_sender = session.participants["alice"]
    await room.send(
        LiveEvent(
            LiveEventType.TEXT_INPUT,
            session.session_id,
            alice_event_sender.participant_id,
            "produce many deltas",
        )
    )
    await asyncio.wait_for(serving, 1)
    assert conn.close_code == 1013
    assert session.dispatcher.subscriber_count == 0


# ---------------------------------------------------------------------------
# FastAPI integration (real ASGI WebSocket)
# ---------------------------------------------------------------------------
fastapi = pytest.importorskip("fastapi")


def _app(room, **router_kwargs):
    from fastapi import FastAPI

    from vinagent.live.transports.fastapi import create_live_router

    app = FastAPI()
    app.include_router(create_live_router(room, **router_kwargs))
    return app


def _receive_until(ws, msg_type):
    received = []
    while True:
        message = ws.receive_json()
        received.append(message)
        if message["type"] == msg_type:
            return received


def test_fastapi_websocket_end_to_end():
    from fastapi.testclient import TestClient

    room = LiveChatRoom(name="Web")
    room.register(ChatAgent(FakeAgent(), participant_id="chat"))
    client = TestClient(_app(room, allow_query_user_id=True))

    with client.websocket_connect("/live/ws?user_id=alice") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "session.ready"
        assert ready["session"]["owner_id"] == "alice"
        ws.send_json({"type": "text.input", "content": "hi there"})
        messages = _receive_until(ws, "text.done")
        assert messages[-1]["content"] == "echo:hi there"
        ws.send_json({"type": "session.end"})
        assert _receive_until(ws, "session.ended")[-1]["type"] == "session.ended"


def test_fastapi_authentication():
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    room = LiveChatRoom(name="Web")
    room.register(ChatAgent(FakeAgent(), participant_id="chat"))

    async def authenticate(websocket):
        token = websocket.headers.get("authorization")
        return {"Bearer good": "alice"}.get(token)

    client = TestClient(_app(room, authenticate=authenticate))
    with pytest.raises(WebSocketDisconnect) as refused:
        with client.websocket_connect(
            "/live/ws", headers={"authorization": "Bearer bad"}
        ):
            pass
    assert refused.value.code == 1008

    with client.websocket_connect(
        "/live/ws", headers={"authorization": "Bearer good"}
    ) as ws:
        assert ws.receive_json()["session"]["owner_id"] == "alice"

    # without authenticate or allow_query_user_id, user_id is ignored
    anon = TestClient(_app(room))
    with anon.websocket_connect("/live/ws?user_id=alice") as ws:
        assert ws.receive_json()["session"]["owner_id"].startswith("guest-")


# ---------------------------------------------------------------------------
# websockets library over a real localhost socket
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_websockets_library_over_network():
    pytest.importorskip("websockets")
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve

    from vinagent.live.transports import WebsocketsConnection

    room = LiveChatRoom(name="Net")
    room.register(ChatAgent(FakeAgent(), participant_id="chat"))
    handler = LiveWebSocketHandler(room)

    async def on_connect(websocket):
        await handler.serve(WebsocketsConnection(websocket), "alice")

    async with serve(on_connect, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        async with connect(f"ws://127.0.0.1:{port}") as client:
            ready = json.loads(await client.recv())
            assert ready["type"] == "session.ready"
            await client.send(json.dumps({"type": "text.input", "content": "net"}))
            while True:
                message = json.loads(await client.recv())
                if message["type"] == "text.done":
                    break
            assert message["content"] == "echo:net"
            await client.send(json.dumps({"type": "session.end"}))
            while json.loads(await client.recv())["type"] != "session.ended":
                pass
    assert room.sessions == {}
