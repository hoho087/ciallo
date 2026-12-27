"""WebRTC peer connections (aiortc), one per paired device.

The phone is the offerer and creates the DataChannel "rpc". The backend answers,
then every DataChannel message is handed to the JSON-RPC dispatcher.

aiortc does not support ICE restart, so a broken connection is never repaired in
place: the phone signals again and this manager replaces the old connection.
"""

from __future__ import annotations

import asyncio
import logging
import time

from aiortc import RTCConfiguration, RTCDataChannel, RTCIceServer, RTCPeerConnection, RTCSessionDescription

from .config import Config
from .db import Database, now_ms
from .rpc import Dispatcher, notification
from .turn_creds import ice_servers_for

log = logging.getLogger(__name__)

RPC_LABEL = "rpc"
WATCH_INTERVAL_SECONDS = 5
CONNECT_SECONDS = 60      # the phone gives up after 20 s
SHUTDOWN_SECONDS = 3


class PeerSession:
    """One device's connection. Implements the rpc.Session protocol."""

    def __init__(self, device_id: str, pc: RTCPeerConnection):
        self.device_id = device_id
        self.pc = pc
        self.channel: RTCDataChannel | None = None
        self.closed = False
        self.created = time.monotonic()
        self._close_lock = asyncio.Lock()

    @property
    def is_open(self) -> bool:
        return not self.closed and self.channel is not None and self.channel.readyState == "open"

    def send(self, text: str) -> None:
        if not self.is_open:
            return
        try:
            self.channel.send(text)
        except ValueError as exc:   # larger than the peer's max-message-size (SDP a=max-message-size)
            log.error("device %s: dropped outgoing message of %d bytes: %s",
                      self.device_id, len(text.encode("utf-8", "replace")), exc)

    def notify(self, method: str, params: dict) -> None:
        self.send(notification(method, params))

    async def close(self) -> None:
        self.closed = True
        async with self._close_lock:
            await self.pc.close()
            # If candidates were still being gathered, the TURN allocation was added after the line
            # above had closed everything, and aioice would keep renewing it. Closing again is harmless.
            if self.pc.sctp is not None:
                await self.pc.sctp.transport.transport._connection.close()


class PeerManager:
    def __init__(self, cfg: Config, db: Database, dispatcher: Dispatcher):
        self.cfg = cfg
        self.db = db
        self.dispatcher = dispatcher
        self._sessions: dict[str, PeerSession] = {}
        self._tasks: set[asyncio.Task] = set()
        self._watcher: asyncio.Task | None = None

    # ---- lifecycle ----------------------------------------------------------------------

    def start(self) -> None:
        self._watcher = asyncio.create_task(self._watch())

    async def close_all(self) -> None:
        if self._watcher:
            self._watcher.cancel()
        for session in list(self._sessions.values()):
            self._retire(session)
        if self._tasks:                      # connections being closed and requests being answered
            await asyncio.wait(self._tasks, timeout=SHUTDOWN_SECONDS)

    def is_online(self, device_id: str) -> bool:
        session = self._sessions.get(device_id)
        return session is not None and session.is_open

    def disconnect(self, device_id: str) -> None:
        session = self._sessions.get(device_id)
        if session:
            log.info("closing connection of device %s", device_id)
            self._retire(session)

    def _retire(self, session: PeerSession) -> None:
        """Stop serving a connection at once; close it in the background.

        Closing also deletes the TURN allocation, which takes about a minute when the TURN server
        does not answer. Nothing may wait for that, least of all the phone's next connection.
        """
        session.closed = True
        if self._sessions.get(session.device_id) is session:
            del self._sessions[session.device_id]
        self._spawn(session.close())

    # ---- offer/answer -------------------------------------------------------------------

    def _server_ice_servers(self, device_id: str) -> list[RTCIceServer]:
        servers = []
        for s in ice_servers_for(self.cfg, f"server-{device_id[:8]}"):
            is_turn = any(u.startswith("turn") for u in s["urls"])
            if is_turn and not self.cfg.server_use_turn:
                continue
            # aiortc uses only the first STUN and the first TURN URL; prefer TURN over UDP.
            urls = [u for u in s["urls"] if "transport=tcp" not in u] or s["urls"]
            servers.append(RTCIceServer(urls=urls, username=s.get("username"), credential=s.get("credential")))
        return servers

    async def accept_offer(self, device_id: str, offer_sdp: str) -> str:
        """Create a new connection for this device from its offer and return the answer SDP."""
        # An explicit list (even empty) keeps aiortc from falling back to public Google STUN.
        pc = RTCPeerConnection(RTCConfiguration(iceServers=self._server_ice_servers(device_id)))
        session = PeerSession(device_id, pc)
        # A device has at most one live connection. The new one takes the place of the old one with no
        # await in between: a connection missing from the table could not be revoked.
        self.disconnect(device_id)
        self._sessions[device_id] = session

        @pc.on("datachannel")
        def on_datachannel(channel: RTCDataChannel) -> None:
            if channel.label != RPC_LABEL:
                log.warning("device %s opened unexpected channel %r", device_id, channel.label)
                channel.close()
                return
            session.channel = channel
            log.info("device %s: DataChannel open", device_id)

            @channel.on("message")
            def on_message(message) -> None:
                if isinstance(message, str) and not session.closed:
                    self._spawn(self._dispatch(session, message))

        @pc.on("connectionstatechange")
        async def on_state() -> None:
            log.info("device %s: connection %s", device_id, pc.connectionState)
            if pc.connectionState == "connected":
                self._log_selected_pair(device_id, pc)
            if pc.connectionState in ("failed", "closed"):
                self._retire(session)

        try:
            await pc.setRemoteDescription(RTCSessionDescription(sdp=offer_sdp, type="offer"))
            # The offer carries every candidate the phone will send, but does not say so. Without
            # this, ICE waits for more of them forever and an abandoned attempt is never cleaned up.
            await pc.addIceCandidate(None)
            answer = await pc.createAnswer()
            await pc.setLocalDescription(answer)   # aiortc gathers all candidates here (no trickle)
            if session.closed:
                raise ConnectionError("replaced by a newer offer, or revoked")
        except BaseException:
            self._retire(session)
            raise
        self.db.execute("UPDATE devices SET last_seen_at = ? WHERE id = ?", (now_ms(), device_id))
        return pc.localDescription.sdp

    async def _dispatch(self, session: PeerSession, raw: str) -> None:
        response = await self.dispatcher.handle(session, raw)
        if response is not None:
            session.send(response)

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    @staticmethod
    def _log_selected_pair(device_id: str, pc: RTCPeerConnection) -> None:
        """Log which candidate pair ICE nominated: the server-side view of direct vs relay."""
        try:
            # RTCSctpTransport -> RTCDtlsTransport -> RTCIceTransport -> aioice.Connection.
            # Private attributes, used only for this log line.
            conn = pc.sctp.transport.transport._connection
            for pair in conn._nominated.values():
                log.info("device %s: selected pair local=%s(%s) remote=%s(%s)", device_id,
                         pair.local_candidate.type, pair.local_candidate.host,
                         pair.remote_candidate.type, pair.remote_candidate.host)
        except Exception:   # diagnostics must never break the connection
            pass

    # ---- background ---------------------------------------------------------------------

    def _drop_incomplete(self) -> None:
        """If the phone vanishes after answering some ICE checks but before choosing a pair, aioice
        waits for its choice forever."""
        for session in list(self._sessions.values()):
            if session.pc.connectionState != "connected" and time.monotonic() - session.created > CONNECT_SECONDS:
                log.info("device %s: connection was never completed", session.device_id)
                self._retire(session)

    async def _watch(self) -> None:
        """Close connections that were never completed and those of devices revoked from another
        process (the CLI); update last_seen."""
        while True:
            await asyncio.sleep(WATCH_INTERVAL_SECONDS)
            try:
                self._drop_incomplete()
                ids = list(self._sessions)
                if not ids:
                    continue
                placeholders = ",".join("?" * len(ids))
                revoked = self.db.all(
                    f"SELECT id FROM devices WHERE id IN ({placeholders}) AND revoked_at IS NOT NULL", tuple(ids)
                )
                for row in revoked:
                    self.disconnect(row["id"])
                online = [i for i in ids if self.is_online(i)]
                if online:
                    self.db.execute(
                        f"UPDATE devices SET last_seen_at = ? WHERE id IN ({','.join('?' * len(online))})",
                        (now_ms(), *online),
                    )
            except Exception:
                log.exception("peer watcher iteration failed")
