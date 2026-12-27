"""Connections that never complete must not stay behind on the server."""

from __future__ import annotations

import asyncio
import dataclasses

import pytest
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription

from app.config import Config
from app.db import Database
from app.peer import PeerManager
from app.rpc import Dispatcher
from app.signaling import _check_offer_text


@pytest.fixture
def peers(tmp_path):
    db = Database(tmp_path / "t.db")
    yield PeerManager(dataclasses.replace(Config.from_env(), turn_host=""), db, Dispatcher())
    db.close()


@pytest.mark.parametrize("explicit_end", [True, False])
def test_offer_is_treated_as_carrying_every_candidate(peers, explicit_end):
    async def scenario():
        phone = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        channel, opened = phone.createDataChannel("rpc"), asyncio.Event()
        channel.on("open", opened.set)
        await phone.setLocalDescription(await phone.createOffer())
        sdp = phone.localDescription.sdp
        assert "a=end-of-candidates" in sdp
        assert _check_offer_text(sdp) == sdp                  # a real offer passes the signaling check
        if not explicit_end:                                  # what libwebrtc sends
            sdp = sdp.replace("a=end-of-candidates\r\n", "")
        answer = await peers.accept_offer("d", sdp)
        await phone.setRemoteDescription(RTCSessionDescription(answer, "answer"))
        await asyncio.wait_for(opened.wait(), 15)             # still connects
        ice = peers._sessions["d"].pc.sctp.transport.transport._connection
        assert ice._remote_candidates_end is True             # so a failure can be detected
        await peers.close_all()
        await phone.close()

    asyncio.run(scenario())


class Phone:
    """A minimal offerer."""

    async def offer(self) -> str:
        self.pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.channel, self.opened, self.received = self.pc.createDataChannel("rpc"), asyncio.Event(), []
        self.channel.on("open", self.opened.set)
        self.channel.on("message", self.received.append)
        await self.pc.setLocalDescription(await self.pc.createOffer())
        return self.pc.localDescription.sdp

    async def connect(self, peers) -> None:
        answer = await peers.accept_offer("d", await self.offer())
        await self.pc.setRemoteDescription(RTCSessionDescription(answer, "answer"))
        await asyncio.wait_for(self.opened.wait(), 15)


def test_simultaneous_offers_leave_one_connection_and_no_untracked_one(peers):
    async def scenario():
        live, a, b = Phone(), Phone(), Phone()
        await live.connect(peers)
        offers = [await a.offer(), await b.offer()]
        results = await asyncio.gather(*(peers.accept_offer("d", o) for o in offers), return_exceptions=True)
        assert isinstance(results[0], Exception) and isinstance(results[1], str)    # the newest wins
        assert list(peers._sessions) == ["d"]
        await peers.close_all()
        for phone in (live, a, b):
            await phone.pc.close()

    asyncio.run(scenario())


def test_slow_close_of_the_old_connection_does_not_delay_the_next(peers):
    async def scenario():
        first, second = Phone(), Phone()
        await first.connect(peers)
        release = asyncio.Event()
        old = peers._sessions["d"]
        close = old.pc.close

        async def slow_close():                                # what an unreachable TURN server causes
            await release.wait()
            await close()

        old.pc.close = slow_close
        await asyncio.wait_for(second.connect(peers), 15)
        assert peers.is_online("d") and peers._sessions["d"] is not old
        first.channel.send('{"jsonrpc":"2.0","id":1,"method":"nope"}')
        await asyncio.sleep(0.3)
        assert first.received == []                            # already replaced: not served any more
        release.set()
        await peers.close_all()
        await first.pc.close()
        await second.pc.close()

    asyncio.run(scenario())


def test_revocation_while_the_offer_is_processed(peers):
    async def scenario():
        phone = Phone()
        offer = await phone.offer()
        pending = asyncio.create_task(peers.accept_offer("d", offer))
        while not peers._sessions:
            await asyncio.sleep(0)
        session = peers._sessions["d"]
        peers.disconnect("d")
        with pytest.raises(Exception):
            await pending
        await asyncio.gather(*peers._tasks)
        assert peers._sessions == {}
        assert session.pc.sctp is None or session.pc.sctp.transport.transport._connection._protocols == []
        await phone.pc.close()

    asyncio.run(scenario())


def test_connection_that_is_never_completed_is_dropped(peers):
    async def scenario():
        live, lost = Phone(), Phone()
        await live.connect(peers)
        peers._sessions["d"].created -= 1000
        peers._drop_incomplete()
        assert peers.is_online("d")                            # connected: age does not matter
        await peers.accept_offer("d", await lost.offer())      # the answer never reaches the phone
        peers._drop_incomplete()
        assert "d" in peers._sessions                          # still within its time
        peers._sessions["d"].created -= 1000
        peers._drop_incomplete()
        assert peers._sessions == {}
        await peers.close_all()
        await live.pc.close()
        await lost.pc.close()

    asyncio.run(scenario())


def test_unusable_offer_leaves_nothing_behind(peers):
    async def scenario():
        with pytest.raises(Exception):
            await peers.accept_offer("d", "v=0\r\nm=nonsense\r\n")
        assert peers._sessions == {}

    asyncio.run(scenario())
