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


def test_unusable_offer_leaves_nothing_behind(peers):
    async def scenario():
        with pytest.raises(Exception):
            await peers.accept_offer("d", "v=0\r\nm=nonsense\r\n")
        assert peers._sessions == {}

    asyncio.run(scenario())
