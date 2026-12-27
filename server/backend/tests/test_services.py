"""Chat generation, signaling input handling and text decoding, with fakes for the network parts."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import json
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from app.config import Config
from app.db import Database
from app.llm import Delta, LLMClient, LLMError
from app.http_api import create_app
from app.rag.extract import extract_pages
from app.rag.index import VectorIndex
from app.rag.retriever import Source
from app.services.chat import ChatService
from app.services.documents import DocumentsService
from app.identity import CTX_AUTH, CTX_SDP, b64u_encode, signed_message, verify
from app.text import valid_text
from app.signaling import SignalingError, _check_offer_text, handle_signaling


class FakeSession:
    device_id = "d"
    is_open = True

    def __init__(self):
        self.sent = []

    def notify(self, method, params):
        self.sent.append((method, params))


@pytest.fixture
def db(tmp_path):
    d = Database(tmp_path / "t.db")
    yield d
    d.close()


def client(handler) -> LLMClient:
    llm = LLMClient(dataclasses.replace(Config.from_env(), llm_base_url="http://llm.test/v1", llm_model="m"))
    llm._http = httpx.AsyncClient(base_url="http://llm.test/v1", transport=httpx.MockTransport(handler))
    return llm


async def answer(service: ChatService, **params) -> dict:
    session = FakeSession()
    await service.send(session, {"content": "hi", **params})
    await asyncio.gather(*[task for _, task in service._running.values()])
    return dict(session.sent)["chat.done"]


def test_unreachable_inference_server_is_reported_as_such(db):
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    def silent(request):
        raise httpx.ReadTimeout("")

    done = asyncio.run(answer(ChatService(db, client(refuse), None)))
    assert done["status"] == "error" and "connection refused" in done["error"]
    done = asyncio.run(answer(ChatService(db, client(silent), None)))
    assert "ReadTimeout" in done["error"]


def test_stream_is_still_parsed(db):
    events = [{"choices": [{"delta": {"content": "he"}}]}, {"choices": [{"delta": {"content": "llo"}}]}]
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    done = asyncio.run(answer(ChatService(db, client(lambda r: httpx.Response(200, text=body)), None)))
    assert done["status"] == "done"
    assert db.one("SELECT content FROM messages WHERE role = 'assistant'")["content"] == "hello"


def test_planning_reply_without_a_message_is_an_llm_error():
    llm = client(lambda r: httpx.Response(200, json={"choices": [{"message": None}]}))
    with pytest.raises(LLMError):
        asyncio.run(llm.complete([], model="m"))


def test_sources_are_in_the_history_while_the_answer_is_still_streaming(db):
    seen = []

    class Loop:
        async def run(self, *args):
            return [Source(n=1, document_id="d", filename="a.md", page=None, score=0.9, text="t")], []

    class LLM:
        async def resolve_model(self, model):
            return "m"

        async def stream_chat(self, messages, **kw):
            seen.append(dict(db.one("SELECT * FROM messages WHERE role = 'assistant'")))
            yield Delta(content="x")

    asyncio.run(answer(ChatService(db, LLM(), Loop()), use_rag=True))
    assert seen[0]["status"] == "streaming" and seen[0]["rag_status"] == "ok"
    assert json.loads(seen[0]["sources_json"])[0]["filename"] == "a.md"


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_unusual_characters_in_the_stream_lose_no_text(db, newline):
    parts = ["A ", "x\u2028y \u2029z\u0085 ", "中文", "\ud83d", " end"]
    events = [json.dumps({"choices": [{"delta": {"content": p}}]}, ensure_ascii=p == "\ud83d") for p in parts]
    raw = "".join(f"data: {e}{newline}{newline}" for e in events).encode()

    async def pieces():                                       # cut anywhere, also inside a character
        for i in range(0, len(raw), 7):
            yield raw[i:i + 7]

    done = asyncio.run(answer(ChatService(db, client(lambda r: httpx.Response(200, content=pieces())), None)))
    assert done["status"] == "done"
    row = db.one("SELECT content FROM messages WHERE role = 'assistant'")
    assert row["content"] == "A x\u2028y \u2029z\u0085 中文\ufffd end"


def test_history_names_the_client_id_of_a_message(db):
    async def scenario():
        service = ChatService(db, client(lambda r: httpx.Response(200, text="data: [DONE]\n\n")), None)
        sent = await service.send(FakeSession(), {"content": "hi", "client_id": "c1"})
        await asyncio.gather(*[task for _, task in service._running.values()])
        return await service.get_conversation(FakeSession(), {"id": sent["conversation_id"]})

    assert [m["client_id"] for m in asyncio.run(scenario())["messages"]] == ["c1", "c1"]


def test_message_sent_again_is_not_stored_twice(db):
    async def scenario():
        body = "data: [DONE]\n\n"
        service, session = ChatService(db, client(lambda r: httpx.Response(200, text=body)), None), FakeSession()
        first = await service.send(session, {"content": "hi", "client_id": "c1"})
        again = await service.send(session, {"content": "hi", "client_id": "c1"})
        other = await service.send(session, {"content": "hi", "client_id": "c2"})
        await asyncio.gather(*[task for _, task in service._running.values()])
        return first, again, other

    first, again, other = asyncio.run(scenario())
    assert first["duplicate"] is False and again == first | {"duplicate": True}
    assert other["message_id"] != first["message_id"]
    assert db.one("SELECT COUNT(*) AS n FROM messages")["n"] == 4


def test_database_from_before_client_id_is_upgraded(tmp_path):
    path = tmp_path / "old.db"
    old = Database(path)
    old.execute("DROP INDEX idx_messages_client")
    old.execute("ALTER TABLE messages DROP COLUMN client_id")
    old.close()
    upgraded = Database(path)
    assert upgraded.all("SELECT client_id FROM messages") == []
    upgraded.close()


def test_conversations_are_paged(db):
    for i in range(5):
        db.execute("INSERT INTO conversations VALUES (?, ?, ?, ?)", (f"c{i}", f"t{i}", i, i))
    service = ChatService(db, None, None)

    def page(**params):
        return [c["id"] for c in asyncio.run(service.list_conversations(FakeSession(), params))["conversations"]]

    assert page(limit=2) == ["c4", "c3"] and page(limit=2, before=3) == ["c2", "c1"]
    assert page(limit=-1) == ["c4"]


class FakeSocket:
    """Replays Starlette's behaviour: receive_json raises KeyError on a binary frame."""

    def __init__(self, exc):
        self.exc, self.sent, self.closed = exc, [], None

    async def accept(self): ...

    async def send_json(self, obj):
        self.sent.append(obj)

    async def receive_json(self):
        raise self.exc

    async def close(self, code=1000):
        self.closed = code


class ScriptedSocket(FakeSocket):
    def __init__(self, reply):
        super().__init__(None)
        self.reply = reply

    async def receive_json(self):
        return self.reply(self.sent)


def test_a_signed_offer_cannot_be_replayed(db):
    key = ec.generate_private_key(ec.SECP256R1())
    public = key.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
    db.execute("INSERT INTO devices (id, name, public_key, created_at) VALUES ('d', 'n', ?, 1)", (public,))
    offers = []

    async def accept_offer(device_id, sdp):
        offers.append(sdp)
        return "v=0\r\n"

    def reply(sent):
        def sig(*fields):
            return b64u_encode(key.sign(signed_message(*fields), ec.ECDSA(hashes.SHA256())))
        nonce = sent[0]["nonce"]
        if len(sent) == 1:
            return {"type": "auth", "device_id": "d", "sig": sig(CTX_AUTH, nonce, "d")}
        return {"type": "offer", "sdp": SDP, "sig": sig(CTX_SDP, nonce, "offer", SDP)}

    ctx = SimpleNamespace(db=db, cfg=dataclasses.replace(Config.from_env(), turn_host=""),
                          peers=SimpleNamespace(accept_offer=accept_offer),
                          identity=SimpleNamespace(sign=lambda message: b"s"))
    ws = ScriptedSocket(reply)
    asyncio.run(handle_signaling(ws, ctx))
    assert [m["type"] for m in ws.sent] == ["challenge", "auth_ok", "answer", "error"]
    assert offers == [SDP]


def test_pairing_request_is_limited_and_validated():
    async def scenario():
        transport = httpx.ASGITransport(app=create_app(Config.from_env()))
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as http:
            read = 0

            async def endless():
                nonlocal read
                while True:
                    read += 1024
                    yield b"x" * 1024

            big = await asyncio.wait_for(http.post("/api/pair", content=endless()), 10)
            bad = [await http.post("/api/pair", content=c) for c in (b"", b"{", b"[]", b'{"token": 1}')]
            return big.status_code, read, [r.status_code for r in bad], bad[0].json()["error"]

    status, read, bad, code = asyncio.run(scenario())
    assert status == 413 and read < 20_000
    assert bad == [400] * 4 and code == "bad_request"


def test_answer_cut_off_by_a_restart_is_not_shown_as_cancelled(db):
    async def scenario(stop):
        started = asyncio.Event()

        class Stuck:
            async def resolve_model(self, model):
                started.set()
                await asyncio.sleep(60)

        service, session = ChatService(db, Stuck(), None), FakeSession()
        sent = await service.send(session, {"content": "hi"})
        await started.wait()
        await (service.shutdown() if stop else service.cancel(session, {"message_id": sent["message_id"]}))
        await asyncio.gather(*[task for _, task in service._running.values()])
        row = db.one("SELECT status, error FROM messages WHERE id = ?", (sent["message_id"],))
        return row["status"], row["error"]

    assert asyncio.run(scenario(stop=True)) == ("interrupted", "server restarted")
    assert asyncio.run(scenario(stop=False)) == ("cancelled", None)


class FakeEmbedder:
    signature = "m"

    def embed_documents(self, texts):
        return np.eye(len(texts), 8, dtype=np.float32)

    def stop(self): ...


def documents(tmp_path, db, index=None):
    cfg = dataclasses.replace(Config.from_env(), data_dir=tmp_path)
    service = DocumentsService(cfg, db, FakeEmbedder(), index or VectorIndex(cfg.index_path, "m"))
    service.recover()
    return service


async def add_text(service, text: str) -> str:
    data = text.encode()
    up = await service.upload_begin(None, {"filename": "a.txt", "size": len(data),
                                           "sha256": hashlib.sha256(data).hexdigest()})
    await service.upload_chunk(None, {"upload_id": up["upload_id"], "seq": 0, "data": base64.b64encode(data).decode()})
    done = await service.upload_finish(None, {"upload_id": up["upload_id"]})
    await asyncio.gather(*service._tasks)
    return done["document_id"]


def test_interrupted_deletion_is_finished_on_the_next_start(tmp_path, db):
    async def scenario():
        service = documents(tmp_path, db)
        keep, drop = await add_text(service, "kept text"), await add_text(service, "dropped text")
        assert service.index.size == 2

        def crash(ids):
            raise RuntimeError("stopped here")

        service.index.remove = crash
        with pytest.raises(RuntimeError):
            await service.delete_document(None, {"id": drop})
        listed = (await service.list_documents(None, {}))["documents"]
        assert [d["id"] for d in listed] == [keep]               # never listed without its vectors

        restarted = documents(tmp_path, db)
        kept = [r["id"] for r in db.all("SELECT id FROM chunks WHERE document_id = ?", (keep,))]
        assert restarted.index.ids() == kept
        assert VectorIndex(restarted.index.path, "m").ids() == kept      # on disk as well

    asyncio.run(scenario())


def test_broken_surrogates_from_a_pdf_can_be_stored(db):
    text = valid_text("a\ud835b \ud83d\ude00 中文")
    assert text == "a\ufffdb 😀 中文"
    text.encode("utf-8")


def test_malformed_frame_gets_an_error_instead_of_a_crash():
    for exc in (KeyError("text"), json.JSONDecodeError("bad", "", 0)):
        ws = FakeSocket(exc)
        asyncio.run(handle_signaling(ws, None))
        assert ws.sent[-1]["code"] == "bad_request" and ws.closed == 4400


SDP = "v=0\r\no=- 1 2 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\nm=application 9 UDP/DTLS/SCTP webrtc-datachannel\r\na=mid:0\r\n"


def test_signature_cannot_be_moved_to_an_sdp_from_the_relay():
    # The relay gives the phone the nonce N + "\\noffer\\n" + <its SDP>; an old app signs it as is.
    key = ec.generate_private_key(ec.SECP256R1())
    public = key.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
    signed_by_phone = "\n".join((CTX_SDP, "N\noffer\n" + SDP, "offer", SDP)).encode()
    signature = key.sign(signed_by_phone, ec.ECDSA(hashes.SHA256()))
    forged = SDP + "\noffer\n" + SDP
    assert verify(public, signed_message(CTX_SDP, "N", "offer", forged), signature)      # the signature does fit
    with pytest.raises(SignalingError):
        _check_offer_text(forged)                                                         # so the text must not


def test_only_a_single_plain_sdp_is_accepted():
    assert _check_offer_text(SDP) == SDP
    for bad in (None, 5, "", "x" * 70_000, SDP + SDP, SDP + "offer\n", SDP + "\n", SDP + "m=audio 9 UDP x\r\n"):
        with pytest.raises(SignalingError):
            _check_offer_text(bad)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "big5"])
def test_short_text_files_are_decoded_correctly(tmp_path, encoding):
    for text in ("會議紀錄", "採購清單", "第三代行動通訊", "今天的會議改到下午三點"):
        path = tmp_path / "a.txt"
        path.write_bytes(text.encode(encoding))
        assert extract_pages(path)[0].text == text
