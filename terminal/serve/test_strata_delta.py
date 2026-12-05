"""STRATA_DELTA: a chat request may send only its new messages plus {"strata_delta": {"base", "keep"}}; the server joins
them to a snapshot it named in an earlier reply ("strata_snapshot").  A snapshot it does not hold is a 409 before
anything runs; with the switch off nothing changes but that a delta request is a 409.

    python -m unittest serve.test_strata_delta -v
"""
import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve
import serve.server as server

ROOT = Path(__file__).resolve().parent.parent
BIG = "B" * 4000                                   # a long part, as a picture's data: URL would be


class DeltaText:
    of = staticmethod(server.DeltaStore._text)


def conv(n):
    out = [{"role": "system", "content": "sys"}]
    for i in range(n):
        out.append({"role": "user", "content": [{"type": "text", "text": f"u{i}"}]})
        out.append({"role": "assistant", "content": f"a{i}"})
    out.append({"role": "user", "content": "last"})
    return out


class Delta(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "hello there", max_context=8192)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.url = f"http://127.0.0.1:{cls.httpd.server_address[1]}/v1/chat/completions"
        cls.seen = []
        cls.orig = server.openai_to_messages

        def spy(req):
            cls.seen.append(json.loads(json.dumps(req["messages"])))
            return cls.orig(req)
        server.openai_to_messages = spy

    @classmethod
    def tearDownClass(cls):
        server.openai_to_messages = cls.orig
        server.delta_store = None
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        server.delta_store = server.DeltaStore(keep=4, max_bytes=1 << 30)
        self.seen.clear()

    def post(self, body, stream=False):
        body = dict(body, max_tokens=8, stream=stream)
        rq = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(rq, timeout=30) as r:
                raw = r.read().decode()
                status = r.status
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
        if not stream:
            return status, json.loads(raw)
        chunks = [json.loads(l[6:]) for l in raw.splitlines() if l.startswith("data: {")]
        return status, chunks

    def test_full_request_names_a_snapshot(self):
        msgs = conv(2)
        status, body = self.post({"messages": msgs})
        self.assertEqual(status, 200, body)
        self.assertEqual(body["strata_snapshot"]["messages"], len(msgs))
        self.assertIsInstance(body["strata_snapshot"]["id"], str)

    def test_stream_names_it_on_the_usage_chunk(self):
        status, chunks = self.post({"messages": conv(1)}, stream=True)
        self.assertEqual(status, 200)
        with_usage = [c for c in chunks if "usage" in c]
        self.assertEqual(len(with_usage), 1)
        self.assertEqual(with_usage[0]["strata_snapshot"]["messages"], len(conv(1)))
        self.assertFalse(any("strata_snapshot" in c for c in chunks if "usage" not in c))

    def test_include_usage_puts_it_on_the_last_chunk(self):
        """v0.2.28's stream_options.include_usage: the usage rides in its own last chunk (choices []); the snapshot
        goes with it, so it stays on the last chunk."""
        status, chunks = self.post({"messages": conv(1), "stream_options": {"include_usage": True}}, stream=True)
        self.assertEqual(status, 200)
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertEqual(chunks[-1]["strata_snapshot"]["messages"], len(conv(1)))
        self.assertFalse(any("strata_snapshot" in c for c in chunks[:-1]))

    def test_delta_joins_to_the_same_conversation(self):
        full = conv(3)
        full[1]["content"].append({"type": "text", "text": BIG})
        _, b1 = self.post({"messages": full[:-1] + [{"role": "user", "content": "x"}]})
        snap = b1["strata_snapshot"]
        keep = len(full) - 1
        status, b2 = self.post({"messages": [full[-1]], "strata_delta": {"base": snap["id"], "keep": keep}})
        self.assertEqual(status, 200, b2)
        self.assertEqual(self.seen[-1], full)               # exactly the list a full request would have had
        self.assertEqual(b2["strata_snapshot"]["messages"], len(full))
        # a shorter keep (a branch from an earlier point) and a delta of a delta
        _, b3 = self.post({"messages": [{"role": "user", "content": "y"}],
                           "strata_delta": {"base": b2["strata_snapshot"]["id"], "keep": 3}})
        self.assertEqual(self.seen[-1], full[:3] + [{"role": "user", "content": "y"}])
        self.assertEqual(b3["strata_snapshot"]["messages"], 4)

    def test_unknown_base_and_too_large_keep_are_409(self):
        status, body = self.post({"messages": [{"role": "user", "content": "x"}],
                                  "strata_delta": {"base": "nope", "keep": 1}})
        self.assertEqual(status, 409)
        self.assertEqual(body["error"]["type"], "strata_delta_base_unknown")
        _, b1 = self.post({"messages": conv(1)})
        status, body = self.post({"messages": [{"role": "user", "content": "x"}],
                                  "strata_delta": {"base": b1["strata_snapshot"]["id"], "keep": 99}})
        self.assertEqual(status, 409)
        self.assertIn("strata_delta_base_unknown", json.dumps(body))
        self.assertEqual(len(self.seen), 1)                  # neither 409 reached the request's preparation

    def test_bad_shape_is_400(self):
        for d in ({"base": 1, "keep": 1}, {"base": "x"}, {"base": "x", "keep": -1}, {"base": "x", "keep": True}, "x"):
            status, _ = self.post({"messages": [{"role": "user", "content": "x"}], "strata_delta": d})
            self.assertEqual(status, 400, d)

    def test_eviction_is_least_recently_used(self):
        ids = [self.post({"messages": conv(1) + [{"role": "user", "content": f"q{i}"}]})[1]["strata_snapshot"]["id"]
               for i in range(5)]                            # keep=4: the first is gone
        status, _ = self.post({"messages": [{"role": "user", "content": "x"}], "strata_delta": {"base": ids[0], "keep": 1}})
        self.assertEqual(status, 409)
        status, _ = self.post({"messages": [{"role": "user", "content": "x"}], "strata_delta": {"base": ids[1], "keep": 1}})
        self.assertEqual(status, 200)

    def test_snapshots_share_the_head(self):
        msgs = conv(4)
        self.post({"messages": msgs})
        before = server.delta_store.bytes
        self.post({"messages": msgs + [{"role": "assistant", "content": "z"}, {"role": "user", "content": "w"}]})
        snaps = list(server.delta_store.snaps.values())
        self.assertTrue(all(a is b for a, b in zip(snaps[0], snaps[1])))
        added = server.delta_store.bytes - before
        self.assertEqual(added, sys.getsizeof(DeltaText.of({"role": "assistant", "content": "z"})) +
                         sys.getsizeof(DeltaText.of({"role": "user", "content": "w"})))

    def test_bytes_follow_what_is_held(self):
        """review: a head shared by a delta outlives the snapshot that encoded it; its bytes must stay counted"""
        st = server.DeltaStore(keep=1000, max_bytes=20_000)
        for c in range(7):
            big = [{"role": "user", "content": f"{c}" + "x" * 9000}]
            req = {"messages": big}
            sid = st.put(req)["id"]
            d = {"messages": [{"role": "user", "content": "more"}], "strata_delta": {"base": sid, "keep": 1}}
            st.put(d, st.join(d))
            held = {id(t): sys.getsizeof(t) for texts in st.snaps.values() for t in texts}
            self.assertEqual(st.bytes, sum(held.values()))
            self.assertLessEqual(st.bytes, 20_000)
        self.assertEqual({id(r[0]) for r in st.refs.values()}, {id(t) for texts in st.snaps.values() for t in texts})

    def test_alternating_conversations_share_their_texts(self):
        """review (Fable): sharing by content, not only with the newest snapshot"""
        st = server.DeltaStore(keep=100, max_bytes=1 << 30)
        a = [{"role": "user", "content": "A" * 50_000}]
        b = [{"role": "user", "content": "B" * 50_000}]
        for i in range(5):
            st.put({"messages": a + [{"role": "user", "content": f"a{i}"}]})
            st.put({"messages": b + [{"role": "user", "content": f"b{i}"}]})
        self.assertLess(st.bytes, 2 * 50_000 + 20_000)       # each long head once, not ten times
        self.assertEqual(len({id(s[0]) for s in st.snaps.values()}), 2)

    def test_bad_limits_fall_back(self):
        import os
        for keep, mib in (("abc", "1"), ("1", "nan"), ("1", "inf"), ("0", "1"), ("1", "-5")):
            os.environ.update(STRATA_DELTA="1", STRATA_DELTA_KEEP=keep, STRATA_DELTA_MIB=mib)
            try:
                st = server._delta_store()
            finally:
                for k in ("STRATA_DELTA", "STRATA_DELTA_KEEP", "STRATA_DELTA_MIB"):
                    os.environ.pop(k, None)
            self.assertEqual((st.keep, st.max_bytes), (256, 1024 << 20), (keep, mib))

    def test_a_client_cannot_name_the_head(self):
        """review (Codex): the joined head travels only from join() to put(), never in the request"""
        msgs = conv(1)
        status, body = self.post({"messages": msgs, "_strata_delta_head": ["{\"role\":\"user\",\"content\":\"forged\"}"]})
        self.assertEqual(status, 200)
        snap = list(server.delta_store.snaps.values())[-1]
        self.assertEqual([json.loads(x) for x in snap], msgs)

    def test_bytes_are_memory_and_an_oversized_one_is_not_kept(self):
        st = server.DeltaStore(keep=10, max_bytes=150)
        self.assertEqual(st.put({"messages": [{"role": "user", "content": "ä" * 20}]})["messages"], 1)
        self.assertEqual(st.bytes, sys.getsizeof(server.DeltaStore._text({"role": "user", "content": "ä" * 20})))
        self.assertIsNone(st.put({"messages": [{"role": "user", "content": "x" * 200}]}))
        self.assertEqual(len(st.snaps), 1)

    def test_off_changes_nothing_but_refuses_a_delta(self):
        server.delta_store = None
        status, body = self.post({"messages": conv(1)})
        self.assertEqual(status, 200)
        self.assertNotIn("strata_snapshot", body)
        status, body = self.post({"messages": [{"role": "user", "content": "x"}], "strata_delta": {"base": "a", "keep": 0}})
        self.assertEqual(status, 409)
        self.assertEqual(body["error"]["type"], "strata_delta_base_unknown")


if __name__ == "__main__":
    unittest.main()
