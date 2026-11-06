"""#4271 part 2: socket.sendall's timeout bounds the whole write, so STRATA_STREAM_WRITE_TIMEOUT_S cut a slow client
that still reads.  The SSE stream writes through ProgressWriter: only a write that makes no progress for the limit fails.
(The stalled-client case of part 1, c08fd2ec, is in serve/test_serve_robustness.py.)"""
import http.client
import json
import os
import socket
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import serve.server as server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve


class StreamWriteLimit(unittest.TestCase):
    def test_a_silent_prompt_read_is_not_a_stuck_write(self):
        """A long prefill sends nothing for longer than the limit: the limit is on a write that makes no progress, an
        idle stream is never cut (Genesis: 25 s and more without output before the first token)."""
        class SlowStart(MockEngine):
            def generate(self, *a, **k):
                time.sleep(1.5)                          # the prompt being read: no token, no write
                yield from super().generate(*a, **k)
        tok = ByteTokenizer()
        svc = Service(SlowStart(tok, "</think>\n\nEs ist 08:01."), tok,
                      ChatTemplate(Path(server.__file__).parent / "chat_template.jinja"))
        httpd = serve(svc, port=0)
        try:
            with mock.patch.object(server, "STREAM_WRITE_TIMEOUT_S", 0.3):
                c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=30)
                c.request("POST", "/v1/chat/completions", json.dumps(
                    {"messages": [{"role": "user", "content": "Wie spät ist es?"}], "stream": True,
                     "stream_options": {"include_usage": True}}), {"Content-Type": "application/json"})
                raw = c.getresponse().read().decode()
            text = "".join(json.loads(b[6:])["choices"][0]["delta"].get("content") or ""
                           for b in raw.split("\n\n") if b.startswith("data: {") and json.loads(b[6:])["choices"])
            self.assertEqual(text, "Es ist 08:01.")
            self.assertTrue(raw.rstrip().endswith("data: [DONE]"), raw[-200:])
            self.assertIn('"cached_tokens"', raw)
        finally:
            httpd.shutdown()
            httpd.server_close()

    @unittest.skipIf("STRATA_STREAM_WRITE_TIMEOUT_S" in os.environ, "the environment sets the limit")
    def test_the_default_is_60_seconds(self):
        self.assertEqual(server.STREAM_WRITE_TIMEOUT_S, 60.0)


class ProgressWriterLimit(unittest.TestCase):
    """socket.sendall's timeout bounds the whole write, so a large event to a slow client that keeps reading ended as a
    timeout; ProgressWriter (the SSE stream's wfile under the limit) fails only when no piece goes out for that long."""

    def pair(self):
        a, b = socket.socketpair()
        a.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        b.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        a.settimeout(0.3)
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        return a, b

    def test_a_slow_client_that_keeps_reading_gets_a_large_event_whole(self):
        a, b = self.pair()
        got, stop = bytearray(), threading.Event()

        def read():
            while not stop.is_set():
                try:
                    piece = b.recv(1024)
                except OSError:
                    return
                if not piece:
                    return
                got.extend(piece)
                time.sleep(0.02)                         # about 50 KB/s: alive, but slower than the write
        t = threading.Thread(target=read, daemon=True)
        t.start()
        data = bytes(range(256)) * 400                   # 100 KB in one write: about 2 s, far over the 0.3 s limit
        t0 = time.monotonic()
        self.assertEqual(server.ProgressWriter(a).write(data), len(data))
        self.assertGreater(time.monotonic() - t0, 0.3)
        end = time.monotonic() + 5
        while len(got) < len(data) and time.monotonic() < end:
            time.sleep(0.01)
        stop.set()
        self.assertEqual(bytes(got), data)

    def test_a_client_that_reads_nothing_still_times_out(self):
        a, _b = self.pair()
        t0 = time.monotonic()
        with self.assertRaises(OSError):                 # TimeoutError: the stream loops' disconnect
            server.ProgressWriter(a).write(b"x" * (4 << 20))
        self.assertLess(time.monotonic() - t0, 5)


if __name__ == "__main__":
    unittest.main()
