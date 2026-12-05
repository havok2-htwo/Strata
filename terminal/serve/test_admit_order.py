"""serve/test_admit_order.py - STRATA_ADMIT_SHORT_FIRST: new requests take the control lines short prompts first
(StrataEngine._take_control / _admit_next; no process, no GPU).

    python -m unittest serve.test_admit_order -v
"""
from __future__ import annotations

import sys
import collections
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as server  # noqa: E402
from serve.server import StrataEngine  # noqa: E402


def engine_without_process(n=2):
    """A StrataEngine with the admission state of a started one and no process: alive() is `e.up`."""
    e = StrataEngine("missing-executable", [], lazy=True)
    e.batch = n
    e.slot_busy = [False] * n
    e.slot_claims, e.slot_releasing, e._orphan_seen = set(), set(), {}
    e.slot_cv = threading.Condition()
    e.waiting, e.admitting, e.wait_lens, e.ctl_epoch = 0, 0, [], 0
    e.arrivals = collections.deque(maxlen=64)
    e.ctl = threading.Lock()
    e.gen = 1
    e.up = True
    e.alive = lambda: e.up
    return e


class AdmitOrderTest(unittest.TestCase):
    def setUp(self):
        self.e = engine_without_process(16)
        self.order, self.cancels = [], []
        self.order_lock = threading.Lock()

    def tearDown(self):
        for c in self.cancels:
            c.set()

    def take(self, name, plen, **kw):
        """A request waiting for the control lines; once it has them it notes its name and gives them back."""
        c = threading.Event()
        self.cancels.append(c)

        def go():
            gen = self.e._take_control(c, plen, **kw)
            try:
                while True:
                    next(gen)
            except StopIteration as s:
                if s.value:
                    with self.order_lock:
                        self.order.append(name)
                    time.sleep(0.05)                # its read
                    self.e.ctl.release()
        threading.Thread(target=go, daemon=True).start()

    def until(self, cond, s=5.0):
        end = time.time() + s
        while time.time() < end and not cond():
            time.sleep(0.01)
        self.assertTrue(cond())

    def queue(self, *reqs):
        """While a long read holds the control lines, the requests arrive in this order; then the read ends."""
        self.assertTrue(self.e.ctl.acquire(timeout=1))
        for name, plen in reqs:
            self.take(name, plen, new=True)
            self.until(lambda n=len(self.order) + sum(1 for _ in self.e.wait_lens): self.e.waiting >= 1)
            time.sleep(0.02)                        # (distinct arrival times)
        self.until(lambda: self.e.waiting == len(reqs))
        self.e.ctl.release()
        self.until(lambda: len(self.order) == len(reqs), s=15.0)
        return self.order

    def test_short_first_puts_the_chat_before_the_agent_reads(self):
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192), mock.patch.object(server, "ADMIT_MAX_WAIT_S", 60.0):
            order = self.queue(("agent1", 120000), ("agent2", 190000), ("chat", 500), ("agent3", 150000))
        self.assertEqual(order[0], "chat")
        self.assertEqual(order[1:], ["agent1", "agent2", "agent3"])      # arrival order among the long ones

    def test_a_long_request_that_waited_too_long_goes_first(self):
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192), mock.patch.object(server, "ADMIT_MAX_WAIT_S", 0.2):
            self.assertTrue(self.e.ctl.acquire(timeout=1))
            self.take("agent", 120000, new=True)
            self.until(lambda: self.e.waiting == 1)
            time.sleep(0.4)                         # past STRATA_ADMIT_MAX_WAIT_S
            self.take("chat", 500, new=True)
            self.until(lambda: self.e.waiting == 2)
            self.e.ctl.release()
            self.until(lambda: len(self.order) == 2, s=15.0)
        self.assertEqual(self.order, ["agent", "chat"])

    def test_off_by_default(self):
        self.assertEqual(server.ADMIT_SHORT_FIRST if "STRATA_ADMIT_SHORT_FIRST" not in __import__("os").environ
                         else 0, 0)
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 0):
            order = self.queue(("agent1", 120000), ("chat", 500))
        self.assertEqual(sorted(order), ["agent1", "chat"])            # both get their turn, in any order

    def test_a_continuation_is_not_held_back(self):
        """A request already admitted once (new=False: promoted from the solo path) is not part of the order."""
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192), mock.patch.object(server, "ADMIT_MAX_WAIT_S", 60.0):
            self.assertTrue(self.e.ctl.acquire(timeout=1))
            self.take("chat", 500, new=True)
            self.take("continuation", 190000)
            self.until(lambda: self.e.waiting == 2)
            self.e.ctl.release()
            self.until(lambda: len(self.order) == 2, s=15.0)
        self.assertEqual(sorted(self.order), ["chat", "continuation"])

    def test_entries_keep_the_upstream_layout(self):
        """A waiting entry (WaitEntry) is [plen, arrival, new, prompt, request] - STRATA_COALESCE_PREFILL reads e[3]
        and e[4] - with STRATA_ADMIT_BY_NEW's and STRATA_YIELD_SHORT's fields named beside it; compared by identity."""
        p = list(range(40))
        with mock.patch.object(server, "YIELD_SHORT", 0):
            self.assertTrue(self.e.ctl.acquire(timeout=1))
            self.take("a", 30, new=True, prompt=p, total=40, ids=p)
            self.until(lambda: self.e.waiting == 1)
            with self.e.slot_cv:
                w = self.e.wait_lens[0]
                self.assertEqual((len(w), w[0], w[2], w[3]), (5, 30, True, p))
                self.assertIs(w[4], self.cancels[-1])
                self.assertEqual((w.plen, w.new, w.total), (30, True, 40))
                self.assertIsNone(w.ids)                      # (kept only with STRATA_YIELD_SHORT)
                self.assertNotIn(server.WaitEntry(30, w[1], True, p, self.cancels[-1]), self.e.wait_lens)
            self.e.ctl.release()
            self.until(lambda: self.order == ["a"])

    def test_unset_switches_leave_the_order_alone(self):
        """STRATA_ADMIT_BY_NEW, STRATA_YIELD_SHORT and STRATA_YIELDS_MAX unset: the order and the #656 give-way as
        before, also beside an engine that says read_yield=1."""
        self.assertEqual(server.admit_env({}), (0, False, 30.0, 65536))
        if "STRATA_YIELDS_MAX" not in __import__("os").environ:
            self.assertEqual(StrataEngine.YIELDS_MAX, 2)
        self.e.info = {"read_yield": 1, "yield_row": 4}
        with mock.patch.object(server, "YIELD_SHORT", 0):
            self.assertEqual(self.e._yield_row(), 0)
            with self.e.slot_cv:
                self.e.wait_lens.append(server.WaitEntry(400, time.monotonic(), True))
            self.assertTrue(self.e._shorter_waiting(800, list(range(800))))      # under half: gives way
            self.assertFalse(self.e._shorter_waiting(799, list(range(799))))
            with self.e.slot_cv:
                self.e.wait_lens.clear()
            self.take("paused", 100000, after_epoch=self.e.ctl_epoch)        # alone in line: it goes on
            self.until(lambda: self.order == ["paused"])

    def test_a_paused_read_lets_every_short_one_go_first(self):
        """STRATA_YIELD_SHORT with an engine that says read_yield=1: a read that gave way (after_epoch) takes the lines
        back only once no short request waits - not as soon as the first one had them."""
        self.e.info = {"read_yield": 1, "yield_row": 4}
        with mock.patch.object(server, "YIELD_SHORT", 2048), mock.patch.object(server, "ADMIT_MAX_WAIT_S", 60.0):
            self.assertTrue(self.e.ctl.acquire(timeout=1))
            self.take("paused", 100000, after_epoch=self.e.ctl_epoch)
            self.until(lambda: self.e.waiting == 1)
            self.take("short1", 300, new=True)
            self.take("short2", 500, new=True)
            self.until(lambda: self.e.waiting == 3)
            self.e.ctl.release()
            self.until(lambda: len(self.order) == 3, s=15.0)
        self.assertEqual(sorted(self.order[:2]), ["short1", "short2"])
        self.assertEqual(self.order[2], "paused")


if __name__ == "__main__":
    unittest.main()
