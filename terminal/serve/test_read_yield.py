"""serve/test_read_yield.py - STRATA_YIELD_SHORT with an engine run with STRATA_READ_YIELD=1 (INFO read_yield=1
yield_row=k): which waiting request a read gives way to (new tokens, not prompt length), into which slot (the top row
of a pipelined group, where no pad row writes it), and the retry after the engine's YIELDNO.  Unset: the #656 rule as
before.  No GPU: the unit part has no process, the service part runs test_parallel's fake engine with the YIELDNO rule.

    python -m unittest serve.test_read_yield -v
"""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as server  # noqa: E402
from serve.server import StrataEngine, WaitEntry as W  # noqa: E402
from serve.test_parallel import FAKE_BATCH, ParallelService  # noqa: E402


def engine(n, info=None, gs=0):
    e = StrataEngine("missing-executable", [], lazy=True)
    e.batch = n
    e.slot_order = [g * gs + t for t in range(gs) for g in range(n // gs)] if gs else list(range(n))
    e.slot_busy = [False] * n
    e.slot_held = [[] for _ in range(n)]
    e.slot_used = [0.0] * n
    e.slot_live = [None] * n
    e.slot_group = [b // gs if gs else 0 for b in range(n)]
    e.slot_groups = n // gs if gs else 1
    e.slot_gs = gs
    e.slot_cv = threading.Condition()
    e.wait_lens = []
    e.info = dict(info or {})
    return e


class Rules(unittest.TestCase):
    def test_new_tokens_count_what_a_slot_does_not_hold(self):
        e = engine(4)
        e.slot_held[2] = list(range(100))
        self.assertEqual(e._new_tokens(list(range(130))), 30)          # a follow-up of slot 2's conversation
        self.assertEqual(e._new_tokens(list(range(1, 131))), 130)       # not a start of it
        self.assertEqual(e._new_tokens(list(range(100))), 100)          # a held prompt is never the whole prompt
        self.assertEqual(e._new_tokens(None, 77), 77)

    def test_unset_keeps_the_656_rule(self):
        e = engine(4, {"read_yield": 1, "yield_row": 4})
        e.wait_lens = [W(400, 0.0, True, total=400, ids=list(range(400)))]
        with mock.patch.object(server, "YIELD_SHORT", 0):
            self.assertTrue(e._shorter_waiting(1000, list(range(1000))))
            self.assertFalse(e._shorter_waiting(700, list(range(700))))
            self.assertEqual(e._yield_row(), 0)
            self.assertTrue(e._yield_slot_ok(1))

    def test_short_by_new_tokens(self):
        e = engine(4, {"read_yield": 1, "yield_row": 4})
        conv = list(range(50000))
        e.slot_held[0] = conv
        with mock.patch.object(server, "YIELD_SHORT", 2048), mock.patch.object(server, "YIELD_MIN_LEFT", 8192):
            # a 50,300-token follow-up whose 50,000 a slot holds waits: 300 new tokens, worth giving way to
            e.wait_lens = [W(50300, 0.0, True, total=50300, ids=conv + list(range(9, 309)))]
            self.assertTrue(e._shorter_waiting(100000, list(range(100000))))
            # the #656 rule would not have (50,300 is not under half of 100,000 ... and 60,000)
            self.assertFalse(e._shorter_waiting(60000, list(range(60000))) and 50300 * 2 <= 60000)
            # a waiting fresh 3,000-token prompt is not short
            e.wait_lens = [W(3000, 0.0, True, total=3000, ids=list(range(7, 3007)))]
            self.assertFalse(e._shorter_waiting(100000, list(range(100000))))
            # an entry without tokens counts its length
            e.wait_lens = [[1500, 0.0, True]]                              # (a plain list: no named fields)
            self.assertTrue(e._shorter_waiting(100000, list(range(100000))))
            # the running read is nearly done: no yield
            e.progress = (95000, 100000)
            self.assertFalse(e._shorter_waiting(100000, list(range(100000))))
            e.progress = (10000, 100000)
            self.assertTrue(e._shorter_waiting(100000, list(range(100000))))
        # an engine without STRATA_READ_YIELD: the old rule even with the variable set
        e.info = {}
        with mock.patch.object(server, "YIELD_SHORT", 2048):
            e.wait_lens = [[1500, 0.0, True]]                              # (a plain list: no named fields)
            self.assertTrue(e._shorter_waiting(4000, list(range(4000))))
            self.assertFalse(e._shorter_waiting(2000, list(range(2000))))

    def test_slot_rule(self):
        e = engine(16, {"read_yield": 1, "yield_row": 4}, gs=4)
        with mock.patch.object(server, "YIELD_SHORT", 2048):
            self.assertEqual([b for b in range(16) if e._yield_slot_ok(b)], [3, 7, 11, 15])
            e.info["yield_row"] = 1
            self.assertTrue(all(e._yield_slot_ok(b) for b in range(16)))
            self.assertFalse(e._yield_slot_ok(None))

    def test_every_request_takes_the_usual_slot(self):
        """Review fix: no top-row preference in pick_slot (it kept the spec lanes, slots 0/4/8/12, off and added pad
        rows); the part a read gives way with waits in a reserved top-row slot instead (_yield_park_pick)."""
        e = engine(16, {"read_yield": 1, "yield_row": 4}, gs=4)
        long_p, short_p = list(range(20000)), list(range(300))
        with mock.patch.object(server, "YIELD_SHORT", 2048), mock.patch.object(server, "YIELD_MIN_LEFT", 8192):
            with e.slot_cv:
                self.assertEqual(e.pick_slot(short_p), 0)
                self.assertEqual(e.pick_slot(long_p), 0)

    def test_the_slot_a_paused_part_waits_in(self):
        e = engine(16, {"read_yield": 1, "yield_row": 4}, gs=4)
        p = list(range(20000))
        with mock.patch.object(server, "YIELD_SHORT", 2048), e.slot_cv:
            self.assertEqual(e._yield_park_pick(7, p), 7)                 # its own slot is a top row: there
            self.assertIn(e._yield_park_pick(0, p), (3, 7, 11, 15))       # a lane slot: a free top row
            e.slot_held[3] = [1, 2]
            e.slot_used = [float(b) for b in range(16)]
            self.assertEqual(e._yield_park_pick(0, p), 7)                 # one holding nothing, used longest ago
            for b in (3, 7, 11, 15):
                e.slot_busy[b] = True
            self.assertIsNone(e._yield_park_pick(0, p))                   # none free: not now
            e.info["yield_row"] = 1                                       # no pipelined groups: its own slot
            self.assertEqual(e._yield_park_pick(0, p), 0)

    def test_a_refused_park_slot_is_skipped(self):
        """2026-11-30..12-02: a read cancelled while parked left the engine's `partial` in slot 11; the pick chose 11
        every time and every BYIELD came back `YIELDNO 11 later` (1,059 refusals, 0 yields)."""
        e = engine(12, {"read_yield": 1, "yield_row": 3}, gs=3)
        p = list(range(20000))
        e.slot_held[11] = list(range(500))
        e.slot_used = [0.0] * 12
        e.slot_used[11] = -1.0                                            # the orphan: used longest ago
        for b in (2, 5, 8):
            e.slot_held[b] = [b]
        with mock.patch.object(server, "YIELD_SHORT", 2048), mock.patch.object(server, "YIELD_REFUSED_S", 600.0):
            with e.slot_cv:
                self.assertEqual(e._yield_park_pick(0, p), 11)
            e._yield_refused()[11] = time.monotonic()                     # as _control notes `YIELDNO 11 later`
            with e.slot_cv:
                self.assertIn(e._yield_park_pick(0, p), (2, 5, 8))       # another top row, not the refused one
            e._yield_refused()[11] = time.monotonic() - 601.0             # the mark runs out: 11 again
            with e.slot_cv:
                self.assertEqual(e._yield_park_pick(0, p), 11)
        with mock.patch.object(server, "YIELD_SHORT", 2048), mock.patch.object(server, "YIELD_REFUSED_S", 0.0):
            e._yield_refused()[11] = time.monotonic()
            with e.slot_cv:
                self.assertEqual(e._yield_park_pick(0, p), 11)            # 0: off

    def test_new_token_estimates_are_cached_until_a_slot_changes(self):
        e = engine(4, {"read_yield": 1, "yield_row": 4})
        conv = list(range(5000))
        e.slot_held[1] = conv
        entry = W(5100, 0.0, True, total=5100, ids=conv + list(range(9, 109)))
        with mock.patch.object(server, "YIELD_SHORT", 2048):
            self.assertEqual(e._entry_new(entry), 100)
            with mock.patch.object(e, "_new_tokens", side_effect=AssertionError("not cached")):
                self.assertEqual(e._entry_new(entry), 100)
            e.slot_held[1] = []                                           # a new list: computed again
            self.assertEqual(e._entry_new(entry), 5100)
            self.assertEqual(e._entry_new([700, 0.0, True]), 700)

    def test_a_paused_read_lets_a_burst_go_first(self):
        e = engine(4, {"read_yield": 1, "yield_row": 4})
        now = time.monotonic()
        me = W(100000, now, False, ids=list(range(100000)))
        e.wait_lens = [me, W(300, now, True, total=300, ids=list(range(7, 307)))]
        with mock.patch.object(server, "YIELD_SHORT", 2048), mock.patch.object(server, "ADMIT_MAX_WAIT_S", 30.0):
            self.assertTrue(e._short_waiting_besides(me))
            e.wait_lens = [me, W(9000, now, True, total=9000, ids=list(range(7, 9007)))]  # only long ones wait: it goes on
            self.assertFalse(e._short_waiting_besides(me))
            e.wait_lens = [me, W(300, now, True, total=300, ids=list(range(7, 307)))]
            me[1] = now - 31.0                                            # never held back for good
            self.assertFalse(e._short_waiting_besides(me))


# the fake engine with STRATA_READ_YIELD's answers: INFO read_yield=1 yield_row=K, YIELDNO for a slot that is not a
# top row (and, with --yield-no-first, for the first BYIELD it gets)
FAKE_YIELD = FAKE_BATCH.replace(
    'groups = int(args[args.index("--says-groups") + 1]) if "--says-groups" in args else 0',
    'groups = int(args[args.index("--says-groups") + 1]) if "--says-groups" in args else 0\n'
    'RY = int(args[args.index("--read-yield") + 1]) if "--read-yield" in args else 0\n'
    'NOFIRST = "--yield-no-first" in args\n'
    'refused_once = []').replace(
    '(" slot_read=1" if SR else ""), flush=True)',
    '(" slot_read=1" if SR else "") + (f" read_yield=1 yield_row={RY}" if RY else ""), flush=True)'
).replace(
    '''            log.write(f"{f[0]} {slot} {len(ids)} {max(len(active), 0)}" + (" sr" if "slot_read=1" in f else "") + "\\n"); log.flush()''',
    '''            log.write(f"{f[0]} {slot} {len(ids)} {max(len(active), 0)}" + (" sr" if "slot_read=1" in f else "") +
                      "".join(" " + x for x in f if x.startswith("yslot=")) + "\\n"); log.flush()'''
).replace(
    '''                    if len(ids) - 1 - q > CH and (slot is None or ys == slot) and given is None:
                        given = (ys, q)''',
    '''                    if RY and (ys % RY != RY - 1 or (NOFIRST and not refused_once)):
                        refused_once.append(ys)
                        print(f"YIELDNO {ys} later", flush=True)
                        if log:
                            log.write(f"YIELDNO {ys}\\n"); log.flush()
                    elif len(ids) - 1 - q > CH and (slot is None or ys == slot or RY) and given is None:
                        given = (ys, q)''')


class WithAdmitByNew(unittest.TestCase):
    """STRATA_YIELD_SHORT beside STRATA_ADMIT_BY_NEW: an entry's plen is the estimate of its new tokens, its `total`
    and `ids` are named fields beside it (WaitEntry); the estimate orders admissions, the yield rule counts what slots
    hold."""

    def test_the_yield_rule_counts_what_slots_hold_not_the_estimate(self):
        """Review of the merge: the estimate notes a prompt as its read is sent - a request sharing the start of the
        read in progress must not count as short (the read would give way to one that reads the same tokens)."""
        from serve.admit_est import AdmitEstimate
        e = engine(4, {"read_yield": 1, "yield_row": 4})
        est = AdmitEstimate(max_blocks=4096)
        p = list(range(30000))
        est.note(p, None)                                              # admitted: noted, read in progress
        sib = p + list(range(50000, 50100))
        _, rank, _ = est.estimate(sib)
        self.assertLess(rank, 512)                                     # the order sees it as short ...
        e.progress = (2048, 30000)
        e.wait_lens = [W(rank, 0.0, True, total=len(sib), ids=sib)]
        with mock.patch.object(server, "YIELD_SHORT", 512), mock.patch.object(server, "YIELD_MIN_LEFT", 2048), \
                mock.patch.object(server, "ADMIT_BY_NEW", True):
            self.assertEqual(e._entry_new(e.wait_lens[0]), 30100)    # ... the yield rule does not
            self.assertFalse(e._shorter_waiting(30000, p))
            e.slot_held[3] = list(p)                                   # once a slot holds the start, it is short
            self.assertEqual(e._entry_new(e.wait_lens[0]), 100)
            self.assertTrue(e._shorter_waiting(30000, p))

    def test_the_running_reads_progress_matches_its_length_not_its_estimate(self):
        e = engine(4, {"read_yield": 1, "yield_row": 4})
        prompt = list(range(100000))
        e.progress = (99500, 100000)                                   # 500 left of this read
        e.wait_lens = [W(300, 0.0, True, total=300, ids=list(range(7, 307)))]
        with mock.patch.object(server, "YIELD_SHORT", 2048), mock.patch.object(server, "YIELD_MIN_LEFT", 1024):
            self.assertFalse(e._shorter_waiting(40000, prompt))         # rank 40000 (by_new): still 500 left
            e.progress = (10000, 100000)
            self.assertTrue(e._shorter_waiting(40000, prompt))


class YieldService(ParallelService):
    """The real StrataEngine and Service over HTTP with the fake engine's STRATA_READ_YIELD answers."""

    def start(self, slots, *a, **kw):
        with mock.patch("serve.test_parallel.FAKE_BATCH", FAKE_YIELD):
            super().start(slots, *a, **kw)

    def setUp(self):
        self.assertIn("read_yield=1", FAKE_YIELD)
        self.assertIn("YIELDNO", FAKE_YIELD)
        self.assertIn("yslot=", FAKE_YIELD)
        patches = [mock.patch.object(server, "YIELD_SHORT", 200), mock.patch.object(server, "YIELD_MIN_LEFT", 256),
                   mock.patch.object(server, "YIELD_RETRY_S", 0.05)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_a_long_solo_read_parks_in_a_top_row_slot_and_goes_on_in_the_usual_one(self):
        self.start(4, says_groups=2, more=["--read-yield", "2"])
        long_q, short_q = "long " * 600, "short"
        res = self.race(long_q, short_q)
        self.assertEqual(res[long_q][0], "ok, done.")
        self.assertEqual(res[short_q][0], "ok, done.")
        self.assertLess(res[short_q][1], res[long_q][1] - 0.5, res)
        log = self.log.read_text().splitlines()
        yields = [x.split() for x in log if x.startswith("YIELD ")]
        self.assertTrue(yields, log)
        self.assertEqual(int(yields[0][1]) % 2, 1, log)                     # a top row (k = 2: slots 1 and 3)
        self.assertFalse(any(x.startswith("YIELDNO") for x in log), log)
        # the long one went on in a slot of the usual choice, naming the one its part waited in
        resumed = [x.split() for x in log if x.startswith("BGEN ") and int(x.split()[2]) > 2600]
        self.assertTrue(resumed and resumed[0][-1] == f"yslot={yields[0][1]}", log)
        self.assertNotEqual(resumed[0][1], yields[0][1], log)
        self.assertFalse(any(self.engine.slot_busy))

    def test_asked_again_after_yieldno(self):
        self.start(4, says_groups=2, more=["--read-yield", "2", "--yield-no-first"])
        long_q, short_q = "long " * 600, "short"
        res = self.race(long_q, short_q)
        self.assertEqual(res[long_q][0], "ok, done.")
        self.assertEqual(res[short_q][0], "ok, done.")
        log = self.log.read_text().splitlines()
        self.assertTrue(any(x.startswith("YIELDNO ") for x in log), log)
        self.assertTrue(any(x.startswith("YIELD ") for x in log), log)    # the second ask was taken
        self.assertLess(res[short_q][1], res[long_q][1] - 0.3, res)
        self.assertFalse(any(self.engine.slot_busy))

    def test_an_admission_in_a_lower_row_parks_in_a_top_row(self):
        """A long read admitted beside a decoding slot into a lower row (k = 3: only slot 2 keeps a part): the BYIELD
        names a reserved top-row slot, and the resumed BGEN goes back into its own slot with yslot= that one."""
        self.start(6, says_groups=2, more=["--read-yield", "3"])
        bg = threading.Thread(target=lambda: self.chat("LONGREPLY background", max_tokens=60))
        bg.start()
        time.sleep(0.05)
        long_q, short_q = "long " * 600, "short"
        res = self.race(long_q, short_q)
        bg.join(30)
        self.assertEqual(res[long_q][0], "ok, done.")
        self.assertEqual(res[short_q][0], "ok, done.")
        log = self.log.read_text().splitlines()
        admitted = [x.split() for x in log if x.startswith("BGEN ") and int(x.split()[2]) > 2600]
        yields = [x.split() for x in log if x.startswith("YIELD ")]
        self.assertTrue(yields and yields[0][1] in ("2", "5"), log)
        self.assertTrue(len(admitted) >= 2 and admitted[0][1] not in ("2", "5") and admitted[1][1] == admitted[0][1], log)
        self.assertEqual(admitted[1][-1], f"yslot={yields[0][1]}", log)
        self.assertLess(res[short_q][1], res[long_q][1] - 0.3, res)
        self.assertFalse(any(self.engine.slot_busy))

    def test_a_burst_of_short_requests_all_go_before_the_paused_read(self):
        """Review fix: a paused read takes the control lines back only once no short request waits (not after the
        first one), so a burst behind a long read is answered before the long read's end."""
        self.start(8, says_groups=2, more=["--read-yield", "4"])
        long_q = "long " * 700
        done = {}

        def go(t):
            try:
                r = self.chat(t, max_tokens=16)
                done[t] = (r["choices"][0]["message"]["content"], time.time())
            except Exception as e:      # (said in the assertion below)
                done[t] = (repr(e), time.time())
        a = threading.Thread(target=go, args=(long_q,))
        a.start()
        time.sleep(0.15)
        shorts = [f"short {i}" for i in range(5)]
        th = [threading.Thread(target=go, args=(q,)) for q in shorts]
        for t in th:
            t.start()
            time.sleep(0.01)
        for t in th:
            t.join(30)
        a.join(30)
        self.assertEqual(done[long_q][0], "ok, done.")
        for q in shorts:
            self.assertEqual(done[q][0], "ok, done.")
            self.assertLess(done[q][1], done[long_q][1], (q, done))
        log = self.log.read_text().splitlines()
        self.assertEqual(len([x for x in log if x.startswith("YIELD ")]), 1, log)   # one pause served the burst
        self.assertFalse(any(self.engine.slot_busy))


class YieldAdmitService(YieldService):
    """YieldService's cases again with STRATA_ADMIT_BY_NEW=1 (the order by estimated new tokens) on as well."""

    def setUp(self):
        super().setUp()
        for p in (mock.patch.object(server, "ADMIT_BY_NEW", True), mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192),
                  mock.patch.object(server, "ADMIT_MAX_WAIT_S", 45.0)):
            p.start()
            self.addCleanup(p.stop)

    def test_admit_lines_are_written(self):
        self.start(4, says_groups=2, more=["--read-yield", "2"])
        long_q, short_q = "long " * 600, "short"
        res = self.race(long_q, short_q)
        self.assertEqual(res[long_q][0], "ok, done.")
        self.assertEqual(res[short_q][0], "ok, done.")
        self.assertLess(res[short_q][1], res[long_q][1] - 0.5, res)
        self.assertIsNotNone(self.engine.__dict__.get("admit_est"))


for _name in dir(ParallelService):   # (its own tests run in test_parallel)
    if _name.startswith("test_") and _name not in YieldService.__dict__:
        setattr(YieldService, _name, None)
del ParallelService

if __name__ == "__main__":
    unittest.main()
