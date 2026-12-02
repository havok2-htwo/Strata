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
from serve.test_parallel import FAKE_BATCH, FakeEngineCase, ParallelService  # noqa: E402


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


class RoundRobinRules(unittest.TestCase):
    """STRATA_READ_RR_Q: when a running read gives way to another long one, which one has the next turn, and who
    waits for it."""

    def setUp(self):
        for p in (mock.patch.object(server, "YIELD_SHORT", 2048), mock.patch.object(server, "YIELD_MIN_LEFT", 8192),
                  mock.patch.object(server, "READ_RR_Q", 16384), mock.patch.object(server, "READ_RR_MIN", 32768),
                  mock.patch.object(server, "READ_RR_MIN_LEFT", 8192),
                  mock.patch.object(server, "ADMIT_MAX_WAIT_S", 45.0), mock.patch.object(server, "ADMIT_SHORT_FIRST", 0)):
            p.start()
            self.addCleanup(p.stop)

    def test_the_trigger(self):
        e = engine(12, {"read_yield": 1, "yield_row": 3}, gs=3)
        run = list(range(160000))
        other = W(120000, 0.0, True, total=120000, ids=list(range(7, 120007)))
        e.wait_lens = [other]
        at = (40000, 160000)
        self.assertEqual(e._rr_waiting(run, 16384, 1, at), 120000)      # a quantum read, a long one waits
        self.assertEqual(e._rr_waiting(run, 16383, 1, at), 0)           # not a whole quantum yet
        self.assertEqual(e._rr_waiting(None, 20000, 1, at), 0)
        self.assertEqual(e._rr_waiting(run, 20000, 1, None), 0)         # no PP line of its own yet
        self.assertEqual(e._rr_waiting(run, 20000, 1, (155000, 160000)), 0)   # under STRATA_READ_RR_MIN_LEFT left
        self.assertEqual(e._rr_waiting(run, 20000, 1, (40000, 99999)), 0)     # another read's progress line
        e.wait_lens = [W(20000, 0.0, True, total=20000, ids=list(range(7, 20007)))]
        self.assertEqual(e._rr_waiting(run, 20000, 1, at), 0)           # under STRATA_READ_RR_MIN: not a turn-taker
        paused = W(20000, 0.0, False, ids=list(range(7, 20007)), rr=True)
        e.wait_lens = [paused]
        self.assertEqual(e._rr_waiting(run, 20000, 1, at), 20000)       # ... unless it is taking turns already
        paused.ids = list(range(7, 4107))
        paused.held = None
        self.assertEqual(e._rr_waiting(run, 20000, 1, at), 4100)        # ... while it has half STRATA_READ_RR_MIN_LEFT
        paused.ids = list(range(7, 4007))
        paused.held = None
        self.assertEqual(e._rr_waiting(run, 20000, 1, at), 0)           # ... left
        e.wait_lens = [other]
        e.slot_busy = [True] * 12
        e.slot_busy[4] = False
        self.assertEqual(e._rr_waiting(run, 20000, 1, at), -120000)     # one free slot: none for the park and the other
        self.assertEqual(e._rr_waiting(run, 20000, 0, at), 120000)      # its park is reserved already
        e.slot_busy[7] = False
        self.assertEqual(e._rr_waiting(run, 20000, 2, at), -120000)     # solo: park, its own slot after, the other's
        paused.ids = list(range(7, 20007))
        paused.held = None
        e.wait_lens = [paused]
        self.assertEqual(e._rr_waiting(run, 20000, 2, at), 20000)       # a paused one holds its own slot already
        e.slot_busy = [False] * 12
        e.wait_lens = [other]
        with mock.patch.object(server, "READ_RR_Q", 0):
            self.assertEqual(e._rr_waiting(run, 20000, 1, at), 0)       # unset: off
        with mock.patch.object(server, "YIELD_SHORT", 0):
            self.assertEqual(e._rr_waiting(run, 20000, 1, at), 0)       # no park machinery: off
        e.info = {}
        self.assertEqual(e._rr_waiting(run, 20000, 1, at), 0)           # an engine without read_yield=1

    def test_a_large_yield_short_does_not_turn_it_off(self):
        """Review: STRATA_YIELD_SHORT=32768 makes STRATA_YIELD_MIN_LEFT 131072 - the rule has its own minimum, and a
        paused turn-taker with at most STRATA_YIELD_SHORT left is no short request to give way to (that would spend
        STRATA_YIELDS_MAX and skip the quantum)."""
        e = engine(12, {"read_yield": 1, "yield_row": 3}, gs=3)
        run = list(range(120000))
        with mock.patch.object(server, "YIELD_SHORT", 32768), mock.patch.object(server, "YIELD_MIN_LEFT", 131072):
            e.wait_lens = [W(160000, 0.0, True, total=160000, ids=list(range(7, 160007)))]
            self.assertEqual(e._rr_waiting(run, 16384, 1, (30000, 120000)), 160000)    # 90,000 left: it switches
            paused = W(160000, 0.0, False, ids=list(range(7, 160007)), rr=True)
            e.slot_held[2] = list(range(7, 140007))                                     # 20,000 of it left
            e.wait_lens = [paused]
            e.progress = (30000, 120000)
            self.assertFalse(e._shorter_waiting(120000, run))
            self.assertEqual(e._rr_waiting(run, 16384, 1, (30000, 120000)), 20000)
            paused.rr = False                                                           # paused for a short one
            paused.held = None
            with mock.patch.object(server, "YIELD_MIN_LEFT", 8192):
                self.assertTrue(e._shorter_waiting(120000, run))                         # (as before)

    def test_the_oldest_long_one_has_the_next_turn(self):
        e = engine(12, {"read_yield": 1, "yield_row": 3}, gs=3)
        now = time.monotonic()
        a = W(160000, now - 5.0, False, ids=list(range(160000)), rr=True)        # paused 5 s ago
        c = W(90000, now - 1.0, True, total=90000, ids=list(range(9, 90009)))    # a third read, came 1 s ago
        s = W(300, now - 9.0, True, total=300, ids=list(range(7, 307)))          # a short one: no turn-taker
        e.wait_lens = [c, s, a]
        with e.slot_cv:
            self.assertIs(e._rr_next(), a)
            e.rr_turn = a
            self.assertTrue(e._rr_held_back(c))           # the third long one waits for the read owed the turn
            self.assertFalse(e._rr_held_back(s))          # a short one still goes first
            self.assertFalse(e._rr_held_back(a))
            c[1] = now - 46.0                             # STRATA_ADMIT_MAX_WAIT_S: never held for good
            self.assertFalse(e._rr_held_back(c))
            self.assertIs(e._rr_next(), c)                # (and it is the oldest now)
            c[1] = now - 1.0
            with mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192):
                c[0] = 5000                               # STRATA_ADMIT_BY_NEW's estimate says short: its order wins
                self.assertFalse(e._rr_held_back(c))
                c[0] = 90000
                self.assertTrue(e._rr_held_back(c))
            e.wait_lens = [c, s]                          # the read owed the turn left (cancelled): nobody waits for it
            self.assertFalse(e._rr_held_back(c))
            self.assertIsNone(e.rr_turn)

    def test_the_turn_goes_to_a_long_one_before_an_older_medium_one(self):
        e = engine(12, {"read_yield": 1, "yield_row": 3}, gs=3)
        now = time.monotonic()
        m = W(9000, now - 5.0, True, total=9000, ids=list(range(9, 9009)))          # medium: neither short nor long
        b = W(160000, now - 1.0, True, total=160000, ids=list(range(7, 160007)))
        e.wait_lens = [m, b]
        with e.slot_cv:
            self.assertIs(e._rr_next(), b)
            e.wait_lens = [m]
            self.assertIs(e._rr_next(), m)                # (with no long one: the oldest that is not short)

    def test_no_stall_with_admit_short_first(self):
        """Review: rr_turn and STRATA_ADMIT_SHORT_FIRST's order must not wait for each other.  D (new, older, long by
        both) is STRATA_ADMIT_SHORT_FIRST's next, B (new) was given the turn: B can not go before D, so D is not held."""
        e = engine(12, {"read_yield": 1, "yield_row": 3}, gs=3)
        now = time.monotonic()
        d = W(90000, now - 3.0, True, total=90000, ids=list(range(11, 90011)))
        b = W(160000, now - 1.0, True, total=160000, ids=list(range(7, 160007)))
        c = W(100000, now - 0.5, True, total=100000, ids=list(range(13, 100013)))
        e.wait_lens = [b, c, d]
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192), e.slot_cv:
            self.assertIs(e._rr_next(), d)                # the turn goes to one that may go (_admit_next)
            e.rr_turn = b                                 # (a turn given before D became long, or came back)
            self.assertIs(e._admit_next(), d)
            self.assertFalse(e._rr_held_back(d))          # the head of the order goes: no idle engine
            self.assertTrue(e._rr_held_back(c))           # another long one still waits
            # a paused turn-taker waiting for a short one STRATA_ADMIT_SHORT_FIRST holds behind D (its estimate long)
            a = W(160000, now - 0.2, False, ids=list(range(160000)), rr=True)
            s = W(20000, now - 0.1, True, total=20000, ids=list(range(17, 317)))  # 300 new by what slots hold
            e.wait_lens = [a, s, d]
            e.rr_turn = a
            self.assertIs(e._admit_next(), d)
            self.assertTrue(e._short_waiting_besides(a))
            self.assertFalse(e._rr_held_back(d))
            e.wait_lens = [a, d]
            self.assertTrue(e._rr_held_back(d))           # nothing holds A: D waits for it

    def test_paused_turn_takers_go_in_turn_with_no_turn_given(self):
        """The last read ended instead of giving way (no rr_turn): of the paused turn-takers, the one paused longest
        goes first - unless it may not go yet itself (nobody took the lines since it paused)."""
        e = engine(12, {"read_yield": 1, "yield_row": 3}, gs=3)
        now = time.monotonic()
        a = W(160000, now - 3.0, False, ids=list(range(160000)), rr=True)
        b = W(150000, now - 1.0, False, ids=list(range(3, 150003)), rr=True)
        n = W(90000, now - 0.5, True, total=90000, ids=list(range(9, 90009)))
        e.wait_lens = [b, n, a]
        e.ctl_epoch, e.waiting = 7, 3
        a.after = b.after = 5
        with e.slot_cv:
            self.assertTrue(e._rr_held_back(b))
            self.assertFalse(e._rr_held_back(a))
            self.assertFalse(e._rr_held_back(n))          # a new one is not held without a turn given (as before)
            a.after = 7                                   # A waits for the lines to change hands first
            self.assertFalse(e._rr_held_back(b))

    def test_a_turn_taker_is_no_burst(self):
        """The burst rule (a paused read lets every short request go first) does not count a paused turn-taker: two
        reads taking turns with little left each would wait for each other."""
        e = engine(12, {"read_yield": 1, "yield_row": 3}, gs=3)
        now = time.monotonic()
        a = W(160000, now, False, ids=list(range(160000)), rr=True)
        b = W(150000, now, False, ids=list(range(3, 150003)), rr=True)
        e.slot_held[2] = list(range(159000))                                    # a's part: 1,000 left
        e.slot_held[5] = list(range(3, 149003))                                 # b's part: 1,000 left
        e.wait_lens = [a, b]
        with e.slot_cv:
            self.assertFalse(e._short_waiting_besides(a))
            self.assertFalse(e._short_waiting_besides(b))
            b.rr = False                                                         # a read paused for a short one, as before
            self.assertTrue(e._short_waiting_besides(a))

    def test_unset_changes_nothing(self):
        e = engine(12, {"read_yield": 1, "yield_row": 3}, gs=3)
        with mock.patch.object(server, "READ_RR_Q", 0):
            e.wait_lens = [W(120000, 0.0, True, total=120000, ids=list(range(7, 120007)))]
            e.progress = (40000, 160000)
            self.assertEqual(e._rr_waiting(list(range(160000)), 100000, 1, (40000, 160000)), 0)
            self.assertFalse(W(1, 0.0).rr)


# FAKE_YIELD that goes on where a read gave way: a BGEN naming the slot its part waits in (yslot=, or its own slot)
# reads from there (the real engine's give-back), so the turns of a round-robin add up to one read
FAKE_RR = FAKE_YIELD.replace(
    "refused_once = []", "refused_once = []\nparked = {}").replace(
    '''        given = None
        for q in range(CH, len(ids) - 1, CH):''',
    '''        given = None
        ysl = [int(x[6:]) for x in f if x.startswith("yslot=")] or ([slot] if slot is not None else [])
        start = parked.pop(ysl[0], (0, 0)) if ysl else (0, 0)
        start = start[0] if start[1] == len(ids) else 0
        for q in range(start + CH, len(ids) - 1, CH):''').replace(
    '''            print(f"YIELDED {given[0]} {given[1]}", flush=True)''',
    '''            parked[given[0]] = (given[1], len(ids))
            print(f"YIELDED {given[0]} {given[1]}", flush=True)''')


class RoundRobinService(FakeEngineCase):
    """STRATA_READ_RR_Q over HTTP with the fake engine: two long reads take turns (both are read before either is
    answered), each leg goes on where the last one gave way, the replies are the same; unset: the second waits for
    the whole first one, as before."""

    def start(self, slots, *a, **kw):
        with mock.patch("serve.test_parallel.FAKE_BATCH", FAKE_RR):
            super().start(slots, *a, **kw)

    def setUp(self):
        self.assertIn("parked[given[0]]", FAKE_RR)
        self.assertIn("start + CH", FAKE_RR)
        self.said = []
        real_print = print

        def note(*a, **kw):
            self.said.append(" ".join(str(x) for x in a))
            real_print(*a, **kw)
        patches = [mock.patch.object(server, "YIELD_SHORT", 200), mock.patch.object(server, "YIELD_MIN_LEFT", 256),
                   mock.patch.object(server, "YIELD_RETRY_S", 0.05), mock.patch.object(server, "READ_RR_MIN", 2000),
                   mock.patch.object(server, "READ_RR_MIN_LEFT", 256), mock.patch.object(server, "READ_RR_MAX", 16),
                   mock.patch.object(server, "print", note, create=True)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def legs(self):
        """the long reads' GEN / BGEN lines in order: [(prompt length, slot, yslot, [where it gave way])]"""
        out = []
        for x in self.log.read_text().splitlines():
            f = x.split()
            if f[0] in ("GEN", "BGEN") and int(f[2]) > 2500:
                out.append((int(f[2]), f[1], f[-1] if f[-1].startswith("yslot=") else None, []))
            elif f[0] == "YIELD" and out:
                out[-1][3].append(int(f[2]))
        return out

    def check_legs(self, legs, shorts=0):
        """each read's legs go on where the last one gave way (the positions rise) and the journal says each switch
        (`shorts`: at most that many gave way to a short request instead)"""
        by = {}
        for n, _, _, gave in legs:
            by.setdefault(n, []).extend(gave)
        for n, at in by.items():
            self.assertTrue(all(x < y for x, y in zip(at, at[1:])) and all(0 < x < n for x in at), (n, at))
        said = [x for x in self.said if "read round-robin: gave way at" in x]
        every = [x for x in self.said if "read yield: gave way at" in x]           # (each give-way, either kind)
        total = sum(len(v) for v in by.values())
        self.assertEqual(len(every), total, (every, legs))
        self.assertTrue(total - shorts <= len(said) <= total, (said, legs))
        for x in said:
            m = x.split("gave way at ")[1].split()
            self.assertIn(int(m[2].replace(",", "")), by, x)       # "N of M tokens": M is one of the reads
            self.assertIn(int(m[0].replace(",", "")), by[int(m[2].replace(",", ""))], x)

    def two_long(self):
        self.start(6, says_groups=2, more=["--read-yield", "3"])
        a_q, b_q = "long " * 600, "lung " * 740
        res = self.race(a_q, b_q, delay=0.2)
        self.assertEqual(res[a_q][0], "ok, done.")
        self.assertEqual(res[b_q][0], "ok, done.")
        time.sleep(0.2)
        self.assertFalse(any(self.engine.slot_busy))
        with self.svc.status_lock:
            self.assertEqual(len(self.svc.history), 2)
        return self.legs(), self.log.read_text().splitlines()

    def test_two_long_reads_take_turns(self):
        with mock.patch.object(server, "READ_RR_Q", 640):
            legs, log = self.two_long()
        lens = sorted({n for n, _, _, _ in legs})
        self.assertEqual(len(lens), 2, legs)
        a_n, b_n = (legs[0][0], lens[1] if legs[0][0] == lens[0] else lens[0])
        order = [n for n, _, _, _ in legs]
        # both are read before either is answered: the second one's first leg comes before the first one's last
        self.assertLess(order.index(b_n), len(order) - 1 - order[::-1].index(a_n), order)
        self.assertGreaterEqual(order.count(a_n), 2, order)
        self.assertGreaterEqual(order.count(b_n), 2, order)
        # they alternate: no read runs two legs in a row while the other waits
        self.assertTrue(all(x != y for x, y in zip(order, order[1:])), order)
        yields = [x.split() for x in log if x.startswith("YIELD ")]
        self.assertTrue(yields and all(int(y[1]) % 3 == 2 for y in yields), log)    # parked in top rows only
        self.assertTrue(all(ys is not None for _, _, ys, _ in legs[2:]), legs)       # resumed with yslot=
        self.check_legs(legs)
        self.assertIsNone(self.engine.__dict__.get("rr_turn"))

    def test_three_long_reads_take_turns_oldest_first(self):
        """Review: a third long read joins the turns and does not take one owed to a paused read - a read that
        resumes is always the one paused longest."""
        self.start(9, says_groups=3, more=["--read-yield", "3"])
        qs = ["long " * 600, "lung " * 740, "lang " * 680]
        done = {}

        def go(t):
            try:
                done[t] = self.chat(t, max_tokens=16)["choices"][0]["message"]["content"]
            except Exception as e:      # (said in the assertion below)
                done[t] = repr(e)
        with mock.patch.object(server, "READ_RR_Q", 640):
            th = []
            for q in qs:
                th.append(threading.Thread(target=go, args=(q,)))
                th[-1].start()
                time.sleep(0.25)
            for t in th:
                t.join(60)
        self.assertEqual([done.get(q) for q in qs], ["ok, done."] * 3, done)
        time.sleep(0.2)
        self.assertFalse(any(self.engine.slot_busy))
        legs = self.legs()
        self.assertEqual(len({n for n, _, _, _ in legs}), 3, legs)
        paused = []                     # the reads paused, in the order they paused
        for n, _, ys, gave in legs:
            if n in paused:
                self.assertEqual(paused[0], n, (legs, paused))       # the one paused longest goes on first
                paused.remove(n)
            if gave:
                paused.append(n)
        self.check_legs(legs)
        self.assertIsNone(self.engine.__dict__.get("rr_turn"))

    def test_a_short_request_goes_first_during_the_turns(self):
        """A short request that comes while two long reads take turns is answered before either of them, and the
        turns go on (the read that gave way to it keeps its place)."""
        self.start(6, says_groups=2, more=["--read-yield", "3"])
        qs = ["long " * 600, "lung " * 740]
        done = {}

        def go(t):
            try:
                r = self.chat(t, max_tokens=16)
                done[t] = (r["choices"][0]["message"]["content"], time.time())
            except Exception as e:      # (said in the assertion below)
                done[t] = (repr(e), time.time())
        with mock.patch.object(server, "READ_RR_Q", 640):
            th = []
            for q, wait in zip(qs + ["short"], (0.2, 0.6, 0)):
                th.append(threading.Thread(target=go, args=(q,)))
                th[-1].start()
                time.sleep(wait)
            for t in th:
                t.join(60)
        for q in qs + ["short"]:
            self.assertEqual(done[q][0], "ok, done.", done)
        self.assertLess(done["short"][1], min(done[q][1] for q in qs), done)
        time.sleep(0.2)
        self.assertFalse(any(self.engine.slot_busy))
        legs = self.legs()
        order = [n for n, _, _, _ in legs]
        self.assertGreaterEqual(min(order.count(n) for n in set(order)), 2, order)
        self.check_legs(legs, shorts=1)
        # the read that gave way to it did not run again before it: the short one's admission is the next leg
        log = self.log.read_text().splitlines()
        firsts = [i for i, x in enumerate(log) if x.split()[0] in ("GEN", "BGEN") and int(x.split()[2]) < 2500]
        self.assertTrue(firsts, log)
        before = [x for x in log[:firsts[0]] if x.split()[0] in ("GEN", "BGEN", "YIELD")]
        self.assertEqual(before[-1].split()[0], "YIELD", log)

    def test_unset_the_second_waits_for_the_first(self):
        with mock.patch.object(server, "READ_RR_Q", 0):
            legs, log = self.two_long()
        order = [n for n, _, _, _ in legs]
        self.assertEqual(order.count(max(order)), 1, legs)                          # the second: one read ...
        self.assertEqual(order[-1], max(order), legs)                               # ... after the whole first one
        self.assertFalse(any(x.startswith("YIELD") for x in log), log)
        self.assertFalse(any("round-robin" in x for x in self.said), self.said)


class RoundRobinAdmitService(RoundRobinService):
    """RoundRobinService's turns again with STRATA_ADMIT_BY_NEW=1 and STRATA_ADMIT_SHORT_FIRST under the prompts'
    sizes (the long-class order of _admit_next beside the turn)."""

    def setUp(self):
        super().setUp()
        for p in (mock.patch.object(server, "ADMIT_BY_NEW", True), mock.patch.object(server, "ADMIT_SHORT_FIRST", 1000),
                  mock.patch.object(server, "ADMIT_MAX_WAIT_S", 45.0)):
            p.start()
            self.addCleanup(p.stop)


for _name in dir(ParallelService):   # (its own tests run in test_parallel)
    if _name.startswith("test_") and _name not in YieldService.__dict__:
        setattr(YieldService, _name, None)
del ParallelService

if __name__ == "__main__":
    unittest.main()
