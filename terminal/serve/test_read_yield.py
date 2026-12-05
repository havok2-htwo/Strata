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


def chain_of(ids):
    from serve.admit_est import chain
    return chain(ids)


class YieldByEst(unittest.TestCase):
    """STRATA_YIELD_BY_EST beside STRATA_ADMIT_BY_NEW: the give-way counts the estimate's cached head too (the engine's
    RAM conversation cache), but never the part of it the estimate learnt from a read in progress, paused, decoding
    or aborted (#89)."""

    SYS = list(range(100000, 104096))                   # one client's system prompt and tools: 16 whole blocks

    def setUp(self):
        from serve.admit_est import AdmitEstimate
        self.e = engine(4, {"read_yield": 1, "yield_row": 4})
        self.e.gen = 1
        self.est = self.e.admit_est = AdmitEstimate(max_blocks=8192)
        self.est.gen = 1
        for p in (mock.patch.object(server, "YIELD_SHORT", 8192), mock.patch.object(server, "YIELD_MIN_LEFT", 8192),
                  mock.patch.object(server, "ADMIT_BY_NEW", True), mock.patch.object(server, "YIELD_BY_EST", True),
                  mock.patch.object(server, "YIELD_EST_GRID", 8192)):
            p.start()
            self.addCleanup(p.stop)

    def admit(self, ids):
        """As generate_batched: estimated at arrival, its EstRead registered (its head cut by the other reads), noted
        as its read is sent."""
        reused, rank, ch = self.est.estimate(ids)
        credit = self.e._est_head(self.est, reused, ch, ids)
        with self.e.slot_cv:
            taints = self.e._est_taints()
            head = self.e._est_credit(ch, reused, taints)
            rec = self.e._est_read_begin(min(head, self.e._est_credit(ch, credit, taints)), ch, head)
        return rec, self.est.note(list(ids), ch)

    def entry(self, ids):
        reused, rank, ch = self.est.estimate(ids)
        return W(rank, 0.0, True, total=len(ids), ids=ids, chain=ch, credit=self.e._est_head(self.est, reused, ch, ids),
                 est_gen=self.e.gen)

    def complete(self, ids, out=1):
        """As generate_batched: `ids` admitted, read to its end, its request done with `out` tokens (1: a max_tokens 1
        warm-up - no prompt + output end is noted); the engine's checkpoints in it are marked."""
        rec, ch = self.admit(ids)
        with self.e.slot_cv:
            self.e._est_read_end(rec, True, ch)
        if out > 1:
            self.est.note(list(ids) + list(range(1, out)), ch, end=True)
        self.est.mark(ids, self.e._restore_points(ids), ch)
        return ch

    @staticmethod
    def messages(starts, n, base):
        """A chat prompt of `n` tokens whose messages begin (<|im_start|>) at `starts`; the other tokens from `base`."""
        ids = list(range(base, base + n))
        for i in starts:
            ids[i] = StrataEngine.TURN_ID
        return ids

    # the measured prime (perf3 window 2026-12-02, arm NEW): 10,580 tokens, 24 messages - the first ends its system
    # prompt at 3,000 (the chain root), the 24th begins at 9,000 - then the assistant header at 10,555 (its turn
    # checkpoint: the engine restored 10,555 of 10,580 for the next request)
    PRIME_STARTS = [0, 3000] + [3000 + 250 * i for i in range(1, 22)] + [9000, 10555]

    def prime(self):
        p = self.messages(self.PRIME_STARTS, 10580, 2000000)
        self.assertEqual(len([i for i in p[:10555] if i == StrataEngine.TURN_ID]), 24)
        return p

    def test_a_warm_up_with_max_tokens_1_credits_its_turn_checkpoint(self):
        """The measured bug: a 10,580-token prime (max_tokens 1) ran alone, then a cold 55K read, then a 14,991-token
        request whose first 24 messages are the prime's.  The estimate's head was 10,496 (41 whole blocks); it ended
        at no finished sequence (the warm-up's output is not in the next prompt), so the grid took it all: 14,991 new,
        no give-way.  The engine restores the prime's turn checkpoint (10,555): 4,436 new - it gives way now."""
        prime = self.prime()
        with mock.patch.dict("os.environ", {"STRATA_MSG_CKPT_TAIL": "8192"}):
            self.assertEqual(self.e._restore_points(prime), [3000, 10555, 9000])
            self.complete(prime)
        cold = list(range(3000000, 3055184))
        self.admit(cold)                                # the cold 55K read runs
        warm = prime[:10555] + self.messages([0], 4436, 4000000)
        self.assertEqual(len(warm), 14991)
        e = self.entry(warm)
        self.assertEqual(e[0], 14991 - 10496)           # the order's estimate, as logged: est. new 4495
        self.assertEqual(e.credit, 10555)
        self.e.wait_lens = [e]
        self.e.progress = (8000, len(cold))
        self.assertEqual(self.e._entry_new(e), 4436)    # the engine's own count: 10,555 reused + 4,436 read
        self.assertTrue(self.e._shorter_waiting(len(cold), cold))
        self.est.points.clear()                         # before: the grid alone (10,496 - 8,192 = 2,304 at prod's grid;
        e2 = self.entry(warm)                           # 16,384 by default: nothing)
        self.assertEqual(e2.credit, 10496 - 8192)
        self.assertGreater(self.e._entry_new(e2), 8192)
        with mock.patch.object(server, "YIELD_EST_GRID", 16384):
            self.assertEqual(self.entry(warm).credit, 0)

    def test_a_head_that_branches_mid_message_stays_conservative(self):
        """A prompt that parts from the prime inside a message counts only a checkpoint in front of where it parts:
        no turn checkpoint (even 25 tokens before it, inside its block: the tokens to it are compared), the message
        checkpoint only with STRATA_MSG_CKPT_TAIL, else the system prompt's root or the grid."""
        prime = self.prime()
        with mock.patch.dict("os.environ", {"STRATA_MSG_CKPT_TAIL": "8192"}):
            self.complete(prime)
        cold = list(range(3000000, 3055184))
        self.admit(cold)
        self.e.progress = (8000, len(cold))

        def new(ids):
            e = self.entry(ids)
            self.e.wait_lens = [e]
            return e, self.e._entry_new(e)

        # mid message 24, 25 tokens before the turn boundary (the same 256-token block): its message checkpoint
        b = prime[:10530] + list(range(5000000, 5004461))
        e, n = new(b)
        self.assertEqual((e.credit, n), (9000, len(b) - 9000))
        self.assertGreater(n, 5000)
        # mid message 23: the root (3,000) beats the grid (8,448 - 8,192)
        c = prime[:8500] + list(range(5100000, 5106491))
        e, n = new(c)
        self.assertEqual((e.credit, n), (3000, len(c) - 3000))
        self.assertFalse(self.e._shorter_waiting(len(cold), cold))
        # inside the system prompt: nothing past the grid
        d = prime[:2900] + list(range(5200000, 5212091))
        e, n = new(d)
        self.assertEqual(e.credit, 0)
        self.assertEqual(n, len(d))
        self.assertFalse(self.e._shorter_waiting(len(cold), cold))

    def test_without_msg_ckpt_tail_no_message_checkpoint(self):
        prime = self.prime()
        with mock.patch.dict("os.environ", {"STRATA_MSG_CKPT_TAIL": ""}):
            self.assertEqual(self.e._restore_points(prime), [3000, 10555])
            self.complete(prime)
        b = prime[:10530] + list(range(5000000, 5004461))
        self.assertEqual(self.entry(b).credit, 3000)    # (10,496 - 8,192 = 2,304 < the root)

    def test_a_running_read_still_cuts_a_restore_point(self):
        """#89: a restore point is marked only once its read completed; a request sharing a read that still runs
        past its head counts that read's head only."""
        prime = self.prime()
        self.complete(prime)
        follow = prime[:10555] + self.messages([0], 20000, 6000000)
        self.admit(follow)                              # its read runs (not completed: its own points unmarked)
        sib = follow[:25000] + list(range(7000000, 7000300))
        e = self.entry(sib)
        self.e.wait_lens = [e]
        self.assertEqual(self.e._entry_new(e), len(sib) - 10496)    # cut to the running read's head (whole blocks)
        self.assertGreater(self.e._entry_new(e), 8192)

    def test_ckpt_0_marks_the_root_only(self):
        prime = self.prime()
        self.assertEqual(self.e._restore_points(prime, ckpt=False), [3000])
        with mock.patch.object(self.e, "spawn", ("x", ["--prompt-cache", "0"], None, None, None, False, None)):
            self.assertEqual(self.e._restore_points(prime), [])
        with mock.patch.object(self.e, "spawn", ("x", ["--prompt-cache-root", "4096"], None, None, None, False, None)):
            self.assertEqual(self.e._restore_points(prime, ckpt=False), [])

    PROD = ["--prompt-cache-every", "8192", "--prompt-cache", "12"]

    def spawn(self, args, env=None):
        return mock.patch.object(self.e, "spawn", ("x", list(args), None, None, env, False, None))

    def test_the_grid_follows_the_engines_prompt_cache_every(self):
        with mock.patch.object(server, "YIELD_EST_GRID", None):
            self.assertEqual(self.e._est_grid(), 16384)                 # the engine's default
            with self.spawn(self.PROD):
                self.assertEqual(self.e._est_grid(), 8192)              # production
                self.assertEqual(self.e._est_window(), 8 * 8192)        # 12 kept, less root, turn, message, tail
            with self.spawn(["--prompt-cache-every=8192"]):
                self.assertEqual(self.e._est_grid(), 8192)              # (one-element form)
            for args in (["--prompt-cache-every", "0"], ["--prompt-cache", "0"], self.PROD + ["--prompt-cache-spread"]):
                with self.spawn(args):
                    self.assertIsNone(self.e._est_grid(), args)         # no periodic checkpoint to count on
        with mock.patch.object(server, "YIELD_EST_GRID", 0):
            self.assertEqual(self.e._est_grid(), 0)                     # explicit: no deduction

    def test_no_periodic_checkpoints_no_grid_credit(self):
        """Review: an engine without periodic checkpoints (--prompt-cache-every 0, --prompt-cache 0) gets no grid
        credit - before, its grid of 0 meant the whole head."""
        doc = self.SYS + list(range(200000, 232000))
        self.est.note(doc + list(range(1, 2000)), None, end=True)
        fan = doc + list(range(300000, 307000))
        with mock.patch.object(server, "YIELD_EST_GRID", None):
            for args in (["--prompt-cache-every", "0"], ["--prompt-cache", "0"]):
                with self.spawn(args):
                    self.assertEqual(self.entry(fan).credit, 0, args)
            with self.spawn(self.PROD):
                self.assertEqual(self.entry(fan).credit, (len(doc) // 256) * 256 - 8192)

    def test_a_head_far_back_from_a_long_prompts_end_gets_no_grid_credit(self):
        """Review: the engine keeps a chain's newest --prompt-cache checkpoints (least recently used out, the root
        pinned): of a 100K prompt read at production's 8192 the periodic ones below ~35K are gone.  A prompt that
        parts from it at 30K restores the root (3,000), not 30K - 8,192; one that parts at 90K a grid less."""
        p = self.messages([0, 3000, 99000], 100000, 8000000)
        with mock.patch.object(server, "YIELD_EST_GRID", None), self.spawn(self.PROD):
            self.complete(p)
            self.assertEqual(self.est.seq_len(chain_of(p), 29952), 100000)
            b = p[:30000] + list(range(9000000, 9005000))
            self.assertEqual(self.entry(b).credit, 3000)
            c = p[:90000] + list(range(9100000, 9105000))
            self.assertEqual(self.entry(c).credit, 89856 - 8192)

    def test_points_lie_past_where_the_read_resumed(self):
        """Review: the engine looks for the turn and message cuts past where the read resumed, and takes the root only
        for a read from token 0 (generate.cpp's cut_resume, read_from == 0)."""
        prime = self.prime()
        with mock.patch.dict("os.environ", {"STRATA_MSG_CKPT_TAIL": "8192"}):
            self.assertEqual(self.e._restore_points(prime, reused=5000), [10555, 9000])
            self.assertEqual(self.e._restore_points(prime, reused=9500), [10555])
            self.assertEqual(self.e._restore_points(prime, reused=10555), [])

    def test_tail_role_token_moves_the_turn_checkpoint(self):
        """#458 --tail-role-token R: a trailing turn of role R stays out of the turn checkpoint (in front of it)."""
        R = 77
        p = self.messages(sorted(self.PRIME_STARTS + [10400]), 10580, 2000000)
        p[10401] = R
        with mock.patch.dict("os.environ", {"STRATA_MSG_CKPT_TAIL": ""}):
            self.assertEqual(self.e._restore_points(p), [3000, 10555])
            with self.spawn(["--tail-role-token", str(R)]):
                self.assertEqual(self.e._restore_points(p), [3000, 10400])
            with self.spawn(["--tail-role-token", str(R)], {"STRATA_MSG_CKPT_TAIL": "8192"}):
                self.assertEqual(self.e._restore_points(p), [3000, 10400, 9000])

    def test_a_warm_ram_cached_turn_is_short(self):
        """The production case: a 104K turn whose head is in the RAM cache (an earlier turn that ended; no slot holds
        it) waits with ~7K new tokens during a cold 55K read: the read gives way to it."""
        conv = self.SYS + list(range(200000, 300000))
        self.est.note(conv, None, end=True)             # its last turn ended: parked in the RAM cache
        cold = self.SYS + list(range(400000, 451000))
        rec, _ = self.admit(cold)                       # the running cold read (its system prompt was cached)
        self.assertEqual((rec.reused, rec.k), (0, 16))  # (mid-sequence: a grid less; its own blocks from block 16)
        warm = conv + list(range(500000, 507000))
        self.e.wait_lens = [self.entry(warm)]
        self.e.progress = (8000, len(cold))
        self.assertLessEqual(self.e._entry_new(self.e.wait_lens[0]), 7256)  # (whole 256-token blocks)
        self.assertTrue(self.e._shorter_waiting(len(cold), cold))
        with mock.patch.object(server, "YIELD_BY_EST", False):          # off: the slots alone, as before
            self.e.wait_lens[0].held = None
            self.assertEqual(self.e._entry_new(self.e.wait_lens[0]), len(warm))
            self.assertFalse(self.e._shorter_waiting(len(cold), cold))

    def test_a_head_that_does_not_end_at_a_finished_sequence_counts_a_grid_less(self):
        """The engine restores a hybrid model's state only at a checkpoint (TESTLOG #90): a head that parts from a
        finished sequence mid-way (fan-out on one document, an edited history) counts STRATA_YIELD_EST_GRID less."""
        doc = self.SYS + list(range(200000, 232000))
        self.est.note(doc + list(range(1, 2000)), None, end=True)       # a finished turn on the document
        fan = doc + list(range(300000, 307000))                         # another question on the same document
        e = self.entry(fan)
        self.assertGreater(self.e._entry_new(e), 8192)                  # 7K new by the blocks, up to 15K read
        self.assertEqual(e.credit, (len(doc) // 256) * 256 - 8192)
        with mock.patch.object(server, "YIELD_EST_GRID", 0):            # 0: no deduction
            self.assertLessEqual(self.e._entry_new(self.entry(fan)), 7256)

    def test_a_request_sharing_the_running_reads_start_is_not_short(self):
        self.est.note(self.SYS + [1, 2, 3], None)       # the system prompt was read before
        cold = self.SYS + list(range(400000, 451000))
        self.admit(cold)                                # sent: the estimate knows all of it, nothing is read yet
        sib = cold[:40000] + list(range(600000, 600500))
        e = self.entry(sib)
        self.assertLess(e[0], 1024)                     # the order sees it as short ...
        self.e.wait_lens = [e]
        self.e.progress = (8000, len(cold))
        self.assertEqual(self.e._entry_new(e), len(sib))    # ... the give-way credits nothing past the system prompt
        self.assertFalse(self.e._shorter_waiting(len(cold), cold))

    def test_a_request_sharing_a_paused_reads_start_is_not_short(self):
        paused = list(range(700000, 760000))            # a cold read that gave way at 10,000 into slot 3
        self.admit(paused)
        self.e.slot_held[3] = paused[:10000]
        self.e.wait_lens = [W(len(paused), 0.0, False, ids=paused)]
        sib = paused[:30000] + list(range(800000, 800300))
        e = self.entry(sib)
        self.assertLess(e[0], 1024)
        self.e.wait_lens.append(e)
        # not the estimate's ~30K (the slot count, older than STRATA_YIELD_BY_EST, still counts the park slot's part)
        self.assertGreater(self.e._entry_new(e), 8192)
        running = list(range(900000, 960000))
        self.e.progress = (8000, len(running))
        self.assertFalse(self.e._shorter_waiting(len(running), running))

    def test_an_aborted_read_cuts_until_a_read_of_the_same_start_completes(self):
        cold = list(range(400000, 455000))
        rec, ch = self.admit(cold)
        retry = cold + list(range(600000, 600100))     # a client's retry after a timeout
        e = self.entry(retry)
        with self.e.slot_cv:
            self.e._est_read_end(rec, False, ch)        # cancelled before its first token
        self.assertEqual(self.e._entry_new(e), len(retry))
        rec2, ch2 = self.admit(retry)
        with self.e.slot_cv:
            self.e._est_read_end(rec2, True, ch2)       # the retry's read completed: the start is read now
        self.assertFalse(self.e.est_aborted)
        self.est.note(retry, ch2, end=True)             # (its prompt + output, as the request ends)
        e2 = self.entry(retry + list(range(1, 51)))
        self.assertLessEqual(self.e._entry_new(e2), 50 + 256)

    def test_a_completed_read_sharing_only_an_aborted_reads_start_advances_it(self):
        """Review: a read that completes sharing only the first blocks of an aborted one reads those, not the rest -
        the aborted read keeps cutting from where the two part (it is dropped only once its last block is read)."""
        cold = list(range(400000, 455000))
        rec, ch = self.admit(cold)
        with self.e.slot_cv:
            self.e._est_read_end(rec, False, ch)        # a cold 55K read cancelled before its first token
        other = cold[:2000] + list(range(900000, 901000))
        rec2, ch2 = self.admit(other)
        with self.e.slot_cv, mock.patch.object(server, "YIELD_EST_GRID", 0):
            self.e._est_read_end(rec2, True, ch2)       # a request sharing its first 2,000 tokens completed
        self.assertEqual([(a.reused, a.k) for a in self.e.est_aborted], [(1792, 7)])   # 7 whole blocks read
        retry = cold + list(range(600000, 600100))
        with mock.patch.object(server, "YIELD_EST_GRID", 0):
            self.assertEqual(self.e._entry_new(self.entry(retry)), len(retry) - 1792)   # (not 316)
        self.est.note(cold[:2000] + [1, 2, 3], None)    # (more of it known again does not lift the cut)
        self.assertEqual(self.e._entry_new(self.entry(retry)), len(retry) - 1792)

    def test_aborted_reads_beyond_the_limit_are_dropped_with_a_log_line(self):
        with mock.patch.object(server, "YIELD_EST_ABORTED_MAX", 2), mock.patch("builtins.print") as pr:
            for i in range(3):
                rec, ch = self.admit(list(range(1000000 * (i + 1), 1000000 * (i + 1) + 3000)))
                with self.e.slot_cv:
                    self.e._est_read_end(rec, False, ch)
        self.assertEqual(len(self.e.est_aborted), 2)
        self.assertEqual(self.e.est_aborted_dropped, 1)
        self.assertTrue(any("yield-by-est: aborted read" in str(c) for c in pr.call_args_list))

    def test_the_cached_count_follows_the_reads(self):
        """_entry_new's cache key includes the reads that cut the credit: a read registered or ended recomputes it.
        A restart drops the credit (its estimate was made for the old process's caches)."""
        cold = list(range(400000, 455000))
        ch = self.est.note(cold, None)                  # noted (its EstRead below)
        sib = cold[:30000] + list(range(600000, 600200))
        with mock.patch.object(server, "YIELD_EST_GRID", 0):
            e = self.entry(sib)
        self.assertLessEqual(self.e._entry_new(e), 456)
        with self.e.slot_cv:
            rec = self.e._est_read_begin(0, ch)
        self.assertEqual(self.e._entry_new(e), len(sib))
        with mock.patch.object(self.e, "_new_tokens", side_effect=AssertionError("not cached")):
            self.assertEqual(self.e._entry_new(e), len(sib))
        with self.e.slot_cv:
            self.e._est_read_end(rec, True, ch)
        self.assertLessEqual(self.e._entry_new(e), 456)
        self.e.gen = 2                                  # a restart: neither its RAM cache nor the old reads exist
        self.assertEqual(self.e._entry_new(e), len(sib))
        e.held = None
        self.assertEqual(self.e._entry_new(e), len(sib))

    def test_without_admit_by_new_the_old_numbers(self):
        conv = self.SYS + list(range(200000, 300000))
        self.est.note(conv, None, end=True)
        warm = conv + list(range(500000, 503000))
        e = self.entry(warm)
        self.e.slot_held[1] = conv[:50000]
        with mock.patch.object(server, "ADMIT_BY_NEW", False):
            self.assertEqual(self.e._entry_new(e), len(warm) - 50000)
        e.held = None
        with mock.patch.object(server, "YIELD_BY_EST", False):
            self.assertEqual(self.e._entry_new(e), len(warm) - 50000)
        e.held = None
        self.assertLessEqual(self.e._entry_new(e), 3256)
        # an entry with no credit (a paused read, the running read's own, one without an estimate) as before
        self.assertEqual(self.e._entry_new(W(len(warm), 0.0, False, ids=warm)), len(warm) - 50000)
        # one without block hashes gets none either (they are never hashed under slot_cv)
        self.assertEqual(self.e._entry_new(W(e[0], 0.0, True, total=len(warm), ids=warm, credit=e.credit,
                                             est_gen=1)), len(warm) - 50000)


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


class YieldByEstService(FakeEngineCase):
    """STRATA_YIELD_BY_EST over HTTP with the fake engine (STRATA_ADMIT_BY_NEW on): a follow-up whose head only the
    estimate knows (no slot holds it - the RAM cache's case) is given way to; a request sharing the start of the read
    in progress is not, although the estimate (noted as that read was sent) calls it short."""

    def start(self, slots, *a, **kw):
        with mock.patch("serve.test_parallel.FAKE_BATCH", FAKE_YIELD):
            super().start(slots, *a, **kw)

    def setUp(self):
        # (600: the follow-up's ~460 new tokens - the estimate counts whole 256-token blocks - and the sibling's ~270)
        patches = [mock.patch.object(server, "YIELD_SHORT", 600), mock.patch.object(server, "YIELD_MIN_LEFT", 256),
                   mock.patch.object(server, "YIELD_RETRY_S", 0.05), mock.patch.object(server, "ADMIT_BY_NEW", True),
                   mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192),
                   mock.patch.object(server, "ADMIT_MAX_WAIT_S", 45.0), mock.patch.object(server, "YIELD_BY_EST", True),
                   # (the follow-up here is a new message after the first turn's text, not a continuation of its
                   # prompt + reply: it parts from that mid-way, so no STRATA_YIELD_EST_GRID deduction here)
                   mock.patch.object(server, "YIELD_EST_GRID", 0)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def yields(self):
        return [x for x in self.log.read_text().splitlines() if x.startswith("YIELD ")]

    def warm_follow_up(self):
        """A first turn ends; its slot is overwritten (cleared here: the engine's RAM cache keeps it) -> the next text."""
        first = "conv " * 300
        self.assertEqual(self.chat(first, max_tokens=16)["choices"][0]["message"]["content"], "ok, done.")
        with self.engine.slot_cv:
            for b in range(self.engine.batch):
                self.engine.slot_held[b] = []
        return first + "more " * 40

    def test_a_warm_follow_up_is_given_way_to(self):
        self.start(4, says_groups=2, more=["--read-yield", "2"])
        follow = self.warm_follow_up()
        long_q = "long " * 600
        res = self.race(long_q, follow)
        self.assertEqual(res[long_q][0], "ok, done.")
        self.assertEqual(res[follow][0], "ok, done.")
        self.assertTrue(self.yields(), self.log.read_text())
        self.assertLess(res[follow][1], res[long_q][1] - 0.3, res)
        self.assertFalse(self.engine.__dict__.get("est_reads"))      # every request ended: none still counts
        self.assertFalse(any(self.engine.slot_busy))

    def test_off_the_warm_follow_up_waits(self):
        self.start(4, says_groups=2, more=["--read-yield", "2"])
        with mock.patch.object(server, "YIELD_BY_EST", False):
            follow = self.warm_follow_up()
            long_q = "long " * 600
            res = self.race(long_q, follow)
        self.assertEqual(res[follow][0], "ok, done.")
        self.assertFalse(self.yields(), self.log.read_text())

    def test_the_restore_points_are_marked_after_a_read_to_its_end_only(self):
        """Review: generate_batched's finally marks a request's checkpoints - a max_tokens 1 warm-up too, with the
        engine's own reused count and ckpt=0 for "strata_checkpoint": false - but not for a read cancelled before its
        first token, nor after the engine process changed."""
        self.start(4, says_groups=2)
        est = self.engine._admit_estimate()
        calls = []
        real = self.engine._restore_points

        def rp(ids, ckpt=True, reused=0):
            calls.append((len(ids), ckpt, reused))
            return real(ids, ckpt, reused)

        def run(text, max_new, sampling, cancel_in=None):
            cancel = threading.Event()
            t = threading.Timer(cancel_in, cancel.set) if cancel_in is not None else None
            if t:
                t.start()
            out = [x for x in self.engine.generate(list(text.encode()), max_new, sampling, cancel) if x is not None]
            if t:
                t.cancel()
            return out

        with mock.patch.object(self.engine, "_restore_points", side_effect=rp):
            run("warm " * 40, 1, {})
            self.assertEqual(calls, [(200, True, 0)])                  # (the engine's count: the fake reads all)
            run("probe " * 40, 1, {"strata_checkpoint": False})
            self.assertEqual(calls[-1], (240, False, 0))
            del calls[:]
            self.assertEqual(run("long " * 600, 16, {}, cancel_in=0.3), [])   # cancelled while its prompt is read
            self.assertEqual(calls, [])
            real_note = est.note

            def note(*a, **kw):                                        # the engine process changes under it
                est.gen = object()
                return real_note(*a, **kw)

            with mock.patch.object(est, "note", side_effect=note):
                run("other " * 40, 1, {})
            self.assertEqual(calls, [])

    def test_a_request_sharing_the_running_reads_start_is_not_given_way_to(self):
        self.start(4, says_groups=2, more=["--read-yield", "2"])
        long_q = "long " * 600
        sib = "long " * 560 + "tail"
        res = self.race(long_q, sib)
        self.assertEqual(res[long_q][0], "ok, done.")
        self.assertEqual(res[sib][0], "ok, done.")
        self.assertFalse(self.yields(), self.log.read_text())
        self.assertFalse(self.engine.__dict__.get("est_reads"))
        self.assertFalse(any(self.engine.slot_busy))


# BDROP (INFO drop_park=1): the fake engine with --drop-park says it and answers BDROP <slot> <tokens> (log: BDROP <slot>
# <tokens> dropped|kept); --model-parts keeps the engine's BSlot::partial rule - a slot holding a part a read left there
# refuses a BYIELD from another read (YIELDNO later) until an admission there (BGEN <slot>), a resume naming it
# (yslot=) or a BDROP of that length; --yield-pause S waits S seconds between taking a BYIELD and its YIELDED line
FAKE_DROP = FAKE_YIELD.replace(
    "refused_once = []",
    "refused_once = []\n"
    'DROPP = "--drop-park" in args\n'
    'MODEL = "--model-parts" in args\n'
    'PAUSE = float(args[args.index("--yield-pause") + 1]) if "--yield-pause" in args else 0.0\n'
    "parts = {}").replace(
    '(f" read_yield=1 yield_row={RY}" if RY else ""), flush=True)',
    '(f" read_yield=1 yield_row={RY}" if RY else "") + (" drop_park=1" if DROPP else ""), flush=True)').replace(
    """    if line.startswith("BYIELD "):
        continue""",
    """    if DROPP and line.startswith("BDROP "):
        f = line.split()
        b, q = int(f[1]), int(f[2]) if len(f) > 2 else -1
        hit = b in parts and b not in active and (q < 0 or parts[b] == q)
        if hit:
            del parts[b]
        if log:
            log.write(f"BDROP {b} {q} {'dropped' if hit else 'kept'}\\n"); log.flush()
        continue
    if line.startswith("BYIELD "):
        continue""").replace(
    """        pb = bytes(int(x) & 255 for x in ids)
        mark = """,
    """        if MODEL:                             # an admission resets its slot; a resume takes its part back
            if slot is not None:
                parts.pop(slot, None)
            for x in f:
                if x.startswith("yslot="):
                    parts.pop(int(x[6:]), None)
        pb = bytes(int(x) & 255 for x in ids)
        mark = """).replace(
    "if RY and (ys % RY != RY - 1 or (NOFIRST and not refused_once)):",
    "if RY and (ys % RY != RY - 1 or (NOFIRST and not refused_once) or (MODEL and ys in parts and ys != slot)):").replace(
    """        if given:
            if log:
                log.write(f"YIELD {given[0]} {given[1]}\\n"); log.flush()
""",
    """        if given:
            if log:
                log.write(f"YIELD {given[0]} {given[1]}\\n"); log.flush()
            if PAUSE:
                time.sleep(PAUSE)
            if MODEL:
                parts[given[0]] = given[1]
""")


class DropParkService(FakeEngineCase):
    """BDROP: a read that gave way and whose request then ended without going on from its part (a cancel, a client that
    left, an error) gives the part up, so the slot takes a BYIELD again (production 2026-11-30: slot 11 refused 1,059
    of them).  An engine without INFO drop_park=1 never gets the line."""

    def start(self, slots, *a, **kw):
        with mock.patch("serve.test_parallel.FAKE_BATCH", FAKE_DROP):
            super().start(slots, *a, **kw)

    def setUp(self):
        for x in ("drop_park=1", "BDROP", "MODEL and ys in parts", "PAUSE", "parts.pop(slot"):
            self.assertIn(x, FAKE_DROP)
        patches = [mock.patch.object(server, "YIELD_SHORT", 200), mock.patch.object(server, "YIELD_MIN_LEFT", 256),
                   mock.patch.object(server, "YIELD_RETRY_S", 0.05)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def lines(self, prefix):
        return [x.split() for x in self.log.read_text().splitlines() if x.startswith(prefix)] if self.log.exists() else []

    def wait_for(self, prefix, timeout=20.0):
        end = time.time() + timeout
        while time.time() < end:
            got = self.lines(prefix)
            if got:
                return got
            time.sleep(0.01)
        self.fail(f"no {prefix!r} line: {self.log.read_text() if self.log.exists() else ''}")

    def wait_free(self, timeout=10.0):
        end = time.time() + timeout
        while time.time() < end and any(self.engine.slot_busy):
            time.sleep(0.02)
        self.assertFalse(any(self.engine.slot_busy), self.engine.slot_busy)

    def short_beside(self, delay=0.15):
        out = {}

        def go():
            time.sleep(delay)
            out["short"] = self.chat("short", max_tokens=16)["choices"][0]["message"]["content"]
        t = threading.Thread(target=go)
        t.start()
        return t, out

    def cancelled_after_yield(self, text="long " * 600):
        """A long read gives way to a short one; its request is cancelled as it does (in the fake's --yield-pause:
        before the YIELDED line is read, so it never goes on from the part) -> the YIELD line's (slot, tokens)."""
        cancel, res = threading.Event(), {}

        def long_one():
            try:
                res["out"] = list(self.engine.generate(list(text.encode()), 16, {}, cancel))
            except Exception as e:          # (said in the assertion below)
                res["err"] = e
        a = threading.Thread(target=long_one)
        a.start()
        t, out = self.short_beside()
        y = self.wait_for("YIELD ")[0]
        cancel.set()
        a.join(30)
        t.join(30)
        self.assertEqual(out.get("short"), "ok, done.", out)
        self.assertNotIn("err", res)
        self.wait_free()
        return int(y[1]), int(y[2])

    def again(self):
        """The production case after the orphan: another long read gives way while a short one waits."""
        long_q = "again " * 500
        t, out = self.short_beside()
        r = self.chat(long_q, max_tokens=16)["choices"][0]["message"]["content"]
        t.join(30)
        self.assertEqual(r, "ok, done.")
        self.assertEqual(out.get("short"), "ok, done.", out)

    def test_a_cancelled_paused_read_gives_its_park_up(self):
        # 2 slots, k = 2: the only top row (slot 1) is the park; the retry's read gives way into it again
        self.start(2, says_groups=1, more=["--read-yield", "2", "--drop-park", "--model-parts", "--yield-pause", "0.5"])
        ys, q = self.cancelled_after_yield()
        self.assertEqual(ys, 1)
        self.assertIn(["BDROP", str(ys), str(q), "dropped"], self.lines("BDROP "))
        self.assertNotIn(ys, self.engine._yield_refused())
        self.again()
        # the retry's read gave way into slot 1 again (the fake reads a resumed prompt from its start: it may again)
        self.assertGreaterEqual(len(self.lines("YIELD ")), 2, self.log.read_text())
        self.assertEqual(self.lines("YIELD ")[1][1], "1", self.log.read_text())
        self.assertFalse(self.lines("YIELDNO"), self.log.read_text())

    def test_an_old_engine_gets_no_bdrop(self):
        # the same without INFO drop_park=1: no line (an old engine would answer ERR unknown), and the orphan stays:
        # the next BYIELD into the slot is refused, as in production
        self.start(2, says_groups=1, more=["--read-yield", "2", "--model-parts", "--yield-pause", "0.5"])
        self.assertNotIn("drop_park", self.engine.info)
        self.cancelled_after_yield()
        self.assertFalse(self.lines("BDROP"), self.log.read_text())
        self.again()
        self.assertTrue(self.lines("YIELDNO 1"), self.log.read_text())

    def test_a_client_that_leaves_before_the_yielded_line(self):
        """Review: the client leaves (GeneratorExit through gen.close()) between the BYIELD and its YIELDED line: the
        finally block's drain reads YIELDED, and the part left in the solo leg's reserved slot is given up."""
        self.start(2, says_groups=1, more=["--read-yield", "2", "--drop-park", "--model-parts", "--yield-pause", "0.8"])
        gen = self.engine.generate(list(("long " * 600).encode()), 16, {}, threading.Event())
        t, out = self.short_beside()
        closed = False
        for _ in gen:
            time.sleep(0.1)                 # (behind the PP lines: the YIELDED line is not read yet when it leaves)
            if self.lines("YIELD "):
                gen.close()
                closed = True
                break
        self.assertTrue(closed, self.log.read_text())
        t.join(30)
        self.assertEqual(out.get("short"), "ok, done.", out)
        y = self.lines("YIELD ")[0]
        self.assertIn(["BDROP", y[1], y[2], "dropped"], self.lines("BDROP "))
        self.wait_free()
        self.again()
        self.assertFalse(self.lines("YIELDNO"), self.log.read_text())

    def test_a_client_that_leaves_an_admission_before_the_yielded_line(self):
        """As above for a read admitted into a batch slot beside a decoding one (k = 2, 4 slots): the part waits in
        `park` (a top row) or in its own slot when that is one."""
        self.start(4, says_groups=2, more=["--read-yield", "2", "--drop-park", "--model-parts", "--yield-pause", "0.8"])
        bg = threading.Thread(target=lambda: self.chat("LONGREPLY background", max_tokens=60))
        bg.start()
        time.sleep(0.05)
        gen = self.engine.generate(list(("long " * 600).encode()), 16, {}, threading.Event())
        t, out = self.short_beside()
        for _ in gen:
            time.sleep(0.1)
            if self.lines("YIELD "):
                gen.close()
                break
        t.join(30)
        bg.join(30)
        self.assertEqual(out.get("short"), "ok, done.", out)
        self.assertTrue(self.lines("BGEN "), self.log.read_text())
        y = self.lines("YIELD ")[0]
        self.assertIn(["BDROP", y[1], y[2], "dropped"], self.lines("BDROP "))
        self.wait_free()

    def test_a_read_cancelled_after_giving_way_in_its_own_slot(self):
        """Review: k = 1 (any slot keeps a part): a read admitted beside a decoding one gives way into its own slot and
        is cancelled while paused - its own slot's part is given up too (not only `park`)."""
        self.start(3, more=["--read-yield", "1", "--drop-park", "--model-parts", "--yield-pause", "0.5"])
        bg = threading.Thread(target=lambda: self.chat("LONGREPLY background", max_tokens=60))
        bg.start()
        time.sleep(0.05)
        ys, q = self.cancelled_after_yield()
        bg.join(30)
        admitted = [x for x in self.lines("BGEN ") if int(x[2]) > 2600]
        self.assertTrue(admitted and admitted[0][1] == str(ys), self.log.read_text())   # (its own slot)
        self.assertIn(["BDROP", str(ys), str(q), "dropped"], self.lines("BDROP "))

    def test_a_solo_read_cancelled_after_giving_way_in_its_own_slot(self):
        self.start(2, more=["--read-yield", "1", "--drop-park", "--model-parts", "--yield-pause", "0.5"])
        ys, q = self.cancelled_after_yield()
        self.assertIn(["BDROP", str(ys), str(q), "dropped"], self.lines("BDROP "))

    def test_a_resumed_read_drops_nothing(self):
        # the usual case: the part is taken back (BGEN yslot=), the end's BDROP finds nothing of it
        self.start(4, says_groups=2, more=["--read-yield", "2", "--drop-park", "--model-parts"])
        t, out = self.short_beside()
        r = self.chat("long " * 600, max_tokens=16)["choices"][0]["message"]["content"]
        t.join(30)
        self.assertEqual((r, out.get("short")), ("ok, done.", "ok, done."))
        self.assertTrue(self.lines("YIELD "), self.log.read_text())
        drops = self.lines("BDROP ")
        self.assertTrue(drops and all(d[3] == "kept" for d in drops), self.log.read_text())
        self.assertFalse(self.lines("YIELDNO"), self.log.read_text())
        self.wait_free()

    def test_restart_forgets_drop_park(self):
        e = engine(2, {"drop_park": 1, "mrope_slots": 1, "read_yield": 1})
        e.spawn = ()
        with mock.patch.object(StrataEngine, "close"), \
                mock.patch.object(StrataEngine, "__init__", lambda self, *a: setattr(self, "info", {"read_yield": 1})):
            e.restart(tries=1)
        self.assertNotIn("drop_park", e.info)
        self.assertNotIn("mrope_slots", e.info)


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
