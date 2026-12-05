"""serve/test_admit_est.py - STRATA_ADMIT_BY_NEW=1: the admission order by estimated NEW tokens (serve/admit_est.py,
StrataEngine._take_control / _admit_next / _shorter_waiting / generate_batched; no GPU).

    python -m unittest serve.test_admit_est -v
"""
from __future__ import annotations

import contextlib
import io
import json
import queue
import random
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as server  # noqa: E402
from serve.admit_est import BLOCK, AdmitEstimate, chain  # noqa: E402
from serve import test_admit_order  # noqa: E402
from serve.test_image_alone import engine_without_process, until  # noqa: E402


def toks(n, seed):
    r = random.Random(seed)
    return [r.randrange(150000) for _ in range(n)]


class Chain(unittest.TestCase):
    def test_whole_blocks_only_and_deterministic(self):
        ids = toks(3 * BLOCK + 17, 1)
        self.assertEqual(len(chain(ids)), 3)
        self.assertEqual(chain(ids), chain(list(ids)))
        self.assertEqual(chain(ids[:BLOCK - 1]), [])

    def test_a_chain_covers_everything_before(self):
        a, b = toks(2 * BLOCK, 2), toks(2 * BLOCK, 2)
        b[5] += 1                                       # differs in block 0: every later hash differs too
        ca, cb = chain(a), chain(b)
        self.assertNotEqual(ca[0], cb[0])
        self.assertNotEqual(ca[1], cb[1])
        c = a[:BLOCK] + toks(BLOCK, 3)                  # same block 0, different block 1
        self.assertEqual(chain(c)[0], ca[0])
        self.assertNotEqual(chain(c)[1], ca[1])

    def test_extending_a_prefix_equals_hashing_it_all(self):
        p = toks(5 * BLOCK + 100, 4)
        full = p + toks(3 * BLOCK, 5)
        self.assertEqual(chain(full, prefix=chain(p)), chain(full))

    def test_numpy_like_ints_hash_as_ints(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        ids = toks(2 * BLOCK, 6)
        self.assertEqual(chain(np.array(ids, dtype=np.int64)), chain(ids))


class Estimate(unittest.TestCase):
    def test_a_cold_prompt_is_all_new(self):
        est = AdmitEstimate()
        p = toks(11000, 7)
        r, new, ch = est.estimate(p)
        self.assertEqual((r, new, len(ch)), (0, 11000, 11000 // BLOCK))

    def test_a_follow_up_is_its_new_part(self):
        """Turn 1 (11K prompt + its reply) noted at its end: turn 2 = all of that + ~4K new reads ~4K."""
        est = AdmitEstimate()
        p1 = toks(11000, 8)
        _, _, ch1 = est.estimate(p1)
        est.note(p1, ch1)                               # admitted: its read began
        reply = toks(300, 9)
        est.note(p1 + reply, ch1)                       # ended
        p2 = p1 + reply + toks(4100, 10)
        r, new, _ = est.estimate(p2)
        self.assertEqual(r, (11300 // BLOCK) * BLOCK)
        self.assertLess(new, 4100 + BLOCK)
        self.assertGreaterEqual(new, 4100)

    def test_a_rewritten_reply_still_reuses_the_prompt(self):
        """The template renders the reply differently next turn (thinking dropped): the prompt's blocks still count."""
        est = AdmitEstimate()
        p1 = toks(8000, 11)
        est.note(p1 + toks(500, 12))
        p2 = p1 + toks(3000, 13)
        r, new, _ = est.estimate(p2)
        self.assertEqual(r, (8000 // BLOCK) * BLOCK)

    def test_a_change_early_on_counts_from_there(self):
        est = AdmitEstimate()
        p = toks(10 * BLOCK, 14)
        est.note(p)
        q = list(p)
        q[3 * BLOCK + 7] ^= 1                           # block 3 differs
        self.assertEqual(est.estimate(q)[0], 3 * BLOCK)

    def test_the_same_prompt_again_reads_at_least_one_token(self):
        est = AdmitEstimate()
        p = toks(4 * BLOCK, 15)
        est.note(p)
        r, new, _ = est.estimate(p)
        self.assertEqual((r, new), (4 * BLOCK - 1, 1))
        self.assertEqual(est.estimate([])[:2], (0, 0))

    def test_bounded_and_the_least_recently_used_goes(self):
        est = AdmitEstimate(max_blocks=40)
        old, recent = toks(20 * BLOCK, 16), toks(20 * BLOCK, 17)
        est.note(old)
        est.note(recent)
        self.assertEqual(est.estimate(old + [1])[0], 20 * BLOCK)     # touched now: `recent` is the older one
        est.note(toks(10 * BLOCK, 18))                          # 10 blocks more: 10 of `recent`'s go
        self.assertEqual(len(est.known), 40)
        self.assertEqual(est.estimate(old + [1])[0], 20 * BLOCK)
        # its start was entered last (deepest first), so its deepest blocks went and its start is still known
        self.assertEqual(est.estimate(recent)[0], 10 * BLOCK)
        self.assertEqual(est.stats()["dropped"], 10)

    def test_restore_points_inside_a_block_are_compared_token_by_token(self):
        """mark(): a checkpoint at any token (the turn boundary 25 tokens into a partial block) counts for a prompt
        that starts with every token up to it - not one that parts from it in that block; the deepest one wins."""
        est = AdmitEstimate()
        p = toks(10580, 20)
        est.note(p)
        est.mark(p, [3000, 10555, 0, 10580, 99999])       # (0 and from the prompt's end on: no checkpoint)
        same = p[:10555] + toks(4436, 21)
        r, _, ch = est.estimate(same)
        self.assertEqual(r, 41 * BLOCK)
        self.assertEqual(est.restorable(same, ch, r), 10555)
        part = p[:10554] + toks(4437, 22)
        r, _, ch = est.estimate(part)
        self.assertEqual(est.restorable(part, ch, r), 3000)
        early = p[:2999] + toks(5000, 23)
        r, _, ch = est.estimate(early)
        self.assertEqual(est.restorable(early, ch, r), 0)
        self.assertEqual(est.restorable(p[:10555], chain(p[:10555]), 41 * BLOCK), 3000)   # (one token is read)
        self.assertEqual(est.stats()["points"], 2)
        est.clear()
        self.assertEqual(est.restorable(same, ch, r), 0)

    def test_restore_points_are_bounded(self):
        est = AdmitEstimate(max_blocks=64)                     # max_ends: 64 prefixes with points
        for i in range(100):
            p = toks(600, 100 + i)
            est.mark(p, [300])
        self.assertEqual(len(est.points), 64)

    def test_memory_and_time_stay_small(self):
        """A few MB for the default 65536 blocks, and a 100K-token prompt estimated in milliseconds."""
        est = AdmitEstimate()
        for i in range(70):                                    # 70 conversations of 900 blocks: over the bound
            est.note(list(range(i << 24, (i << 24) + 900 * BLOCK)))
        self.assertLessEqual(len(est.known), 65536)
        size = sys.getsizeof(est.known) + sum(sys.getsizeof(k) for k in est.known)
        self.assertLess(size, 10 * 1024 * 1024, size)
        p = toks(100_000, 19)
        t0 = time.perf_counter()
        est.estimate(p)
        self.assertLess(time.perf_counter() - t0, 0.25)


class OrderByNew(test_admit_order.AdmitOrderTest):
    """_admit_next and the #656 give-way with estimated new tokens (the entries generate_batched makes)."""
    # (AdmitOrderTest's own tests run in serve.test_admit_order)
    test_short_first_puts_the_chat_before_the_agent_reads = test_a_long_request_that_waited_too_long_goes_first = None
    test_off_by_default = test_a_continuation_is_not_held_back = None
    test_entries_keep_the_upstream_layout = test_unset_switches_leave_the_order_alone = None
    test_a_paused_read_lets_every_short_one_go_first = None

    def ranked(self, est, prompt):
        _, new, _ = est.estimate(prompt)
        return new

    def test_follow_ups_go_before_cold_reads(self):
        """The bench's case: cold 11K first turns queued, then 15K follow-ups whose first 11K the engine holds.  By
        total every one is long (FIFO); by new tokens the follow-ups (~4K) are short and go first."""
        est = AdmitEstimate()
        convs = [toks(11000, 30 + i) for i in range(2)]
        for p in convs:
            est.note(p + toks(250, 40))
        cold = [self.ranked(est, toks(11000, 50 + i)) for i in range(2)]
        follow = [self.ranked(est, p + toks(250, 40) + toks(4000, 60)) for p in convs]
        self.assertTrue(all(c > 8192 for c in cold) and all(f <= 8192 for f in follow), (cold, follow))
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192), mock.patch.object(server, "ADMIT_MAX_WAIT_S", 45.0):
            order = self.queue(("cold1", cold[0]), ("cold2", cold[1]), ("fu1", follow[0]), ("fu2", follow[1]))
        self.assertEqual(order, ["fu1", "fu2", "cold1", "cold2"])

    def test_a_cold_read_that_waited_the_limit_goes_first(self):
        """The max-wait guard still holds: no cold read is starved by a stream of follow-ups."""
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192), mock.patch.object(server, "ADMIT_MAX_WAIT_S", 0.3):
            self.assertTrue(self.e.ctl.acquire(timeout=1))
            self.take("cold", 11000, new=True, total=11000)
            self.until(lambda: self.e.waiting == 1)
            time.sleep(0.5)                             # past the limit
            self.take("fu", 4100, new=True, total=15400)
            self.until(lambda: self.e.waiting == 2)
            self.e.ctl.release()
            self.until(lambda: len(self.order) == 2, s=15.0)
        self.assertEqual(self.order, ["cold", "fu"])

    def test_the_entries_keep_both_lengths(self):
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192), mock.patch.object(server, "ADMIT_BY_NEW", True):
            self.assertTrue(self.e.ctl.acquire(timeout=1))
            self.take("fu", 4100, new=True, total=15400)
            self.until(lambda: self.e.waiting == 1)
            c = self.e.load_counts()
            self.e.ctl.release()
            self.until(lambda: len(self.order) == 1)
        self.assertEqual([(w["total"], w["est_new"]) for w in c["admit_by_new"]], [(15400, 4100)])

    def test_give_way_compares_new_tokens(self):
        """#656: a cold 11K read gives way to a waiting follow-up of 4K new (15K total); by total it would not."""
        e = engine_without_process(4)
        with e.slot_cv:
            e.wait_lens.append(server.WaitEntry(4100, time.monotonic(), True, total=15400))
        self.assertTrue(e._shorter_waiting(11000))      # by new tokens: 4100 * 2 <= 11000
        with e.slot_cv:
            e.wait_lens[:] = [server.WaitEntry(15400, time.monotonic(), True, total=15400)]
        self.assertFalse(e._shorter_waiting(11000))     # by total (STRATA_ADMIT_BY_NEW off): no


class SlotsBusy(unittest.TestCase):
    """Every slot busy (the normal case under load): a request that got the control lines gives them back while it
    waits for a slot and asks again - by its estimate and with its first arrival time, not by its total length."""

    def test_a_follow_up_keeps_its_rank_while_it_waits_for_a_slot(self):
        e = engine_without_process(2)
        e.slot_order = [0, 1]
        e.slot_busy = [True, True]
        e.slot_held = [[], []]
        e.slot_used, e.slot_live = [0.0, 0.0], [None, None]   # (v0.2.28's generate_batched reads them as it ends)
        e.slot_claims = {0, 1}                          # (owned: not reaped as #1603 orphans)
        e.slot_q = [queue.Queue(), queue.Queue()]
        e._note_where = lambda *a, **k: None
        conv = toks(11000, 70) + toks(250, 71)
        cancels = []

        def run(prompt):
            c = __import__("threading").Event()
            cancels.append(c)

            def go():
                try:
                    for _ in e.generate_batched(prompt, 16, {}, c):
                        pass
                except Exception:
                    import traceback
                    traceback.print_exc(file=sys.__stderr__)
            __import__("threading").Thread(target=go, daemon=True).start()

        out = io.StringIO()
        with mock.patch.object(server, "ADMIT_BY_NEW", True), mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192), \
                mock.patch.object(server, "ADMIT_MAX_WAIT_S", 45.0), contextlib.redirect_stdout(out):
            e._admit_estimate().note(conv)
            try:
                t0 = time.monotonic()
                run(toks(11000, 72))                    # cold, first
                time.sleep(0.05)
                run(conv + toks(4000, 73))              # follow-up, after it
                self.assertTrue(until(lambda: e.admitting == 2, 10))   # both had the lines, both wait for a slot
                self.assertTrue(e.ctl.acquire(timeout=5))   # (held: both ask again and queue up)
                try:
                    until(lambda: len(e.wait_lens) == 2, 5)
                    with e.slot_cv:
                        ents = [(x[0], x[1], x[2], x.total) for x in e.wait_lens]
                    c = e.load_counts()                 # /v1/load: each counted once (in `admitting`)
                finally:
                    e.ctl.release()
                self.assertEqual(len(ents), 2, ents)
                self.assertEqual((c["waiting"], c["admitting"], c["resuming"]), (0, 2, 2), c)
                ents.sort(key=lambda x: x[1])
                cold, fu = ents
                self.assertEqual((cold[0], cold[3]), (11000, 11000))
                self.assertLessEqual(fu[0], 4000 + 250 + BLOCK)  # by its estimate, not 15K
                self.assertEqual(fu[3], 15250)
                self.assertTrue(cold[2] and fu[2])
                self.assertLess(fu[1] - t0, 1.0)        # its first arrival, kept
                with e.slot_cv:
                    self.assertEqual(e._admit_next().total, 15250)   # the follow-up takes the lines first
            finally:
                for c in cancels:
                    c.set()
                time.sleep(1.2)
        self.assertNotIn("[strata] admit: total", out.getvalue())   # nothing was read: no admission line


class Switch(unittest.TestCase):
    def test_off_unless_asked(self):
        if "STRATA_ADMIT_BY_NEW" not in __import__("os").environ:
            self.assertFalse(server.ADMIT_BY_NEW)
        e = engine_without_process(2)
        with mock.patch.object(server, "ADMIT_BY_NEW", False):
            self.assertIsNone(e._admit_estimate())
            self.assertNotIn("admit_by_new", e.load_counts())

    def test_defaults_when_on(self):
        self.assertEqual(server.admit_env({"STRATA_ADMIT_BY_NEW": "1"}), (8192, True, 45.0, 65536))
        self.assertEqual(server.admit_env({"STRATA_ADMIT_BY_NEW": "1", "STRATA_ADMIT_SHORT_FIRST": "4096",
                                           "STRATA_ADMIT_MAX_WAIT_S": "60", "STRATA_ADMIT_EST_BLOCKS": "1000"}),
                         (4096, True, 60.0, 1000))
        self.assertEqual(server.admit_env({"STRATA_ADMIT_BY_NEW": "1", "STRATA_ADMIT_SHORT_FIRST": "0"})[0], 0)

    def test_unchanged_when_off(self):
        self.assertEqual(server.admit_env({}), (0, False, 30.0, 65536))
        self.assertEqual(server.admit_env({"STRATA_ADMIT_SHORT_FIRST": "8192"}), (8192, False, 30.0, 65536))
        self.assertEqual(server.admit_env({"STRATA_ADMIT_SHORT_FIRST": "x", "STRATA_ADMIT_MAX_WAIT_S": "0"}),
                         (0, False, 0.0, 65536))
        for v in ("nan", "inf", "-1", ""):              # as the old `_timeout_env(...) or 0.0`
            env = {"STRATA_ADMIT_MAX_WAIT_S": v}
            with mock.patch.dict(server.os.environ, env):
                old = server._timeout_env("STRATA_ADMIT_MAX_WAIT_S", 30.0) if v else 30.0
            new = server.admit_env(env)[2]
            self.assertTrue((old or 0.0) == new or (old != old and new != new), (v, old, new))

    def test_a_new_engine_process_starts_empty(self):
        e = engine_without_process(2)
        with mock.patch.object(server, "ADMIT_BY_NEW", True):
            est = e._admit_estimate()
            est.note(toks(4 * BLOCK, 20))
            self.assertIs(e._admit_estimate(), est)
            self.assertEqual(len(est.known), 4)
            e.gen += 1                                  # restart(): the engine's caches are gone
            self.assertIs(e._admit_estimate(), est)
            self.assertEqual(len(est.known), 0)


class EndToEnd(unittest.TestCase):
    """The real StrataEngine + Service with test_parallel's fake engine: a second turn is estimated from the first
    one's prompt + reply, one admission line each, /v1/load shows the estimator; replies are as without it."""

    def test_second_turn_estimate(self):
        from serve.test_parallel import ParallelService
        t = ParallelService("test_concurrent_requests_share_the_slots")
        out = io.StringIO()
        with mock.patch.object(server, "ADMIT_BY_NEW", True), mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192), \
                contextlib.redirect_stdout(out):
            t.start(2)
            try:
                first = "tell me " * 200                # ~1,600 byte tokens: several blocks
                body1 = [{"role": "user", "content": first}]
                r1 = t.chat(first)["choices"][0]["message"]["content"]
                self.assertEqual(r1, "ok, done.")
                body2 = body1 + [{"role": "assistant", "content": r1}, {"role": "user", "content": "and more " * 60}]
                req = server.urllib.request.Request(
                    t.base + "/v1/chat/completions",
                    data=json.dumps({"messages": body2, "max_tokens": 64, "reasoning_effort": "none"}).encode(),
                    headers={"Content-Type": "application/json"})
                with server.urllib.request.urlopen(req, timeout=60) as r:
                    r2 = json.loads(r.read().decode())["choices"][0]["message"]["content"]
                self.assertEqual(r2, "ok, done.")
                load = t.get("/v1/server_load")
            finally:
                t.tearDown()
        lines = [x for x in out.getvalue().splitlines() if "[strata] admit: total" in x]
        self.assertEqual(len(lines), 2, out.getvalue()[-3000:])
        self.assertIn("cached ~0)", lines[0])
        cached = int(lines[1].split("cached ~")[1].split(")")[0])
        self.assertGreaterEqual(cached, 1600 // BLOCK * BLOCK - BLOCK, lines)
        self.assertIn("admit_by_new", load)
        self.assertGreater(load["admit_by_new"]["cache"]["blocks"], 0)
        self.assertEqual(load["admit_by_new"]["waiting"], [])


if __name__ == "__main__":
    unittest.main()
