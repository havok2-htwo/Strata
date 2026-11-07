"""serve/test_prefix_diag.py - STRATA_PREFIX_DIAG=1: where a long prompt read parted from the recent prompts.

The fingerprints (block hashes, token digests, message starts), the line they give (the shared start to the token,
the request it was shared with, the template's role and section at the offset, never the text), the bounds on what is
kept, the opt-in, and the whole path: Service._run over the fake batch engine of test_parallel (solo and slot).

    python -m unittest serve.test_prefix_diag -v
"""
import contextlib
import io
import json
import threading
import unittest
import urllib.request
from unittest import mock

from serve.frontend import ChatTemplate
from serve.prefix_diag import PrefixDiag
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine
from serve import test_parallel

TOK = ByteTokenizer()
SECRET = "hunter2-PLEASE-NEVER-LOG"


def render(system_tools=("alpha", "beta", "gamma"), system="You are helpful.", turns=()):
    """A prompt as the chat template lays it out (ByteTokenizer ids): a system message with a tool list, then turns of
    (role, text) - role "tool" is a user message holding a tool response."""
    tools = "".join("\n" + json.dumps({"type": "function", "function": {"name": n}}) for n in system_tools)
    text = (f"<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>{tools}\n</tools>"
            f"\n\n{system}<|im_end|>\n")
    for role, body in turns:
        if role == "tool":
            text += f"<|im_start|>user\n<tool_response>\n{body}\n</tool_response><|im_end|>\n"
        elif role == "assistant":
            text += f"<|im_start|>assistant\n{body}<|im_end|>\n"
        else:
            text += f"<|im_start|>{role}\n{body}<|im_end|>\n"
    return TOK.encode(text + "<|im_start|>assistant\n", parse_special=True)


def long_turns(n=40, filler="x" * 300):
    out = []
    for i in range(n):
        out += [("user", f"question {i} {filler}"), ("assistant", f"<think>\nhm {i}\n</think>\n\nanswer {i} {filler}"),
                ("tool", f"result {i} {filler}")]
    return out


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class Fingerprints(unittest.TestCase):
    def test_the_shared_start_to_the_token(self):
        d = PrefixDiag(TOK, min_read=1)
        base = list(range(1, 3001))
        old = d.fingerprint(base)
        for cut in (0, 1, 255, 256, 257, 511, 512, 1000, 2999):
            new = list(base)
            new[cut] = 99999
            self.assertEqual(d.lcp(d.fingerprint(new), old), cut, cut)
        self.assertEqual(d.lcp(d.fingerprint(base + [7, 8, 9]), old), 3000)       # the old one is all its start
        self.assertEqual(d.lcp(d.fingerprint(base[:1300]), old), 1300)            # the new one is a start of it
        self.assertEqual(d.lcp(d.fingerprint([5]), d.fingerprint([])), 0)

    def test_the_old_requests_output_counts(self):
        d = PrefixDiag(TOK, min_read=1)
        old = d.fingerprint(list(range(1, 1001)), output=list(range(5000, 5300)))
        new = list(range(1, 1001)) + list(range(5000, 5100)) + [1, 2, 3]
        self.assertEqual(d.lcp(d.fingerprint(new), old), 1100)

    def test_no_token_ids_are_kept(self):
        d = PrefixDiag(TOK, min_read=1)
        e = d.fingerprint(TOK.encode(SECRET * 40))
        kept = bytes(e.digest.tobytes()) + b"".join(e.chain) + bytes(e.roles) + e.starts.tobytes()
        self.assertNotIn(SECRET.encode(), kept)
        self.assertFalse(hasattr(e, "ids"))

    def test_roles(self):
        d = PrefixDiag(TOK)
        p = render(turns=[("user", "hi"), ("assistant", "hello"), ("tool", "r")])
        e = d.fingerprint(p)
        self.assertEqual([("system", "user", "assistant", "tool", "other")[r] for r in e.roles],
                         ["system", "user", "assistant", "tool", "assistant"])


class Lines(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.d = PrefixDiag(TOK, min_read=2000, clock=self.clock)

    def test_a_changed_tool_list_is_named_and_no_text_is_logged(self):
        turns = long_turns()
        a = render(system_tools=("alpha" * 60, "beta" * 60, "gamma"), turns=turns)
        first = self.d.observe(a, TOK.encode("done"), reused=0, where=("slot", 5), finish="stop")
        self.assertTrue(first.endswith(": no earlier request held"), first)
        self.clock.t += 37
        b = render(system_tools=("alpha" * 60, "beta" * 60, "gamma-" + SECRET), turns=turns + [("user", SECRET)])
        line = self.d.observe(b, (), reused=0, where=("solo", None), finish="stop")
        self.assertIsNotNone(line)
        cut = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
        self.assertIn(f"read {len(b)} of {len(b)} (reused 0): shares {cut} tokens", line)
        self.assertIn("1 back of 1, 37 s ago", line)
        self.assertIn(f"{len(a)} prompt + 4 output, ran slot 5, finish stop, no images", line)
        self.assertIn(f"parts at {cut}: new system msg #0 +{cut} (tool list, tool #3), old system msg #0 +{cut}", line)
        self.assertIn(f"shared but not reused {cut}; kind=not-reused", line)   # the engine reused nothing of it
        self.assertNotIn(SECRET, line)
        self.assertNotIn("gamma", line)
        self.assertNotIn("alpha", line)

    def test_diverged_when_the_engine_reused_what_was_shared(self):
        turns = long_turns()
        a = render(turns=turns)
        self.d.observe(a, (), reused=0)
        b = render(system="You are helpful. Today is Tuesday.", turns=turns)
        cut = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
        line = self.d.observe(b, (), reused=cut - 10)
        self.assertIn("(after the tool list)", line)
        self.assertIn("shared but not reused 10; kind=diverged", line)
        line = self.d.observe(b, (), reused=4096)                  # back to a checkpoint
        self.assertIn(f"shares {len(b)} tokens", line)
        self.assertIn("kind=partly-reused", line)

    def test_a_dropped_thinking_parts_in_the_old_output(self):
        turns = long_turns(20)
        a = render(turns=turns)
        out = TOK.encode("<think>\nlong thoughts\n</think>\n\nthe answer<|im_end|>", parse_special=True)
        self.d.observe(a, out, reused=0)
        b = render(turns=turns + [("assistant", "the answer"), ("user", "next " + "y" * 3000)])
        line = self.d.observe(b, (), reused=len(a))
        self.assertIn(f"shares {len(a)} tokens", line)
        self.assertIn(f"parts at {len(a)}: new assistant msg #", line)
        self.assertIn("old its output +0", line)
        self.assertIn("kind=diverged", line)

    def test_the_best_match_among_several(self):
        turns = long_turns()
        a = render(turns=turns)
        self.d.observe(a, (), reused=0)                            # the conversation
        self.clock.t += 5
        self.d.observe(render(system_tools=("other",), turns=[("user", "z" * 3000)]), (), reused=0)   # another one
        self.clock.t += 5
        line = self.d.observe(a + TOK.encode("more" * 600), (), reused=0)
        self.assertIn(f"shares {len(a)} tokens with a request (2 back of 2, 10 s ago", line)
        self.assertIn("parts at %d: new assistant msg" % len(a), line)
        self.assertIn("old its end", line)

    def test_a_tool_response_and_a_tool_call(self):
        turns = long_turns(10)
        a = render(turns=turns + [("tool", "q" * 2600)])
        self.d.observe(a, (), reused=0)
        b = render(turns=turns + [("tool", "q" * 2500 + "CHANGED")])
        line = self.d.observe(b, (), reused=0)
        self.assertRegex(line, r"new tool msg #\d+ \+\d+ \(tool response #1\)")
        c = render(turns=turns + [("assistant", "<tool_call>\n" + "c" * 2400 + "</tool_call>")])
        self.d.observe(c, (), reused=0)
        d = render(turns=turns + [("assistant", "<tool_call>\n" + "c" * 2300 + "D</tool_call>")])
        self.assertRegex(self.d.observe(d, (), reused=0), r"new assistant msg #\d+ \+\d+ \(tool call #1\)")

    def test_short_reads_say_nothing_but_are_kept(self):
        a = render(turns=long_turns())
        self.assertIsNone(self.d.observe(a, (), reused=len(a) - 5))               # read 5 tokens
        self.assertIsNone(self.d.observe(a + [1, 2], (), reused=len(a)))           # read 2 tokens
        self.assertIsNone(self.d.observe(a, (), reused=0, prompt_read=100))        # the engine read 100 (a slot held it)
        self.assertEqual(len(self.d.entries), 3)
        self.assertEqual(self.d.lines, 0)

    def test_first_request_and_where_it_ran(self):
        line = self.d.observe(render(turns=long_turns()), (), reused=0)
        self.assertTrue(line.endswith(": no earlier request held"), line)
        self.assertEqual(PrefixDiag._ran(("alone", None)), "alone (image)")
        self.assertEqual(PrefixDiag._ran(None), "?")


class Bounds(unittest.TestCase):
    def test_keep_and_tokens(self):
        d = PrefixDiag(TOK, keep=3, max_tokens=10_000, min_read=10 ** 9)
        for i in range(10):
            d.observe([i] * 3000, ())
        self.assertEqual(len(d.entries), 3)
        self.assertLessEqual(d.tokens, 10_000)
        d.observe([1] * 50_000, ())                            # one bigger than the budget: kept alone
        self.assertEqual(len(d.entries), 1)
        self.assertEqual(d.tokens, 50_000)

    def test_off_by_default(self):
        self.assertIsNone(PrefixDiag.from_env(TOK, {}))
        self.assertIsNone(PrefixDiag.from_env(TOK, {"STRATA_PREFIX_DIAG": "0"}))
        d = PrefixDiag.from_env(TOK, {"STRATA_PREFIX_DIAG": "1", "STRATA_PREFIX_DIAG_MIN": "4096",
                                      "STRATA_PREFIX_DIAG_KEEP": "8", "STRATA_PREFIX_DIAG_TOKENS": "bad"})
        self.assertEqual((d.min_read, d.keep, d.max_tokens), (4096, 8, 8_000_000))
        with mock.patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("STRATA_PREFIX_DIAG", None)
            svc = Service(MockEngine(TOK, "ok"), TOK, ChatTemplate(test_parallel.Path(test_parallel.__file__).parent /
                                                                   "chat_template.jinja"))
        self.assertIsNone(svc.prefix_diag)

    def test_threads(self):
        d = PrefixDiag(TOK, keep=16, min_read=100)
        base = list(range(1, 2000))

        def work(k):
            for i in range(20):
                d.observe(base + [k, i] * 100, (), reused=0)
        ts = [threading.Thread(target=work, args=(k,)) for k in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(len(d.entries), 16)
        self.assertEqual(d.seq, 80)


class ServicePath(unittest.TestCase):
    """Service._run over the real StrataEngine and the fake batch engine (which reuses nothing)."""
    P = test_parallel.ParallelService           # its start / tearDown / chat (not its tests: they run in test_parallel)
    start, tearDown, chat = P.start, P.tearDown, P.chat

    def run_quiet(self, fn):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            fn()
        return [x for x in buf.getvalue().splitlines() if "prefix-diag" in x]

    def test_solo_then_a_full_read_of_the_same_start(self):
        self.start(2)
        self.svc.prefix_diag = PrefixDiag(TOK, min_read=40)
        text = "tell me " + "p" * 300
        said = self.run_quiet(lambda: (self.chat(text, max_tokens=8), self.chat(text + " and more", max_tokens=8)))
        self.assertEqual(len(said), 2, said)
        self.assertTrue(said[0].endswith("no earlier request held"), said[0])
        self.assertIn("ran solo", said[1])
        self.assertIn("kind=not-reused", said[1])
        self.assertIn("new user msg #", said[1])
        self.assertNotIn("ppp", " ".join(said))
        self.assertEqual(self.engine.diag_where(), None)        # (the request threads noted theirs, not this one)

    def test_a_request_in_a_slot_says_its_slot(self):
        self.start(2)
        self.svc.prefix_diag = PrefixDiag(TOK, min_read=10 ** 9)
        errs = []

        def one(t):
            try:
                self.chat(t, max_tokens=40)
            except Exception as e:                              # noqa: BLE001
                errs.append(e)
        ts = [threading.Thread(target=one, args=(f"q{i} " + "w" * 200,)) for i in range(3)]
        self.run_quiet(lambda: ([t.start() for t in ts], [t.join() for t in ts]))
        self.assertEqual(errs, [])
        wheres = [e.where for e in self.svc.prefix_diag.entries]
        self.assertEqual(len(wheres), 3)
        self.assertTrue(any(w and w[0] == "slot" and isinstance(w[1], int) for w in wheres), wheres)


class EngineWhere(unittest.TestCase):
    def test_noted_per_thread(self):
        e = StrataEngine("missing-executable", [], lazy=True)
        self.assertIsNone(e.diag_where())
        e._note_where("slot", 3)
        seen = []
        t = threading.Thread(target=lambda: seen.append(e.diag_where()))
        t.start()
        t.join()
        self.assertEqual((e.diag_where(), seen), (("slot", 3), [None]))


if __name__ == "__main__":
    unittest.main()
