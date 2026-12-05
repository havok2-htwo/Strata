"""The engine's borrow lines: upstream's one-GPU "borrowed N tokens from a parked conversation", and with
STRATA_PARK_BORROW=1 "restored N of M tokens" and "borrowed N of a parked M-token conversation" (a layer split).
ConvCacheLog counted none of them (production's /metrics showed restores 0 beside 515 restore lines)."""
import os
import tempfile
import unittest


class ConvCacheBorrowLines(unittest.TestCase):
    def poll(self, lines):
        from serve.server import ConvCacheLog
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "engine.log")
            with open(path, "w") as f:
                f.write("\n".join(lines) + "\n")
            return ConvCacheLog().poll(path, 0)

    def test_borrow_and_donor_restore_lines_count_as_restores(self):
        st = self.poll([
            "strata serve: conversation cache: parked 131444 tokens in 1.3 ms; parked=1 bytes=3576173496 evictions=0 x=1",
            "strata serve: conversation cache: restored 131444 tokens (live) in 173.7 ms; parked=0 bytes=2006374744",
            "strata serve: conversation cache: restored 137289 of 137289 tokens (live) in 203.1 ms; parked=12 bytes=83",
            "strata serve: conversation cache: restored 22357 of 24415 tokens (checkpoint) in 196.8 ms; parked=12 "
            "bytes=94 (borrow failed (copy), taken)",
            "strata serve: conversation cache: borrowed 8192 of a parked 31259-token conversation (checkpoint) in 113.1 "
            "ms; parked=152 bytes=102793092240 checkpoints=1 borrowed=1",
            "strata serve: conversation cache: skip parking (702 tokens, below the 1024 minimum; parked=9)",
            "strata serve: conversation cache: evicted 10 parked conversations to admit this snapshot (1220 MiB plus "
            "16384 MiB floor)",
        ])
        self.assertEqual(st["parks"], 1)
        self.assertEqual(st["restores"], 4)
        self.assertEqual(st["borrows"], 1)
        self.assertEqual((st["parked"], st["bytes"]), (152, 102793092240))
        self.assertEqual((st["last_event"], st["last_tokens"]), ("borrowed", 8192))

    def test_upstream_borrow_line_counts(self):
        st = self.poll([
            "strata serve: conversation cache: borrowed 5120 tokens from a parked conversation, which stays parked, in "
            "41.0 ms; parked=3 bytes=7340032 borrowed=2",
            "strata serve: conversation cache: cannot borrow from a parked conversation (gone)",
            "strata serve: conversation cache: no room beside the parked conversation this request starts with; taking "
            "it instead of borrowing",
        ])
        self.assertEqual((st["restores"], st["borrows"]), (1, 1))
        self.assertEqual((st["parked"], st["bytes"]), (3, 7340032))
        self.assertEqual((st["last_event"], st["last_tokens"]), ("borrowed", 5120))


if __name__ == "__main__":
    unittest.main()
