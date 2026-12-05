"""serve/admit_est.py - STRATA_ADMIT_BY_NEW=1: how many tokens of a waiting prompt the engine will most likely have to
READ, so the admission order (StrataEngine._admit_next, the #656 give-way) ranks requests by their new tokens instead
of their total length (opt-in).

A multi-turn follow-up is long in total (15-20K tokens) but its start is the previous turn's prompt and reply, which
the engine's conversation cache (or the slot that ran it) still holds: only the last ~4K are read.  Ranked by the
total it waits behind every cold first-turn read.

The estimate: the longest start the prompt shares, in whole BLOCK-token blocks, with what this server recently sent the
engine - a prompt when its read began, its prompt + generated tokens when it ended.  Each block has a chained hash
(block k's hash covers tokens 0 up to the end of block k), so "the first k blocks are known" is one dict lookup per
block, O(len / BLOCK) per request.  The hashes are kept in one LRU of at most `max_blocks` entries (about 80 bytes
each: 65536 blocks ~ 5 MB, covering 16M distinct prefix tokens); a conversation's turns share their start blocks, so
the many turns of one conversation cost only their new blocks.  A sequence is entered deepest block first, so its
start is the freshest part and the last to be dropped (a lookup stops at the first unknown block anyway).

It is only an estimate - the server does not see what the engine evicted (its RAM cache, the checkpoints it falls
back to, a restart), and Python's hash() of an int tuple is not keyed (a collision only misorders, never changes
what is read or generated).  It changes nothing but the order in which waiting requests take the control lines.

    python -m unittest serve.test_admit_est -v
"""
from __future__ import annotations

import threading

BLOCK = 256
SEED = 0x5157_7A1E


def chain(ids, block: int = BLOCK, prefix: list[int] | None = None) -> list[int]:
    """The chained hashes of `ids`' whole blocks.  `prefix`: the chain of a start of `ids` already hashed (its blocks
    are taken as they are and hashing goes on after them)."""
    out = list(prefix or ())
    h = out[-1] if out else SEED
    n = len(ids) - len(ids) % block
    for i in range(len(out) * block, n, block):
        h = hash((h, tuple(ids[i:i + block])))       # (a numpy int hashes as the int)
        out.append(h)
    return out


class AdmitEstimate:
    """The recently sent sequences' block hashes (thread-safe).  estimate() -> (est. reused, est. new, chain)."""

    def __init__(self, block: int = BLOCK, max_blocks: int = 65536):
        self.block, self.max_blocks = int(block), max(1, int(max_blocks))
        # chained hash -> the longest sequence noted through that block (tokens), least recently used first
        # (STRATA_YIELD_BY_EST: how far back from that sequence's end a head lies - seq_len)
        self.known: dict[int, int] = {}
        # the last whole block of each sequence noted with end=True (a prompt + what it generated: the conversation
        # cache holds it to its end, so a prompt that goes on from it restores there; elsewhere only at a checkpoint)
        self.ends: dict[int, None] = {}
        self.max_ends = max(64, self.max_blocks // 8)
        # restore points (mark()): the chained hash of the whole blocks in front of a point (SEED for a point in the
        # first block) -> {hash of the tokens from there to the point: the point}, least recently used first.  The
        # engine checkpoints a read prompt at its turn boundary (the last <|im_start|>), in front of its last message
        # (STRATA_MSG_CKPT_TAIL) and at the end of its system prompt (--prompt-cache-root): not at a 256-token block
        # (A heuristic, like `ends` and `known`: a point outlives what the engine really keeps - its chain cap
        # (--prompt-cache), the parked conversations' limit, RAM-pressure evictions, a "checkpoint at N skipped" copy
        # failure.  Bounded by max_points prefixes of at most 16 points.)
        self.points: dict[int, dict[int, int]] = {}
        self.max_points = self.max_ends
        self.lock = threading.Lock()
        self.gen = None                             # the engine process the hashes are for (StrataEngine.gen)
        self.estimates = self.noted = self.dropped = 0

    def clear(self):
        with self.lock:
            self.known.clear()
            self.ends.clear()
            self.points.clear()

    def reused(self, ch: list[int]) -> int:
        """Tokens of the start these block hashes describe that a recent sequence shared (whole blocks); the
        matched blocks count as used now."""
        with self.lock:
            k = 0
            for h in ch:
                if h not in self.known:
                    break
                k += 1
            for h in reversed(ch[:k]):              # touched: deepest first, so the start stays the freshest
                self.known[h] = self.known.pop(h, 0) or 0
            self.estimates += 1
        return k * self.block

    def estimate(self, ids) -> tuple[int, int, list[int]]:
        """(est. reused, est. new, chain) for a prompt.  The engine reads at least one token, so new >= 1."""
        ch = chain(ids, self.block)
        n = len(ids)
        r = min(self.reused(ch), max(0, n - 1))
        return r, max(1 if n else 0, n - r), ch

    def note(self, ids, prefix: list[int] | None = None, end: bool = False) -> list[int]:
        """`ids` were sent to the engine (a prompt being read, or a prompt + what it generated): their blocks are
        known now.  `prefix`: the chain of a start of them (from estimate()), not hashed again.  `end`: a finished
        sequence (prompt + output) - its last whole block is remembered as an end (at_end)."""
        ch = chain(ids, self.block, prefix)
        with self.lock:
            if end and ch:
                self.ends.pop(ch[-1], None)
                self.ends[ch[-1]] = None
                while len(self.ends) > self.max_ends:
                    del self.ends[next(iter(self.ends))]
            n = len(ids)
            for h in reversed(ch):                  # deepest first: the start is the most recently used
                self.known[h] = max(self.known.pop(h, 0) or 0, n)
            while len(self.known) > self.max_blocks:
                del self.known[next(iter(self.known))]
                self.dropped += 1
            self.noted += 1
        return ch

    def at_end(self, ch: list[int], reused: int) -> bool:
        """Whether a start of `reused` tokens (from estimate(), chain `ch`) ends at the last whole block of a finished
        sequence noted with end=True (STRATA_YIELD_BY_EST: the engine restores exactly there)."""
        k = -(-int(reused) // self.block)
        if k <= 0 or k > len(ch):
            return False
        with self.lock:
            return ch[k - 1] in self.ends

    def seq_len(self, ch: list[int], reused: int) -> int:
        """The longest sequence noted through the last block of a start of `reused` tokens (chain `ch`); 0: unknown.
        (STRATA_YIELD_BY_EST: the engine keeps only the newest periodic checkpoints of a chain, so a head far back from
        that sequence's end has none near it.)"""
        k = -(-int(reused) // self.block)
        if k <= 0 or k > len(ch):
            return 0
        with self.lock:
            return int(self.known.get(ch[k - 1]) or 0)

    def mark(self, ids, points, prefix: list[int] | None = None) -> None:
        """A prompt `ids` was read to its end (its request produced a token): the engine took a conversation
        checkpoint after each of the first `points` tokens (0 < p < len(ids)) - it can restore a later prompt that
        starts with ids[:p] to exactly there.  `prefix`: the chain of a start of `ids` (not hashed again)."""
        n = len(ids)
        pts = sorted({int(p) for p in points if 0 < int(p) < n})
        if not pts:
            return
        ch = chain(ids[:pts[-1]], self.block, prefix[:pts[-1] // self.block] if prefix else None)
        with self.lock:
            for p in pts:
                j = p // self.block
                ph = ch[j - 1] if j else SEED
                d = self.points.pop(ph, None) or {}
                d[hash(tuple(ids[j * self.block:p]))] = p
                while len(d) > 16:                  # (one prefix, many branches: the oldest go)
                    del d[next(iter(d))]
                self.points[ph] = d
            while len(self.points) > self.max_points:
                del self.points[next(iter(self.points))]

    def restorable(self, ids, ch: list[int], reused: int) -> int:
        """The deepest restore point (mark()) a prompt `ids` (chain `ch`) starts with, looked for in the whole
        blocks of its estimated head (`reused`, from estimate()) and the block right after it (a point lies
        anywhere in a block: the turn boundary of a prompt whose last block is partial); 0: none."""
        k = min(int(reused) // self.block, len(ch))
        n = len(ids)
        with self.lock:
            for j in range(k, -1, -1):
                ph = ch[j - 1] if j else SEED
                d = self.points.get(ph)
                if not d:
                    continue
                best, j0 = 0, j * self.block
                for t, p in d.items():
                    if best < p < n and hash(tuple(ids[j0:p])) == t:
                        best = p
                if best:
                    self.points[ph] = self.points.pop(ph)
                    return best
        return 0

    def stats(self) -> dict:
        with self.lock:
            return {"blocks": len(self.known), "max_blocks": self.max_blocks, "block": self.block,
                    "estimates": self.estimates, "noted": self.noted, "dropped": self.dropped,
                    "points": len(self.points)}
