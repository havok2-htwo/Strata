// read_yield: where a batch prompt read may give way and into which slot, and that the read after the stop reads the
// same chunks, takes the same periodic checkpoints and cuts the same segments (synthetic: no model, no GPU).
#include "strata/program/message_boundary.hpp"
#include "strata/program/read_yield.hpp"

#include <cstdio>
#include <deque>
#include <string>
#include <utility>
#include <vector>

namespace ry = strata::program::read_yield;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

// the pipelined groups' pad rows (generate.cpp's pump): a group starts at the width of its last active slot, and
// every idle slot below that width gets a pad row.  true: slot b would be written by a window of its group
static bool padded(const std::vector<bool>& active, int k, int b) {
    const int g0 = b - b % k;
    int width = 0;
    for (int t = 0; t < k; ++t)
        if (active[(size_t) (g0 + t)]) width = t + 1;
    return !active[(size_t) b] && b - g0 < width;
}

int main() {
    // ---- switches
    CHECK(!ry::env_on(nullptr) && !ry::env_on("") && !ry::env_on("0") && ry::env_on("1") && ry::env_on("yes"));
    CHECK(ry::env_count(nullptr) == 0 && ry::env_count("") == 0 && ry::env_count("x") == 0 && ry::env_count("-3") == 0);
    CHECK(ry::env_count("3") == 3 && ry::env_count("12a") == 0);

    // ---- the position rule
    const int64_t C = 512;
    CHECK(!ry::pos_ok(0, 0, 100000, C, 64));             // never before the first chunk
    CHECK(ry::pos_ok(512, 0, 100000, C, 64));
    CHECK(!ry::pos_ok(700, 0, 100000, C, 64));           // not a chunk boundary
    CHECK(ry::pos_ok(8192 + 1024, 8192, 100000, C, 64)); // the grid is the segment's (it starts at its cut)
    CHECK(!ry::pos_ok(8192 + 1000, 8192, 100000, C, 64));
    // the rest must be more than a chunk and more than a short read
    CHECK(!ry::pos_ok(99840, 0, 100000, C, 64));         // 160 left
    CHECK(!ry::pos_ok(99840, 0, 100352, C, 64));         // exactly one chunk left: the single-chunk path
    CHECK(ry::pos_ok(99328, 0, 100352, C, 64));          // two chunks left
    CHECK(!ry::pos_ok(99328, 0, 100352, C, 1536));       // ... but a short read of 1536 would take that rest
    CHECK(!ry::pos_ok(100352, 0, 100352, C, 64));        // the end is no stop
    // STRATA_READ_YIELD_TEST_AT=k: only from chunk k of the segment on
    CHECK(!ry::pos_ok(1024, 0, 100000, C, 64, 3) && ry::pos_ok(1536, 0, 100000, C, 64, 3));
    CHECK(ry::pos_ok(8192 + 1536, 8192, 100000, C, 64, 3) && !ry::pos_ok(8192 + 1024, 8192, 100000, C, 64, 3));
    CHECK(ry::pos_ok(512, 0, 100000, 0, 0));             // (a degenerate chunk counts as 1)

    // ---- the read after the stop reads the chunks the read without it reads, for every allowed stop
    for (int64_t a0 : {0, 8192, 12345})
        for (int64_t len : {2048, 5000, 100000, 131071}) {
            const int64_t b0 = a0 + len;
            const auto whole = ry::chunks(a0, b0, C);
            for (int64_t q = a0; q <= b0; ++q) {
                if (!ry::pos_ok(q, a0, b0, C, 64)) continue;
                auto split = ry::chunks(a0, q, C);
                const auto rest = ry::chunks(q, b0, C);
                CHECK(rest.size() >= 2);                  // never the single-chunk way
                split.insert(split.end(), rest.begin(), rest.end());
                CHECK(split == whole);
            }
        }
    // two stops in one read (STRATA_YIELDS_MAX=2): still the same chunks
    {
        const int64_t a0 = 4096, b0 = 4096 + 60000;
        auto v = ry::chunks(a0, a0 + 10 * C, C);
        CHECK(ry::pos_ok(a0 + 10 * C, a0, b0, C, 64));
        const auto mid = ry::chunks(a0 + 10 * C, a0 + 30 * C, C);
        CHECK(ry::pos_ok(a0 + 30 * C, a0 + 10 * C, b0, C, 64));   // the resumed run's own segment start
        CHECK(ry::pos_ok(a0 + 30 * C, a0, b0, C, 64));            // ... is on the original grid too
        const auto end = ry::chunks(a0 + 30 * C, b0, C);
        v.insert(v.end(), mid.begin(), mid.end());
        v.insert(v.end(), end.begin(), end.end());
        CHECK(v == ry::chunks(a0, b0, C));
    }

    // ---- periodic checkpoints: carried over (BSlot::partial_next_check) they land where the read without the stop
    // puts them; restarted from the stop (resume + every) they would not
    {
        const int64_t a0 = 3000, b0 = 3000 + 70000, every = 16384;
        int64_t nc = a0 + every;
        const auto ref = ry::periodic_checks(ry::chunks(a0, b0, C), every, nc);
        for (int64_t q = a0 + C; q < b0; q += 7 * C) {
            if (!ry::pos_ok(q, a0, b0, C, 64)) continue;
            int64_t carry = a0 + every;
            auto got = ry::periodic_checks(ry::chunks(a0, q, C), every, carry);
            const auto after = ry::periodic_checks(ry::chunks(q, b0, C), every, carry);
            got.insert(got.end(), after.begin(), after.end());
            CHECK(got == ref);
        }
        // the restart rule moves them (why the carry is needed)
        const int64_t q = a0 + 20 * C;
        int64_t restart = q + every, nc1 = a0 + every;
        auto moved = ry::periodic_checks(ry::chunks(a0, q, C), every, nc1);
        const auto after = ry::periodic_checks(ry::chunks(q, b0, C), every, restart);
        moved.insert(moved.end(), after.begin(), after.end());
        CHECK(moved != ref);
    }

    // ---- the cuts after the stop: searched from the first part's resume, the same as without the stop
    {
        const int64_t turn = 7;
        std::vector<int64_t> ids(40000, 1);
        ids[9000] = turn;    // the system prompt's end (root)
        ids[30000] = turn;   // the last message's start
        ids[30500] = turn;   // the new turn's header (turn_at)
        auto turn_at_from = [&](int64_t r) {
            for (int64_t i = (int64_t) ids.size() - 1; i > r; --i)
                if (ids[(size_t) i] == turn) return i;
            return (int64_t) -1;
        };
        const int64_t resume0 = 0;
        const int64_t t0 = turn_at_from(resume0);
        const auto m0 = strata::program::message_cut(ids, resume0, t0, turn, true, false, false, 8192);
        CHECK(t0 == 30500 && m0.at == 30000);
        // a stop inside [9000, 30000): the message cut and the turn cut are still ahead, found either way
        for (int64_t q : {int64_t(9000 + 2 * C), int64_t(29000)}) {
            const int64_t cr = ry::cut_from(q, resume0);
            CHECK(cr == resume0);
            CHECK(turn_at_from(cr) == t0);
            CHECK(strata::program::message_cut(ids, cr, turn_at_from(cr), turn, true, false, false, 8192).at == m0.at);
        }
        // a stop past the message cut (in [30000, 30500) no stop fits; the last segment is [30500, n - 1)): from
        // the stop itself the turn would be missed, from resume0 it is the same, and the read loop skips it (at or
        // below where the read goes on: its checkpoint came along with the slot)
        const int64_t q = 30500 + 4 * C;
        CHECK(turn_at_from(q) == -1);
        CHECK(turn_at_from(ry::cut_from(q, resume0)) == t0);
        CHECK(ry::cut_from(q, -1) == q);   // no yielded read: as before
        CHECK(ry::cut_from(100, 200) == 100);
    }

    // ---- the slots a yielded read may wait in: no pad row ever writes them
    CHECK(ry::yield_row(false, 16, 4) == 1 && ry::yield_row(true, 16, 1) == 1 && ry::yield_row(true, 16, 4) == 4);
    CHECK(ry::yield_row(true, 16, 3) == 1 && ry::yield_row(true, 0, 4) == 1 && ry::yield_row(true, 16, 2) == 8);
    CHECK(ry::slot_pad_safe(3, 4) && ry::slot_pad_safe(15, 4) && !ry::slot_pad_safe(2, 4) && !ry::slot_pad_safe(0, 4));
    CHECK(ry::slot_pad_safe(0, 1) && ry::slot_pad_safe(5, 1) && !ry::slot_pad_safe(-1, 1));
    // every pattern of active slots in 4 groups of 4: a pad-safe idle slot is never padded; every other row is
    // padded by some pattern (the review's finding: the protection is the row, not a flag)
    {
        const int k = 4, B = 16;
        std::vector<bool> reachable(B, false);
        for (int mask = 0; mask < (1 << B); ++mask) {
            std::vector<bool> act(B);
            for (int b = 0; b < B; ++b) act[(size_t) b] = (mask >> b) & 1;
            for (int b = 0; b < B; ++b)
                if (padded(act, k, b)) {
                    reachable[(size_t) b] = true;
                    CHECK(!ry::slot_pad_safe(b, k));
                }
        }
        for (int b = 0; b < B; ++b) CHECK(reachable[(size_t) b] == !ry::slot_pad_safe(b, k));
    }

    // ---- the pin: a resumed read goes on from the slot that holds its paused part, named by yslot= (a reserved top-row
    // slot, the request decoding elsewhere) or its own admission slot - and only while that slot still holds it
    {
        struct S {
            bool active = false, cached = false, partial = false;
            int64_t partial_next_check = -1;
            std::vector<int32_t> ids;
        };
        std::vector<S> sl(16);
        const int64_t n = 100000;
        auto paused = [](S& s, int64_t q) {
            s.cached = s.partial = true;
            s.partial_next_check = 16384;
            s.ids.assign((size_t) q, 1);
        };
        auto ok = [](const S&) { return true; };
        paused(sl[3], 30720);
        CHECK(ry::pin_slot(sl, 3, 0, n, ok) == 3);    // yslot=3, admitted to lane slot 0
        CHECK(ry::pin_slot(sl, -1, 3, n, ok) == 3);   // its own slot (no yslot)
        CHECK(ry::pin_slot(sl, -1, 0, n, ok) == -1);  // slot 0 holds nothing paused: the usual search
        CHECK(ry::pin_slot(sl, 3, 0, n, [](const S&) { return false; }) == -1);   // not a start of this prompt
        CHECK(ry::pin_slot(sl, 3, 0, 30720, ok) == -1);   // the whole prompt: nothing left to read
        CHECK(ry::pin_slot(sl, 99, 0, n, ok) == -1 && ry::pin_slot(sl, -1, -1, n, ok) == -1);
        sl[3].active = true;
        CHECK(ry::pin_slot(sl, 3, 0, n, ok) == -1);
        sl[3].active = false;
        sl[3].partial_next_check = -1;                 // a #656 part (no yield carry-over): not pinned
        CHECK(ry::pin_slot(sl, 3, 0, n, ok) == -1);
        sl[3].partial_next_check = 16384;
        sl[3].partial = false;                         // taken back already (resumed once)
        CHECK(ry::pin_slot(sl, 3, 0, n, ok) == -1);
    }

    // ---- BDROP <slot> [<tokens>] (INFO drop_park=1): the line
    {
        ry::DropLine d;
        CHECK(ry::parse_drop("BDROP 11 85095", d) && d.slot == 11 && d.at == 85095);
        CHECK(ry::parse_drop("BDROP 3", d) && d.slot == 3 && d.at == -1);
        CHECK(ry::parse_drop("BDROP 3  ", d) && d.slot == 3 && d.at == -1);
        CHECK(ry::parse_drop("BDROP 0 512", d) && d.slot == 0 && d.at == 512);
        CHECK(!ry::parse_drop("BDROP", d) && !ry::parse_drop("BDROP ", d) && !ry::parse_drop("BDROP x", d));
        CHECK(!ry::parse_drop("BDROP -1", d) && !ry::parse_drop("BDROP 3 x", d) && !ry::parse_drop("BDROP 3 0", d));
        CHECK(!ry::parse_drop("BDROP 3 -5", d) && !ry::parse_drop("BSTOP 3", d) && !ry::parse_drop(nullptr, d));
        CHECK(!ry::parse_drop("BDROPX 3", d) && d.slot == -1);
    }

    // ---- BDROP: the orphaned park of 2026-11-30 (a read paused in top-row slot 11, its client cancelled, a retry of
    // the conversation copied the prefix from slot 11 as an unpinned source - partial stayed - and every later BYIELD 11
    // was refused).  The drop clears exactly the park state; the prefix stays as a cache; nothing else is touched
    {
        struct Plan {
            int64_t chunk = 0, to = 0;
            bool operator==(const Plan& o) const { return chunk == o.chunk && to == o.to; }
        };
        struct S {
            bool active = false, cached = false, partial = false, partial_from0 = false, partial_tail_saved = false;
            int64_t partial_next_check = -1, partial_resume0 = -1;
            std::vector<int64_t> partial_part_next;
            Plan partial_plan;
            std::vector<int32_t> ids;
            int checks = 0;   // (stands for BSlot::checks: kept)
        };
        const int64_t q = 85095, n = 120000;
        auto paused = [&](S& s, int64_t at) {
            s = S{};
            s.cached = s.partial = s.partial_from0 = s.partial_tail_saved = true;
            s.partial_next_check = 98304;
            s.partial_resume0 = 0;
            s.partial_part_next = {98304, 98304};
            s.partial_plan = Plan{2048, n};
            s.ids.assign((size_t) at, 5);
            s.checks = 3;
        };
        // yield_arm / park_yield's refusal for a slot that is not the admission's own
        auto refused = [](const S& s) { return s.partial; };
        auto ok = [](const S&) { return true; };
        std::vector<S> sl(12);
        paused(sl[11], q);
        CHECK(ry::pin_slot(sl, 11, 2, n, ok) == 11);   // the live pause: its resume would go on from it
        CHECK(refused(sl[11]));                         // ... and no other read may take the slot meanwhile
        // the unpinned give-back of the retry leaves it all as it is (generate.cpp clears only for the pin): the orphan
        const S before = sl[11];
        // a stale or wrong line drops nothing: another length, a decoding slot, a slot without a paused part
        CHECK(!ry::drop_park(sl[11], q - 512) && sl[11].partial && sl[11].partial_plan == before.partial_plan);
        sl[11].active = true;
        CHECK(!ry::drop_park(sl[11], q) && sl[11].partial);
        sl[11].active = false;
        CHECK(!ry::drop_park(sl[10], -1) && !sl[10].partial && !sl[10].cached);
        // the server's BDROP 11 85095 (free_park of the cancelled request): the slot takes a BYIELD again
        CHECK(ry::drop_park(sl[11], q));
        CHECK(!refused(sl[11]) && !sl[11].partial && !sl[11].partial_from0 && !sl[11].partial_tail_saved);
        CHECK(sl[11].partial_next_check == -1 && sl[11].partial_resume0 == -1 && sl[11].partial_part_next.empty());
        CHECK(sl[11].partial_plan == Plan{});
        // the tokens, their K/V and checkpoints stay: an ordinary cached prefix (no garbage for anyone)
        CHECK(sl[11].cached && sl[11].ids == before.ids && sl[11].checks == before.checks && !sl[11].active);
        // a resume that still named it finds no pin (the usual source search: never a half-carried read)
        CHECK(ry::pin_slot(sl, 11, 2, n, ok) == -1);
        // a second (repeated) line is a no-op
        CHECK(!ry::drop_park(sl[11], q) && !ry::drop_park(sl[11], -1));
        // no length: any paused part
        paused(sl[7], 4096);
        CHECK(ry::drop_park(sl[7], -1) && !sl[7].partial && sl[7].cached);
        // a newer read paused into 11 after the line (another length) is kept by a stale BDROP 11 85095
        paused(sl[11], 30720);
        CHECK(!ry::drop_park(sl[11], q) && sl[11].partial && ry::pin_slot(sl, 11, 2, n, ok) == 11);

        // the queue: a BDROP behind a running read, then a BYIELD for the same slot (taken ahead of the queue).
        // take_drops takes exactly that slot's BDROP lines, in order, and leaves the rest as it was
        std::deque<std::string> in = {"BDROP 11 4096", "BGEN 3 64 1,2,3", "BDROP 5 77", "BSTOP 2", "BDROP 11",
                                      "BDROP 110 9", "BDROPX 11"};
        const std::vector<std::string> mine = ry::take_drops(in, 11);
        CHECK((mine == std::vector<std::string>{"BDROP 11 4096", "BDROP 11"}));
        CHECK((in == std::deque<std::string>{"BGEN 3 64 1,2,3", "BDROP 5 77", "BSTOP 2", "BDROP 110 9", "BDROPX 11"}));
        CHECK(ry::take_drops(in, 11).empty() && in.size() == 5);

        // the stale same-length line (review): slot 11's old part of q tokens was already taken back (partial false)
        // when its owner's BDROP 11 q still waits in the queue; a new read then parks a part of the same q tokens
        // there.  Applied after the park (the main loop's order) it would drop the live part: so yield_arm /
        // park_yield take it first, where it is a no-op, and the new part is kept
        auto apply = [&](std::deque<std::string>& qq, int ys) {
            for (const std::string& l : ry::take_drops(qq, ys)) {
                ry::DropLine d;
                if (ry::parse_drop(l.c_str(), d)) ry::drop_park(sl[(size_t) d.slot], d.at);
            }
        };
        sl[11] = S{};
        sl[11].cached = true;
        sl[11].ids.assign((size_t) q, 5);                              // the old part, taken back: a cached prefix
        std::deque<std::string> later = {"BDROP 11 " + std::to_string(q), "BGEN 4 64 1,2"};
        S hazard;
        paused(hazard, q);
        CHECK(ry::drop_park(hazard, q));                               // (the hazard: a live part of the same length)
        apply(later, 11);                                              // BYIELD 11 armed: the queued line goes first
        CHECK(!sl[11].partial && later.size() == 1);
        paused(sl[11], q);                                             // the new part
        apply(later, 11);                                              // park_yield's pass: nothing left for 11
        CHECK(sl[11].partial && ry::pin_slot(sl, 11, 2, n, ok) == 11); // the live part stays, its resume is exact
    }

    if (fails == 0) std::printf("read_yield_test: ok\n");
    return fails == 0 ? 0 : 1;
}
