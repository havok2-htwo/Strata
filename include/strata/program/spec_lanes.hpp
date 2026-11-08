// include/strata/program/spec_lanes.hpp - STRATA_SPEC_LANES=2..4 (opt-in): spec lanes beside the --batch slot groups
// (header-only: the rules, no CUDA).
//
// With pipelined slot groups (--batch with --batch-groups G > 1 on a layer split) two users decode in two groups, one
// row each, with no drafts.  A spec lane runs one such slot as its own solo-MTP stream instead: its own verifier per
// stage (bound to the slot's sessions), its own drafter (sharing the solo drafter's weights), its windows launched on
// the stages as each stage finishes the one before (the two lanes' windows interleave on every card), the verdict on
// the last stage, the commit queued on every stage at once (eager), the drafter's chain for the next window.  The same
// window graphs as the solo loop's, the same exact-match verdict and Philox(seed, position) draw: a lane emits the
// tokens the serial solo loop would.  These are the rules the engine and its test share.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::program::spec_lanes {

/// The most lanes: one per pipelined slot group of production's --batch 16 in 4 groups (slots 0, 4, 8, 12).
constexpr int kLanesMax = 4;

/// STRATA_SPEC_LANES: unset, empty and "0..." are off (0); "2", "3" and "4" are up to that many lanes (Lmax; the
/// boot may run fewer, said there); anything else is not supported (-1: said, and off).
inline int env_lanes(const char* v) {
    if (v == nullptr || v[0] == '\0' || v[0] == '0') return 0;
    return v[0] >= '2' && v[0] <= '0' + kLanesMax && v[1] == '\0' ? v[0] - '0' : -1;
}

/// The lane slots: the first `L` of the order the server fills pipelined groups in (0, GS, 2 GS, ...: one user per
/// group), so two users land on them.  False when the slots do not form `L` groups of GS (no lanes).
inline bool lane_slots(int batch, int groups, int L, int* out) {
    if (L < 1 || groups < L || batch <= 0 || groups <= 1 || batch % groups != 0) return false;
    const int gs = batch / groups;
    for (int j = 0; j < L; ++j) out[j] = j * gs;
    return true;
}

/// What the gate looks at of one slot.
struct Slot {
    bool active = false;   ///< decoding (BSlot::active)
    bool lane_ok = false;  ///< its request can run in a lane: no images, no penalties, no logit bias (set at admission)
    bool fresh = false;    ///< it has only its admission's token so far (STRATA_SPEC_LANES_HOLD)
};

/// The active lane slots, or -1 when one of them may not run in a lane (or another slot decodes: `others_active`).
inline int lane_count(const Slot* lanes, int L, bool others_active) {
    if (others_active) return -1;
    int n = 0;
    for (int j = 0; j < L; ++j) {
        if (!lanes[j].active) continue;
        if (!lanes[j].lane_ok) return -1;
        ++n;
    }
    return n;
}

/// Do the lanes start now?  `lanes`: the L lane slots; `others_active`: an active slot that is not a lane slot.  At
/// least `n_min` lane slots active (each lane_ok) and nothing else (n_min = L: every lane slot, as M1b's two lanes).
inline bool gate_start(const Slot* lanes, int L, bool others_active, int n_min) {
    const int n = lane_count(lanes, L, others_active);
    return n >= std::max(1, n_min) && n <= L;
}

/// Do running lanes go on?  `keep` (the default): while at least one lane slot decodes and nothing else does (a user
/// who is done leaves the others running, without a drain); off (STRATA_SPEC_LANES_KEEP=0): while gate_start holds.
inline bool gate_keep(const Slot* lanes, int L, bool others_active, int n_min, bool keep) {
    return keep ? lane_count(lanes, L, others_active) >= 1 : gate_start(lanes, L, others_active, n_min);
}

/// M1b's gate (STRATA_SPEC_LANES=2): every lane slot active (`one`: at least one) - gate_start with n_min L (or 1).
inline bool gate(const Slot* lanes, int L, bool others_active, bool one) {
    return gate_start(lanes, L, others_active, one ? 1 : L);
}

/// STRATA_SPEC_LANES_HOLD=k (testing): fresh lane slots wait (no batch window runs them) until k of them have been
/// admitted, so every one runs admission -> lane windows only.  True while 1 <= n < k lane slots decode, each fresh
/// and lane_ok, and nothing else.  (k = 2 is M1b's HOLD=1: one lone fresh lane slot.)
/// (review: k = 2 is exactly M1b's rule - a lone fresh lane slot waits whether or not it may run in a lane; k >= 3
/// holds only lane_ok slots, since a slot that may not run in a lane would keep the others waiting for nothing)
inline bool hold(const Slot* lanes, int L, bool others_active, int k) {
    if (others_active) return false;
    int n = 0;
    for (int j = 0; j < L; ++j) {
        if (!lanes[j].active) continue;
        if (!lanes[j].fresh || (k != 2 && !lanes[j].lane_ok)) return false;
        ++n;
    }
    return n >= 1 && n < k;
}
/// STRATA_SPEC_LANES_HOLD's value: unset / empty / "0": off (0); "1": M1b's (2); k = 2..L: k; more than L: L.
inline int env_hold(const char* v, int L) {
    if (v == nullptr || v[0] == '\0' || v[0] == '0') return 0;
    const int k = v[0] >= '1' && v[0] <= '9' && v[1] == '\0' ? v[0] - '0' : 2;
    return std::min(std::max(k, 2), std::max(L, 2));
}

/// The shared-VRAM profile's default (STRATA_LC_SHARE unset; review of the low-concurrency modes): on for 3 and 4
/// lanes, off for 2 - STRATA_SPEC_LANES=2 alone is M1b as deployed (an arena per lane, KEEP=0, M1b's boot rule, the
/// solo pipeline's graphs captured at its first request), so a binary swap under production's config changes nothing.
inline bool share_default(int lanes) { return lanes >= 3; }
/// A switch with a default: unset: `def`; set: its number, non-zero on (so "" and "0" are off, as before).
inline bool env_flag(const char* v, bool def) {
    if (v == nullptr) return def;
    long n = 0;
    bool neg = false;
    const char* c = v;
    if (*c == '-' || *c == '+') neg = *c++ == '-';
    while (*c >= '0' && *c <= '9') n = n * 10 + (*c++ - '0');
    return (neg ? -n : n) != 0;
}

// ---- The shared VRAM (STRATA_SPEC_LANES with STRATA_LC_SHARE: the default for 3 and 4 lanes).  The modes never run at once (every
// line but BSTOP/BYIELD drains the lanes; the solo path runs only with nothing else), so a lane's verifier carves its
// buffers from the arena of a verifier that is idle while the lanes run: lane 0 from the stage's main verifier (the
// batch windows', the serial solo windows'), lane 1 from the solo pipeline's second verifier (when there is one).
// Lanes 2 and 3 have their own; the solo pipeline's GDN snapshots of a front stage live in lane 2's arena.

/// The arenas a card allocates for L lanes: none for lane 0 (the main verifier's) and lane 1 with a second verifier
/// (`has_b`: the solo pipeline's), one for each other lane; `share` off (STRATA_LC_SHARE=0): one per lane, as M1b.
inline int own_arenas(int L, bool share, bool has_b) {
    if (L <= 0) return 0;
    if (!share) return L;
    return std::max(0, L - (has_b ? 2 : 1));
}

/// Do the solo pipeline's two GDN snapshots of a front stage (`snap_bytes` each, 256-aligned) fit in lane 2's arena
/// below its first buffer that outlives a window (`room`: Verifier::persist_offset - argmax_rows' counter and the
/// constant 1 sit there, and nothing may overwrite them; review)?
inline bool snaps_in_lane(int L, bool share, bool has_b, int64_t snap_bytes, int64_t room) {
    const int64_t one = (snap_bytes + 255) & ~(int64_t) 255;
    return share && has_b && L >= 3 && snap_bytes > 0 && 2 * one <= room;
}

/// What L lanes take on one card (bytes, estimated before they are made): their own arenas (`arena` each, with the
/// verifier object `obj`), each lane's graphs and objects (`per_lane`), less the snapshots (`snap_total`, both
/// buffers) that move into lane 2's arena instead of their own allocation.
/// (`room`: the arena's bytes below its persistent buffers, Verifier::persist_offset; snaps_in_lane)
inline int64_t lanes_cost(int L, bool share, bool has_b, int64_t arena, int64_t per_lane, int64_t snap_total,
                          int64_t room) {
    if (L <= 0) return 0;
    const int own = own_arenas(L, share, has_b);
    int64_t c = (int64_t) own * arena + (int64_t) L * per_lane;
    if (snap_total > 0 && snaps_in_lane(L, share, has_b, snap_total / 2, room)) c -= snap_total;
    return c;
}

/// The boot's VRAM rule: with everything of the lanes made, a card keeps `floor` (the engine's safe floor + 256 MiB)
/// free after what is still made lazily on it (`lazy`: the batch layouts' graphs, the overlap's buffers, the main
/// verifier's serial graphs).
inline bool room_ok(int64_t free_after, int64_t lazy, int64_t floor) { return free_after - lazy >= floor; }

/// The most lanes (Lmax down to 2; 0: none) for which every card i of `n` keeps room_ok, given what it has free now
/// (`free[i]`) and what L lanes would take there (`cost(i, L)`).
template <class Cost>
inline int fit_lanes(int Lmax, int n, const int64_t* free, int64_t lazy, int64_t floor, Cost&& cost) {
    for (int L = std::min(Lmax, kLanesMax); L >= 2; --L) {
        bool ok = true;
        for (int i = 0; i < n && ok; ++i) ok = room_ok(free[i] - cost(i, L), lazy, floor);
        if (ok) return L;
    }
    return 0;
}

/// The serial loop's window size: 1 + the drafts (of `avail`) whose probability is at least `min_p` (min_p 0: all),
/// at most `s_mtp` rows, and never past the context (`room` = max_context - p cells left).
inline int window_size(const float* prob, int avail, int s_mtp, double min_p, int64_t room) {
    int T = 1;
    while (T < s_mtp && T - 1 < avail && (min_p <= 0.0 || prob[T - 1] >= (float) min_p)) ++T;
    return (int) std::max<int64_t>(1, std::min<int64_t>(T, room));
}

/// One window's verdict.  The window fed `tok[0..T)` at positions p..; `out[t]` is the pick after row t.  `a` rows of
/// drafts are accepted (exact match); the picks out[0..a] go out one by one with the batch path's checks per token,
/// and the slot's sessions keep exactly the rows whose picks went out (`commit`), so what they hold is what the slot's
/// token list says (a finished slot is a conversation cache like any other).
struct Verdict {
    int a = 0;                 ///< accepted drafts
    int emit = 0;              ///< picks that go out (out[0..emit))
    int commit = 0;            ///< rows the sessions keep (= emit)
    const char* fin = nullptr; ///< why the slot ends ("stop", "cancel", "length"), or nullptr: it goes on
};

/// `produced`: the slot's tokens out so far; `is_eos(y)`: an end token.  The checks per token are the pump's: an end
/// token, a stop asked for (BSTOP), max_new, and the context (the position of the row's token + 2 past max_context).
template <class Eos>
inline Verdict verdict(const int32_t* tok, const int32_t* out, int T, int64_t p, int64_t produced, int64_t max_new,
                       bool stop, int64_t max_context, Eos&& is_eos) {
    Verdict v;
    while (v.a < T - 1 && tok[v.a + 1] == out[v.a]) ++v.a;
    for (int i = 0; i <= v.a; ++i) {
        const int32_t y = out[i];
        ++produced;
        ++v.emit;
        v.fin = is_eos(y) ? "stop" : stop ? "cancel" : produced >= max_new ? "length"
              : p + i + 2 > max_context ? "length" : nullptr;
        if (v.fin != nullptr) break;
    }
    v.commit = v.emit;
    return v;
}

}  // namespace strata::program::spec_lanes
