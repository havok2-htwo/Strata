// include/strata/program/decode_floor.hpp - STRATA_OVERLAP_DECODE_FLOOR: how long an overlapped prompt read's stage
// pauses after a chunk so the decoding slots get the GPUs (header-only: it is arithmetic).
//
// An overlapped read (STRATA_PIPE_OVERLAP) keeps every GPU of the layer split busy with its prompt chunks, and Ampere
// does not preempt a running block, so the slots' windows beside it lose 77-98 % of their decode.  With a floor f
// every stage, after each finished chunk (its stream synchronized, before the hand-off to the next stage), waits
// until the pipeline's next tick:
//     period = busy_max + min(cap, f / (1 - f) x busy_max),   pause_k = period - busy_k
// busy_k: stage k's own time on its chunk (Prefill::chunk_started to the hook, none of its waits for the neighbours,
// so a pause never feeds back into the next measurement); busy_max: the largest of the stages' latest.  A stage
// starts its chunk when the stage before hands it on, so when every stage ends its chunk + pause at the same period
// all hand-offs fall on the same tick and the prompt streams of ALL GPUs idle together for the last
// min(cap, f/(1-f) x busy_max) of each period: the windows run then.  The faster stages only move idle time they had
// anyway (waiting for their input) into that stretch, so the read loses just the slowest stage's pause.  Equal-length
// pauses would not do it with unequal stages (14/12/11/11 layers): the stretches drift apart down the chain.  A pause
// at the first stage alone would not either: the later stages keep reading the chunks already handed on and the idle
// time only moves from GPU to GPU.  Only the timing changes: the same chunks in the same order, so the outputs stay
// bit-identical.
#pragma once

#include <algorithm>
#include <cstdlib>

namespace strata::program::decode_floor {

/// The largest floor taken (a higher value is clamped: f = 1 would stop the read).
inline constexpr double kMaxFloor = 0.9;
/// STRATA_OVERLAP_DECODE_FLOOR_CAP_MS when unset: a stage pauses at most this long after a chunk (a ~112 ms chunk at
/// f = 1/3 would ask for 56 ms; the cap keeps a BYIELD/abort reaction and the read's slowdown bounded).
inline constexpr double kDefaultCapMs = 40.0;
inline constexpr double kMaxCapMs = 1000.0;

/// STRATA_OVERLAP_DECODE_FLOOR: unset, empty, not a number, 0 or negative -> 0 (off: no pause, today's timing);
/// otherwise clamped to kMaxFloor.
inline double parse_floor(const char* v) {
    if (v == nullptr || v[0] == '\0') return 0.0;
    char* end = nullptr;
    const double f = std::strtod(v, &end);
    if (end == v || !(f > 0.0)) return 0.0;   // (!(f > 0): NaN too)
    return std::min(f, kMaxFloor);
}

/// STRATA_OVERLAP_DECODE_FLOOR_CAP_MS: unset, empty, not a number or <= 0 -> kDefaultCapMs; at most kMaxCapMs.
inline double parse_cap_ms(const char* v) {
    if (v == nullptr || v[0] == '\0') return kDefaultCapMs;
    char* end = nullptr;
    const double c = std::strtod(v, &end);
    if (end == v || !(c > 0.0)) return kDefaultCapMs;
    return std::min(c, kMaxCapMs);
}

/// The pause after a chunk whose stage was busy busy_ms since its previous pause ended: f/(1-f) x busy_ms, at most
/// cap_ms.  0 when the floor is off, nothing was measured (busy_ms <= 0: the stage's first chunk of a read) or the
/// cap is not positive.
inline double pause_ms(double f, double busy_ms, double cap_ms) {
    if (!(f > 0.0) || !(busy_ms > 0.0) || !(cap_ms > 0.0)) return 0.0;
    f = std::min(f, kMaxFloor);
    return std::min(f / (1.0 - f) * busy_ms, cap_ms);
}

/// The aligned pause of a stage that was busy busy_own on its chunk while the slowest stage's latest was busy_max:
/// the rest of the period busy_max + pause_ms(f, busy_max, cap_ms).  0 when off or nothing was measured; a stage
/// slower than busy_max (its value is newer) pauses pause_ms of its own time.  The alignment part (busy_max -
/// busy_own) is at most busy_own: one slow chunk on another stage (a first chunk, a stall) costs a stage at most
/// about one chunk's time.
inline double aligned_pause_ms(double f, double busy_own, double busy_max, double cap_ms) {
    if (!(busy_own > 0.0)) return 0.0;
    busy_max = std::max(busy_max, busy_own);
    const double p = pause_ms(f, busy_max, cap_ms);
    if (!(p > 0.0)) return 0.0;
    return p + std::min(busy_max - busy_own, busy_own);
}

/// Whether the period's pause is the cap (the summary line counts those chunks).
inline bool capped(double f, double busy_max, double cap_ms) {
    return f > 0.0 && busy_max > 0.0 && cap_ms > 0.0 && std::min(f, kMaxFloor) / (1.0 - std::min(f, kMaxFloor)) * busy_max >= cap_ms;
}

/// Whether a stage paces after this chunk at all: the floor is on, an overlapped read runs, at least one slot decodes
/// (nobody to give the GPUs to otherwise), and nothing asks the read to end or give way (a stop/abort, an armed
/// BYIELD) - those are also the conditions the wait itself breaks on.
inline bool should_pace(double f, bool overlapped_read, int decoding_slots, bool stop, bool yield_armed) {
    return f > 0.0 && overlapped_read && decoding_slots > 0 && !stop && !yield_armed;
}

}  // namespace strata::program::decode_floor
