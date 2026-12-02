// include/strata/program/decode_floor.hpp - STRATA_OVERLAP_DECODE_FLOOR: how long an overlapped prompt read's stage
// pauses after a chunk so the decoding slots get the GPUs (header-only: it is arithmetic).
//
// An overlapped read (STRATA_PIPE_OVERLAP) keeps every GPU of the layer split busy with its prompt chunks, and Ampere
// does not preempt a running block, so the slots' windows beside it lose 77-98 % of their decode.  With a floor f
// every stage, after each finished chunk (its stream synchronized and, on the last stage, its on_chunk done; before
// the hand-off to the next stage), waits until the pipeline's next tick:
//     period = busy_max + p,  p = f / (1 - f) x busy_max (at most the cap, if one is set),  pause_k = period - busy_k
// busy_k: stage k's own time on its chunk (Prefill::chunk_started to the end of its hook, none of its waits for the
// neighbours, so a pause never feeds back into the next measurement); busy_max: the largest of the stages' latest.
// A stage starts its chunk when the stage before hands it on, so when every stage ends its chunk + pause at the same
// period all hand-offs fall on the same tick and the prompt streams of ALL GPUs idle together for the last p of each
// period: the windows run then.  The faster stages only move idle time they had anyway (waiting for their input)
// into that stretch, so the read loses just the slowest stage's pause: its time grows to about busy/(1-f)
// (busy + cap where the cap binds).
// A pause at the first stage alone (MODE=stage0, kept for the A/B) gives every GPU the same idle SHARE per period in
// the chain model (period busy_0 + p, stage k idle period - busy_k), but the idle stretches are staggered by about
// one stage's chunk from GPU to GPU instead of falling together; equal-length pauses on every stage drift apart down
// a chain of unequal stages (14/12/11/11 layers).  Whether the alignment matters for the windows (a group needs every
// stage in turn) is for the A/B to show, not this model.  Only the timing changes: the same chunks in the same
// order, so the outputs stay bit-identical.
#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "strata/program/batch_read.hpp"

namespace strata::program::decode_floor {

/// The largest floor taken (a higher value is clamped: f = 1 would stop the read).
inline constexpr double kMaxFloor = 0.9;
/// STRATA_OVERLAP_DECODE_FLOOR_CAP_MS when unset: 0, no cap - f alone sets the floor.  (A cap of 40 ms would turn
/// a ~112 ms chunk's f = 1/3 or 1/2 into 40/152 = 26 %; the wait already breaks within 1 ms on a stop, an abort or an
/// armed BYIELD, so a cap is only an A/B knob or a guard against outliers.)
inline constexpr double kDefaultCapMs = 0.0;
/// The largest cap taken, and the hard bound on one pause with no cap (an outlier chunk of seconds at f = 0.9 would
/// otherwise ask for 9x that).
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

/// STRATA_OVERLAP_DECODE_FLOOR_CAP_MS: unset, empty, not a number or <= 0 -> 0 (no cap); at most kMaxCapMs.
inline double parse_cap_ms(const char* v) {
    if (v == nullptr || v[0] == '\0') return kDefaultCapMs;
    char* end = nullptr;
    const double c = std::strtod(v, &end);
    if (end == v || !(c > 0.0)) return kDefaultCapMs;
    return std::min(c, kMaxCapMs);
}

/// STRATA_OVERLAP_DECODE_FLOOR_MODE: "stage0" -> only the first stage pauses (its own pause_ms, after its chunk), the
/// A/B against the aligned rule; anything else (unset) -> every stage pauses to the common period.
enum class Mode { aligned, stage0 };
inline Mode parse_mode(const char* v) {
    return v != nullptr && std::strcmp(v, "stage0") == 0 ? Mode::stage0 : Mode::aligned;
}

/// The pause after a chunk whose stage was busy busy_ms: f/(1-f) x busy_ms, at most cap_ms (<= 0: no cap), never more
/// than kMaxCapMs.  0 when the floor is off or nothing was measured (busy_ms <= 0: the stage's first chunk of a read).
/// It is piped_decode_budget_ms (batch_read.hpp: the decode time between two pieces of a piecewise read) with the
/// share f/(1-f): paused / (busy + paused) = f.
inline double pause_ms(double f, double busy_ms, double cap_ms) {
    if (!(f > 0.0) || !(busy_ms > 0.0)) return 0.0;
    f = std::min(f, kMaxFloor);
    return std::min(piped_decode_budget_ms(busy_ms, f / (1.0 - f), cap_ms, 0.0), kMaxCapMs);
}

/// The share of a stage's time it paused: paused / (busy + paused); 0 when nothing was measured.  The summary line's
/// "reached" (stage 0, the slowest, over the read: the share of the period the GPUs idled together).
inline double share(double busy_ms, double paused_ms) {
    const double t = std::max(0.0, busy_ms) + std::max(0.0, paused_ms);
    return t > 0.0 ? std::max(0.0, paused_ms) / t : 0.0;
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

/// Whether the period's pause is the cap or the hard bound (the summary line counts those chunks).
inline bool capped(double f, double busy_max, double cap_ms) {
    if (!(f > 0.0) || !(busy_max > 0.0)) return false;
    const double ff = std::min(f, kMaxFloor), want = ff / (1.0 - ff) * busy_max;
    return want >= (cap_ms > 0.0 ? std::min(cap_ms, kMaxCapMs) : kMaxCapMs);
}

/// Whether the slots beside the read actually decode, so a pause has someone to give the GPUs to: a slot is active
/// (not stopped, not the one being read into) AND a pipelined group is in flight or the groups produced a row within
/// kProgressWindowMs.  Active slots whose groups cannot start during the read (no captured layout, parked) produce
/// nothing: the read does not pause for them (they run after it).
inline constexpr double kProgressWindowMs = 200.0;
inline bool decode_progresses(int active_slots, bool group_in_flight, double ms_since_last_row) {
    return active_slots > 0 && (group_in_flight || (ms_since_last_row >= 0.0 && ms_since_last_row <= kProgressWindowMs));
}

/// Whether a stage paces after this chunk at all: the floor is on, an overlapped read runs, at least one slot decodes
/// (nobody to give the GPUs to otherwise), and nothing asks the read to end or give way (a stop/abort, an armed
/// BYIELD) - those are also the conditions the wait itself breaks on.
inline bool should_pace(double f, bool overlapped_read, int decoding_slots, bool stop, bool yield_armed) {
    return f > 0.0 && overlapped_read && decoding_slots > 0 && !stop && !yield_armed;
}

}  // namespace strata::program::decode_floor
