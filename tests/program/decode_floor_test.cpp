// decode_floor.hpp: STRATA_OVERLAP_DECODE_FLOOR's parsing and pause arithmetic (synthetic: no model, no GPU).
#include "strata/program/decode_floor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace df = strata::program::decode_floor;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)
static bool near(double a, double b, double eps = 1e-9) { return std::fabs(a - b) <= eps; }

int main() {
    // parse_floor: off unless a positive number; clamped to kMaxFloor
    CHECK(df::parse_floor(nullptr) == 0.0);
    CHECK(df::parse_floor("") == 0.0);
    CHECK(df::parse_floor("0") == 0.0);
    CHECK(df::parse_floor("-0.3") == 0.0);
    CHECK(df::parse_floor("abc") == 0.0);
    CHECK(df::parse_floor("nan") == 0.0);
    CHECK(near(df::parse_floor("0.33"), 0.33));
    CHECK(near(df::parse_floor("0.5"), 0.5));
    CHECK(df::parse_floor("1") == df::kMaxFloor);
    CHECK(df::parse_floor("7") == df::kMaxFloor);
    // parse_cap_ms: the default unless a positive number; at most kMaxCapMs
    CHECK(df::parse_cap_ms(nullptr) == df::kDefaultCapMs);
    CHECK(df::parse_cap_ms("") == df::kDefaultCapMs);
    CHECK(df::parse_cap_ms("0") == df::kDefaultCapMs);
    CHECK(df::parse_cap_ms("-5") == df::kDefaultCapMs);
    CHECK(df::parse_cap_ms("x") == df::kDefaultCapMs);
    CHECK(df::parse_cap_ms("80") == 80.0);
    CHECK(df::parse_cap_ms("1e9") == df::kMaxCapMs);
    // pause_ms: off, nothing measured or no cap -> 0
    CHECK(df::pause_ms(0.0, 100.0, 40.0) == 0.0);
    CHECK(df::pause_ms(-1.0, 100.0, 40.0) == 0.0);
    CHECK(df::pause_ms(0.33, 0.0, 40.0) == 0.0);
    CHECK(df::pause_ms(0.33, -3.0, 40.0) == 0.0);
    CHECK(df::pause_ms(0.33, 100.0, 0.0) == 0.0);
    // f / (1 - f) x busy: paused / (busy + paused) == f below the cap
    CHECK(near(df::pause_ms(0.5, 30.0, 40.0), 30.0));
    CHECK(near(df::pause_ms(0.25, 60.0, 40.0), 20.0));
    for (double f : {0.1, 0.2, 0.25, 1.0 / 3.0, 0.5}) {
        const double busy = 20.0, p = df::pause_ms(f, busy, 1e6);
        CHECK(near(p / (busy + p), f, 1e-12));
    }
    // the cap binds: a ~112 ms chunk at f = 1/3 asks 56 ms, gets 40
    CHECK(near(df::pause_ms(1.0 / 3.0, 112.0, 40.0), 40.0));
    CHECK(near(df::pause_ms(0.5, 112.0, df::kDefaultCapMs), df::kDefaultCapMs));
    // f above kMaxFloor is clamped here too (never a division by ~0)
    CHECK(near(df::pause_ms(1.0, 10.0, 1e6), df::kMaxFloor / (1.0 - df::kMaxFloor) * 10.0));
    // monotone in busy and in f
    CHECK(df::pause_ms(0.3, 50.0, 1e6) < df::pause_ms(0.3, 60.0, 1e6));
    CHECK(df::pause_ms(0.2, 50.0, 1e6) < df::pause_ms(0.3, 50.0, 1e6));
    // aligned_pause_ms: off / nothing measured -> 0; the slowest stage pauses pause_ms, the others up to its period
    CHECK(df::aligned_pause_ms(0.0, 100.0, 112.0, 40.0) == 0.0);
    CHECK(df::aligned_pause_ms(0.3, 0.0, 112.0, 40.0) == 0.0);
    CHECK(near(df::aligned_pause_ms(0.25, 60.0, 60.0, 40.0), 20.0));
    CHECK(near(df::aligned_pause_ms(0.25, 60.0, 0.0, 40.0), 20.0));     // (no other stage measured yet)
    CHECK(near(df::aligned_pause_ms(0.25, 120.0, 60.0, 40.0), 40.0));   // (its own value is the newer maximum)
    CHECK(near(df::aligned_pause_ms(0.25, 48.0, 60.0, 40.0), 32.0));
    // an outlier on another stage: the alignment part is at most the stage's own busy time
    CHECK(near(df::aligned_pause_ms(0.25, 50.0, 500.0, 40.0), 40.0 + 50.0));
    // capped
    CHECK(df::capped(1.0 / 3.0, 112.0, 40.0));
    CHECK(!df::capped(0.25, 112.0, 40.0));
    CHECK(!df::capped(0.0, 112.0, 40.0));
    // the four stages of a split (stage 0 has 14 layers, the others 12/11/11), simulated as Prefill chains them:
    // stage k computes chunk c (S_k), pauses (the hook, before the hand-off), then hands it on once stage k+1 has
    // finished chunk c-1; stage k+1 starts it then, stage 0 starts c+1 then.  With the aligned pauses all four GPUs'
    // prompt streams idle together for f of the period (the cap's share where it binds) and the read's period grows
    // only by the slowest stage's pause; equal-length pauses (the slowest stage's) leave less common idle time, and a
    // pause at stage 0 alone (the should_yield point) almost none
    const double S[4] = {112.0, 96.0, 88.0, 88.0};
    enum Mode { kAligned, kEqual, kStage0 };
    auto simulate = [&](double f, double cap, Mode mode, double& period) {
        constexpr int K = 4, N = 80;
        static double start[K][N], hand[K][N];
        for (int c = 0; c < N; ++c)
            for (int k = 0; k < K; ++k) {
                start[k][c] = k > 0 ? hand[k - 1][c] : (c > 0 ? hand[0][c - 1] : 0.0);
                const double p = mode == kAligned ? df::aligned_pause_ms(f, S[k], S[0], cap)
                               : mode == kEqual   ? df::pause_ms(f, S[0], cap)
                               : (k == 0 ? df::pause_ms(f, S[0], cap) : 0.0);
                const double done = start[k][c] + S[k] + p;
                hand[k][c] = k + 1 < K && c > 0 ? std::max(done, hand[k + 1][c - 1]) : done;
            }
        period = start[0][N - 1] - start[0][N - 2];
        // the share of [start[0][N-21], start[0][N-1]) in which no stage computes
        const double t0 = start[0][N - 21], t1 = start[0][N - 1];
        int64_t all_idle = 0, n = 0;
        for (double t = t0; t < t1; t += 0.01, ++n) {
            bool busy = false;
            for (int k = 0; k < K && !busy; ++k)
                for (int c = 0; c < N && !busy; ++c) busy = t >= start[k][c] && t < start[k][c] + S[k];
            all_idle += !busy;
        }
        return (double) all_idle / (double) n;
    };
    for (double f : {0.25, 1.0 / 3.0, 0.5}) {
        double period = 0.0;
        const double idle = simulate(f, 1e6, kAligned, period);
        CHECK(near(period, S[0] / (1.0 - f), 1e-6));   // the read loses only the slowest stage's pause
        CHECK(near(idle, f, 2e-3));                    // all four GPUs idle together for f of the period
        double pc = 0.0;
        const double idle_c = simulate(f, 40.0, kAligned, pc);
        CHECK(near(pc, S[0] + std::min(f / (1.0 - f) * S[0], 40.0), 1e-6));
        CHECK(near(idle_c, (pc - S[0]) / pc, 2e-3));
        double pe = 0.0, p0 = 0.0;
        CHECK(simulate(f, 1e6, kEqual, pe) < idle - 0.02);
        CHECK(simulate(f, 1e6, kStage0, p0) < idle - 0.02);
    }
    // should_pace: every condition matters
    CHECK(df::should_pace(0.3, true, 1, false, false));
    CHECK(!df::should_pace(0.0, true, 1, false, false));
    CHECK(!df::should_pace(0.3, false, 1, false, false));
    CHECK(!df::should_pace(0.3, true, 0, false, false));
    CHECK(!df::should_pace(0.3, true, 1, true, false));
    CHECK(!df::should_pace(0.3, true, 1, false, true));
    if (fails == 0) std::printf("decode_floor_test: all passed\n");
    return fails == 0 ? 0 : 1;
}
