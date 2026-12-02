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
    // the four stages of a split (stage 0 has 14 layers, the others 12/11/11): busy is each stage's own compute for the
    // chunk (no waits for its neighbours), so the pause does not feed back into it.  The pipeline runs at the slowest
    // stage's compute + pause; every GPU's prompt stream then idles at least f of that period (the cap aside), the
    // slowest exactly f - a pause at stage 0 alone would leave stages 1-3 busy with the chunks already handed on
    for (double f : {0.25, 1.0 / 3.0, 0.5, 0.6}) {
        const double S[4] = {112.0, 96.0, 88.0, 88.0};
        double period = 0.0;
        for (double s : S) period = std::max(period, s + df::pause_ms(f, s, 1e6));
        for (double s : S) CHECK((period - s) / period >= f - 1e-12);
        CHECK(near((period - S[0]) / period, f, 1e-12));
        // with the 40 ms cap the slowest stage idles 40 / (112 + 40)
        double pc = 0.0;
        for (double s : S) pc = std::max(pc, s + df::pause_ms(f, s, 40.0));
        CHECK(near((pc - S[0]) / pc, std::min(f, 40.0 / 152.0), 1e-12));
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
