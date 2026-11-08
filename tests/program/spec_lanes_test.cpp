// STRATA_SPEC_LANES's rules (include/strata/program/spec_lanes.hpp): the switch, the lane slots, the gate, the window
// size and one window's verdict (what goes out and what the slot keeps).  Header-only, CPU: no model, no GPU.
#include "strata/program/spec_lanes.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace sl = strata::program::spec_lanes;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
}  // namespace

int main() {
    // the switch: unset, empty and 0 are off (the default path); 2 is two lanes; anything else unsupported
    check(sl::env_lanes(nullptr) == 0, "unset is off");
    check(sl::env_lanes("") == 0, "empty is off");
    check(sl::env_lanes("0") == 0, "0 is off");
    check(sl::env_lanes("2") == 2, "2 is two lanes");
    check(sl::env_lanes("3") == 3, "3 is up to three lanes");
    check(sl::env_lanes("4") == 4, "4 is up to four lanes");
    check(sl::env_lanes("1") == -1, "1 is not supported");
    check(sl::env_lanes("5") == -1, "5 is not supported (four groups)");
    check(sl::env_lanes("22") == -1, "22 is not supported");
    check(sl::env_lanes("4x") == -1, "4x is not supported");

    // the lane slots: the server's spreading order (0, GS, ...): production --batch 16 in 4 groups -> 0 and 4
    int ls[4] = {-1, -1, -1, -1};
    check(sl::lane_slots(16, 4, 2, ls) && ls[0] == 0 && ls[1] == 4, "16 slots in 4 groups: 0, 4");
    check(sl::lane_slots(8, 2, 2, ls) && ls[0] == 0 && ls[1] == 4, "8 slots in 2 groups: 0, 4");
    check(sl::lane_slots(12, 4, 2, ls) && ls[0] == 0 && ls[1] == 3, "12 slots in 4 groups: 0, 3");
    check(!sl::lane_slots(16, 1, 2, ls), "one group: no lanes");
    check(!sl::lane_slots(0, 4, 2, ls), "no slots: no lanes");
    check(!sl::lane_slots(15, 4, 2, ls), "groups that do not divide the slots: no lanes");
    check(sl::lane_slots(16, 4, 4, ls) && ls[0] == 0 && ls[1] == 4 && ls[2] == 8 && ls[3] == 12,
          "16 slots in 4 groups, four lanes: 0, 4, 8, 12");
    check(sl::lane_slots(16, 4, 3, ls) && ls[2] == 8, "three lanes: 0, 4, 8");
    check(!sl::lane_slots(8, 2, 3, ls), "three lanes need three groups");

    // the gate: both lane slots active, nothing else, both lane_ok
    sl::Slot both[2] = {{true, true}, {true, true}};
    check(sl::gate(both, 2, false, false), "slots 0 and 4 active: lanes");
    check(!sl::gate(both, 2, true, false), "a third slot active: the pump");
    sl::Slot img[2] = {{true, true}, {true, false}};
    check(!sl::gate(img, 2, false, false), "an image / penalty slot: the pump");
    sl::Slot one[2] = {{true, true}, {false, false}};
    check(!sl::gate(one, 2, false, false), "one lane slot active: the pump (the default)");
    check(sl::gate(one, 2, false, true), "one lane slot active with STRATA_SPEC_LANES_ONE: its lane");
    sl::Slot none[2] = {{false, false}, {false, false}};
    check(!sl::gate(none, 2, false, true), "nothing active: no lanes");
    check(!sl::gate(img, 2, false, true), "one: an active slot that may not run in a lane stops them");

    // the generalized gates (up to four lanes): start with n_min .. L lane slots, keep while one decodes
    {
        sl::Slot s4[4] = {{true, true}, {true, true}, {false, false}, {false, false}};
        check(sl::lane_count(s4, 4, false) == 2, "two of four lane slots active");
        check(sl::gate_start(s4, 4, false, 2), "two users of up to four: lanes");
        check(!sl::gate_start(s4, 4, false, 4), "n_min 4 (every lane slot): not with two");
        check(!sl::gate_start(s4, 4, true, 2), "a fifth user on a non-lane slot: the pump");
        s4[2] = {true, true};
        s4[3] = {true, true};
        check(sl::gate_start(s4, 4, false, 2), "four users: four lanes");
        s4[1] = {true, false};
        check(!sl::gate_start(s4, 4, false, 2), "a penalty / image request on a lane slot: the pump for all");
        check(!sl::gate_keep(s4, 4, false, 2, true), "... and running lanes drain for it");
        sl::Slot k1[4] = {{false, false}, {true, true}, {false, false}, {false, false}};
        check(!sl::gate_start(k1, 4, false, 2), "one user: no start (the solo path)");
        check(sl::gate_start(k1, 4, false, 1), "one user with STRATA_SPEC_LANES_ONE: its lane");
        check(sl::gate_keep(k1, 4, false, 2, true), "keep: the last user's lane goes on");
        check(!sl::gate_keep(k1, 4, false, 2, false), "STRATA_SPEC_LANES_KEEP=0: it drains (M1b)");
        check(!sl::gate_keep(k1, 4, true, 2, true), "keep: another slot decoding drains it");
        sl::Slot k0[4] = {};
        check(!sl::gate_keep(k0, 4, false, 2, true), "keep: nothing left, the lanes end");
        // M1b's gate is gate_start with n_min = L
        sl::Slot two[2] = {{true, true}, {true, true}};
        check(sl::gate(two, 2, false, false) == sl::gate_start(two, 2, false, 2), "gate == gate_start(L)");
    }
    // HOLD=k: fresh lane slots wait until k are admitted
    {
        check(sl::env_hold(nullptr, 4) == 0 && sl::env_hold("0", 4) == 0, "HOLD unset / 0: off");
        check(sl::env_hold("1", 4) == 2, "HOLD=1 is M1b's (2)");
        check(sl::env_hold("3", 4) == 3 && sl::env_hold("4", 4) == 4, "HOLD=3, 4");
        check(sl::env_hold("4", 2) == 2, "HOLD past L: L");
        sl::Slot h[4] = {{true, true, true}, {false, false, false}, {false, false, false}, {false, false, false}};
        check(sl::hold(h, 4, false, 2), "one fresh, k 2: held");
        h[1] = {true, true, true};
        check(!sl::hold(h, 4, false, 2), "two fresh, k 2: they start");
        check(sl::hold(h, 4, false, 3), "two fresh, k 3: held");
        h[1].fresh = false;
        check(!sl::hold(h, 4, false, 3), "one has decoded already: not held");
        h[1].fresh = true;
        check(!sl::hold(h, 4, true, 3), "another slot decodes: not held");
        check(!sl::hold(h, 4, false, 0), "off");
        // (review) k 2 is M1b's rule: a lone fresh lane slot waits whether or not it may run in a lane; k 3 only lane_ok
        sl::Slot hx[4] = {{true, false, true}, {}, {}, {}};
        check(sl::hold(hx, 4, false, 2), "k 2: a lone fresh image request held (M1b)");
        check(!sl::hold(hx, 4, false, 3), "k 3: a slot that may not run in a lane is not held");
        hx[0].fresh = false;
        check(!sl::hold(hx, 4, false, 2), "k 2: not fresh: not held");
    }
    // the profile's defaults: STRATA_SPEC_LANES=2 alone is M1b (no sharing), 3 and 4 share
    {
        check(!sl::share_default(2) && sl::share_default(3) && sl::share_default(4), "share default: 3 and 4");
        check(sl::env_flag(nullptr, true) && !sl::env_flag(nullptr, false), "flag unset: the default");
        check(!sl::env_flag("", true) && !sl::env_flag("0", true), "flag empty / 0: off");
        check(sl::env_flag("1", false) && sl::env_flag("2", false) && !sl::env_flag("x", true), "flag 1, 2 on; junk off");
    }
    // the shared arenas: what a card allocates for L lanes
    {
        check(sl::own_arenas(2, true, true) == 0, "M1a + 2 lanes shared: no arena of their own");
        check(sl::own_arenas(4, true, true) == 2, "4 lanes shared: lanes 2 and 3");
        check(sl::own_arenas(3, true, false) == 2, "3 lanes without M1a: lanes 1 and 2");
        check(sl::own_arenas(2, false, true) == 2, "STRATA_LC_SHARE=0: one each (M1b)");
        check(sl::own_arenas(0, true, true) == 0, "no lanes: nothing");
        const int64_t A = 100ll << 20, S = 30ll << 20;   // production: 100 MiB arenas, 2 x 30 MiB snapshots (CUDA0)
        check(!sl::snaps_in_lane(2, true, true, S, A), "two lanes: the snapshots keep their own");
        check(sl::snaps_in_lane(3, true, true, S, A), "three lanes: the snapshots in lane 2's arena");
        check(!sl::snaps_in_lane(3, false, true, S, A), "not shared: their own");
        check(!sl::snaps_in_lane(3, true, false, S, A), "no solo pipeline: no snapshots");
        check(!sl::snaps_in_lane(3, true, true, 60ll << 20, A), "snapshots larger than half an arena: their own");
        check(!sl::snaps_in_lane(3, true, true, 0, A), "the last stage: none");
        // (review) bounded by the persistent tail (argmax_rows' counter, the constant 1), not the whole arena
        check(sl::snaps_in_lane(3, true, true, 50ll << 20, A), "2 x 50 MiB in a 100 MiB arena: fits the whole arena");
        check(!sl::snaps_in_lane(3, true, true, 50ll << 20, A - (1ll << 20)), "but not below a tail 1 MiB from the end");
        check(sl::snaps_in_lane(3, true, true, (50ll << 20) - 256, A - 512), "the boundary itself: fits");
        check(!sl::snaps_in_lane(3, true, true, (50ll << 20) - 255, A - 512), "one aligned row past it: not");
        const int64_t G = 25ll << 20;
        check(sl::lanes_cost(2, true, true, A, G, 2 * S, A) == 2 * G, "2 lanes: their graphs only");
        check(sl::lanes_cost(3, true, true, A, G, 2 * S, A) == A + 3 * G - 2 * S, "3 lanes: one arena, less the snapshots");
        check(sl::lanes_cost(4, true, true, A, G, 2 * S, A) == 2 * A + 4 * G - 2 * S, "4 lanes: two arenas");
        check(sl::lanes_cost(2, false, true, A, G, 2 * S, A) == 2 * A + 2 * G, "M1b's allocation");
        check(sl::lanes_cost(0, true, true, A, G, 2 * S, A) == 0, "no lanes: 0");
        // the region formula of the design: k*A + max(0, S - (k-1)*A) with k = max(1, L-1) (ver_b's arena included)
        for (int L = 2; L <= 4; ++L) {
            const int k = std::max(1, L - 1);
            const int64_t region = (int64_t) k * A + std::max<int64_t>(0, 2 * S - (int64_t) (k - 1) * A);
            const int64_t ours = A + sl::lanes_cost(L, true, true, A, 0, 2 * S, A) + 2 * S;   // ver_b + lanes + snapshots
            check(region == ours, "the design's region formula");
        }
    }
    // the boot's choice of L: the most lanes for which every card keeps the floor after the lazy allocations
    {
        const int64_t MiB = 1ll << 20, A = 100 * MiB, G = 25 * MiB, S = 30 * MiB;
        // (the lane drafters load before the caches; the second verifiers, the snapshots and their graphs are made
        // before the lanes: `free` is what is left then)
        auto cost = [&](int i, int L) { return sl::lanes_cost(L, true, true, A, G + 3 * MiB, i < 3 ? 2 * S : 0, A - MiB); };
        const int64_t f32[4] = {1090 * MiB, 1180 * MiB, 2050 * MiB, 1460 * MiB};   // ~production at 32K, at boot
        const int L32 = sl::fit_lanes(4, 4, f32, 141 * MiB, 768 * MiB, cost);
        check(L32 == 3, "32K: four asked, three fit");
        const int64_t f28[4] = {1319 * MiB, 1394 * MiB, 2300 * MiB, 1680 * MiB};
        check(sl::fit_lanes(4, 4, f28, 141 * MiB, 768 * MiB, cost) == 4, "28K: four fit");
        check(sl::fit_lanes(2, 4, f28, 141 * MiB, 768 * MiB, cost) == 2, "Lmax 2: two");
        const int64_t tiny[4] = {800 * MiB, 800 * MiB, 800 * MiB, 800 * MiB};
        check(sl::fit_lanes(4, 4, tiny, 141 * MiB, 768 * MiB, cost) == 0, "no room: none");
        check(sl::room_ok(1000 * MiB, 141 * MiB, 768 * MiB) && !sl::room_ok(900 * MiB, 141 * MiB, 768 * MiB), "room_ok");
        // STRATA_LC_SHARE off (M1b's rule, generalised): 200 MiB per lane, the floor before them, nothing lazy
        auto m1b = [&](int, int L) { return (int64_t) L * 200 * MiB; };
        const int64_t f1168[4] = {1168 * MiB, 1300 * MiB, 2000 * MiB, 1400 * MiB};
        check(sl::fit_lanes(2, 4, f1168, 0, 768 * MiB, m1b) == 2, "M1b: 400 + 512 + 256 = 1168 MiB free: two lanes");
        const int64_t f1167[4] = {1167 * MiB, 1300 * MiB, 2000 * MiB, 1400 * MiB};
        check(sl::fit_lanes(2, 4, f1167, 0, 768 * MiB, m1b) == 0, "M1b: 1167 MiB: none");
    }

    // the window size: the serial loop's rule (drafts while their probability is >= spec_min_p), the context room
    const float pr[3] = {0.9f, 0.6f, 0.4f};
    check(sl::window_size(pr, 3, 4, 0.5, 1000) == 3, "min_p 0.5: two drafts");
    check(sl::window_size(pr, 3, 4, 0.0, 1000) == 4, "min_p 0: all three drafts");
    check(sl::window_size(pr, 3, 4, 0.95, 1000) == 1, "first draft below min_p: one row");
    check(sl::window_size(pr, 1, 4, 0.0, 1000) == 2, "only one draft available");
    check(sl::window_size(pr, 3, 4, 0.0, 2) == 2, "two cells of context left");
    check(sl::window_size(pr, 3, 2, 0.0, 1000) == 2, "--mtp-max-t 2");
    check(sl::window_size(pr, 0, 4, 0.0, 1000) == 1, "no drafts: one row");

    auto never = [](int32_t) { return false; };
    auto eos7 = [](int32_t y) { return y == 7; };
    {   // all drafts accepted: every pick goes out, every row is kept
        const int32_t tok[4] = {10, 11, 12, 13}, out[4] = {11, 12, 13, 14};
        const sl::Verdict v = sl::verdict(tok, out, 4, 100, 5, 1000, false, 4096, never);
        check(v.a == 3 && v.emit == 4 && v.commit == 4 && v.fin == nullptr, "all accepted");
    }
    {   // the second draft rejected: picks 0 and 1 go out (the second is the correction), rows 0 and 1 kept
        const int32_t tok[4] = {10, 11, 99, 13}, out[4] = {11, 12, 13, 14};
        const sl::Verdict v = sl::verdict(tok, out, 4, 100, 5, 1000, false, 4096, never);
        check(v.a == 1 && v.emit == 2 && v.commit == 2 && v.fin == nullptr, "one accepted");
    }
    {   // an end token inside the accepted run: it goes out, the slot ends, the rows after it are not kept
        const int32_t tok[4] = {10, 11, 7, 13}, out[4] = {11, 7, 13, 14};
        const sl::Verdict v = sl::verdict(tok, out, 4, 100, 5, 1000, false, 4096, eos7);
        check(v.a == 3 && v.emit == 2 && v.commit == 2 && v.fin != nullptr && std::strcmp(v.fin, "stop") == 0,
              "end token at pick 1");
    }
    {   // max_new reached inside the window
        const int32_t tok[4] = {10, 11, 12, 13}, out[4] = {11, 12, 13, 14};
        const sl::Verdict v = sl::verdict(tok, out, 4, 100, 8, 10, false, 4096, never);
        check(v.emit == 2 && v.commit == 2 && v.fin != nullptr && std::strcmp(v.fin, "length") == 0, "max_new at pick 1");
    }
    {   // BSTOP: the first pick goes out, then the slot ends (the pump's rule)
        const int32_t tok[4] = {10, 11, 12, 13}, out[4] = {11, 12, 13, 14};
        const sl::Verdict v = sl::verdict(tok, out, 4, 100, 5, 1000, true, 4096, never);
        check(v.emit == 1 && v.commit == 1 && v.fin != nullptr && std::strcmp(v.fin, "cancel") == 0, "stop at pick 0");
    }
    {   // the context: the pump ends a slot once its fed token's position + 2 passes max_context (a window that just
        // fits, positions 100..102 of 103: the third pick is the last)
        const int32_t tok[3] = {10, 11, 12}, out[3] = {11, 12, 13};
        const sl::Verdict v = sl::verdict(tok, out, 3, 100, 5, 1000, false, 103, never);
        check(v.emit == 3 && v.commit == 3 && v.fin != nullptr && std::strcmp(v.fin, "length") == 0, "context end");
        const sl::Verdict w = sl::verdict(tok, out, 3, 100, 5, 1000, false, 104, never);
        check(w.emit == 3 && w.fin == nullptr, "one cell more: it goes on");
    }
    {   // a one-row window
        const int32_t tok[1] = {10}, out[1] = {11};
        const sl::Verdict v = sl::verdict(tok, out, 1, 100, 5, 1000, false, 4096, never);
        check(v.a == 0 && v.emit == 1 && v.commit == 1 && v.fin == nullptr, "one row");
    }

    if (failures == 0) std::printf("spec_lanes_test: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
