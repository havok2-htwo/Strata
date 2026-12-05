// ours_over_upstream.hpp: with our switch set ours runs and upstream's equivalent is off; without it upstream's default.
#include "strata/core/ours_over_upstream.hpp"

#include <cstdio>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
}
}  // namespace

int main() {
    using namespace strata::core;
    // one SSD tier per cache
    check(upstream_spill_allowed(nullptr), "STRATA_CONV_TIER_DIR unset: upstream's SSD tier as stock");
    check(upstream_spill_allowed(""), "STRATA_CONV_TIER_DIR empty: as unset (ours is off then)");
    check(!upstream_spill_allowed("/media/raid0/strata-kvspill"), "STRATA_CONV_TIER_DIR set: upstream's SSD tier closed");

    // the segment pool under STRATA_CONV_MMAP
    check(park_segpool_mib(-1, 2048, false) == 2048, "no CONV_MMAP, unset: upstream's default arena");
    check(park_segpool_mib(0, 2048, false) == 0, "no CONV_MMAP, 0: off as stock");
    check(park_segpool_mib(512, 2048, false) == 512, "no CONV_MMAP, N: N as stock");
    check(park_segpool_mib(-1, 2048, true) == 0, "CONV_MMAP, unset: no arena (ours maps each block)");
    check(park_segpool_mib(1024, 2048, true) == 1024, "CONV_MMAP, explicit N: still reserved (a measurement)");
    check(park_segpool_mib(0, 2048, true) == 0, "CONV_MMAP, 0: off");

    // what counts against --conversation-cache-mib
    check(park_pools_count_in_cache(true, false, false), "segment pool, stock: counted");
    check(park_pools_count_in_cache(false, true, false), "checkpoint pool, stock: counted");
    check(!park_pools_count_in_cache(false, false, false), "no pool: nothing to count");
    check(!park_pools_count_in_cache(false, true, true), "CONV_MMAP, checkpoint pool only: outside the budget (v0.2.12)");
    check(park_pools_count_in_cache(true, true, true), "CONV_MMAP with an explicit segment pool: counted as upstream");

    // the batch window's QSA path
    check(batch_qsa_stream_opt_allowed(true, false), "STREAM_OPT alone: upstream's grouping");
    check(!batch_qsa_stream_opt_allowed(true, true), "both: ours (QSA_SLOTS_STREAM) runs");
    check(!batch_qsa_stream_opt_allowed(false, true), "ours alone: no grouping");
    check(!batch_qsa_stream_opt_allowed(false, false), "neither: off");

    if (failures) return 1;
    std::printf("ours_over_upstream_test: ok\n");
    return 0;
}
