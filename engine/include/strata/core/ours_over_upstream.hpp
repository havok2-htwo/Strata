#pragma once
// Where our series (v0.2.12 + perf3/ll10b) and upstream v0.2.28 each have a mechanism for the same memory, cache or copy,
// these rules decide which one runs, so the two never run side by side (no second SSD tier, no second park arena, no
// second batch-attention grouping).  With our switch set ours runs and upstream's equivalent is off; without it every rule
// returns upstream's own behaviour unchanged.  Pure functions of the environment values, pinned by ours_over_upstream_test.

#include <cstddef>

namespace strata::core {

/// STRATA_CONV_TIER_DIR (ours, conversation_tier.hpp) set: upstream's SSD tier (--conversation-spill-dir / its default
/// `<data>/conversation-spill` of a single-stage serve, conversation_spill.hpp) is not opened.  Both write the conversations
/// the RAM cache cannot keep; with both open the cache's victims went to ours, but upstream's still wrote the captures the RAM
/// floor refused, kept its own disk budget and folder and was searched before every restore (two tiers with different rules for
/// one cache).  `conv_tier_dir`: the variable's value (nullptr: unset).
inline bool upstream_spill_allowed(const char* conv_tier_dir) {
    return conv_tier_dir == nullptr || conv_tier_dir[0] == '\0';
}

/// STRATA_CONV_MMAP=1 (ours, conversation_alloc.hpp: every parked block of 64 KiB and more is its own mapping, its RAM back to
/// the kernel when freed): upstream's segment pool (STRATA_PARK_SEGPOOL_MIB, on by default since v0.2.16: a pre-touched arena that
/// serves those blocks first and keeps evicted ranges resident until it is shrunk) is off by default.  An explicit
/// STRATA_PARK_SEGPOOL_MIB=N still reserves one (a measurement of the two together).  `env_mib`: -1 unset, else the value
/// (0 off); `plan_mib`: the engine's default size (park_pool_plan).  Returns the MiB to reserve (0: none).
inline size_t park_segpool_mib(long long env_mib, size_t plan_mib, bool conv_mmap) {
    if (env_mib >= 0) return (size_t) env_mib;
    return conv_mmap ? 0 : plan_mib;
}

/// Whether the park pools' idle bytes count against --conversation-cache-mib (ConversationCache::set_pool, so make_room gives
/// them back before it evicts).  Upstream: whenever a segment pool or the checkpoint pool is on.  Under STRATA_CONV_MMAP=1 with
/// no segment pool, the checkpoint pool (STRATA_CKPT_POOL) stays outside the budget as in the v0.2.12 production series: at most
/// STRATA_CKPT_POOL_READY recycled checkpoints, which a full cache would otherwise free at every park, so every checkpoint save
/// paid its fresh pages again.  The RAM gates still shrink it before they evict a parked conversation.
inline bool park_pools_count_in_cache(bool segpool, bool ckpt_pool_on, bool conv_mmap) {
    if (segpool) return true;
    return ckpt_pool_on && !conv_mmap;
}

/// STRATA_QSA_SLOTS_STREAM=1 (ours: the slots launches on a streamed K/V cache when every row is another slot's) and
/// STRATA_BATCH_QSA_STREAM_OPT=1 (upstream #6548, opt-in: groups a window's rows per slot) pick the same batch window's QSA
/// path; both set, ours runs.  Returns whether upstream's grouping may run.
inline bool batch_qsa_stream_opt_allowed(bool stream_opt_env, bool qsa_slots_stream_env) {
    return stream_opt_env && !qsa_slots_stream_env;
}

}  // namespace strata::core
