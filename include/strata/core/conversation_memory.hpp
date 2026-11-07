#pragma once

#include <cstdint>
#include <istream>
#include <optional>
#include <string>

namespace strata::core {

// The RAM a runtime allocation (parking a conversation, saving or restoring a session file) may still take.
//
// available_host_bytes() is the smallest of
//   * MemAvailable (Windows: the available physical memory);
//   * the room under every memory limit of this process's cgroup and of each ancestor visible under
//     /sys/fs/cgroup (cgroup v2: memory.max and memory.high, each minus usage; cgroup v1:
//     memory.limit_in_bytes minus memory.usage_in_bytes);
//   * the operator's own cap, when one is set (--memory-limit-mib / STRATA_MEMORY_LIMIT_MIB): that many MiB minus
//     what the container uses now - the top visible cgroup's memory.current, or MemTotal - MemAvailable when the
//     cgroup files cannot be read.  For a container whose real limit sits on a parent cgroup it cannot see.
//
// Usage is memory.current as the kernel reports it, less one reclaimable kind: the clean inactive file cache of the
// same group (memory.stat inactive_file, v1 total_inactive_file, less dirty and writeback pages, never more than
// memory.current), which the kernel gives back at memory.high or the limit before it kills anything.  Nothing else is
// credited: active_file holds mlocked pages, and shmem is the pinned complements and the KV pool.  A memory.stat that
// is missing or unparsable gives no credit (it does not make the sample unknown).
// Pinned, locked and shared memory stays charged in full: a hard-limit kill is worse than a skipped park.
//
// Unknown telemetry is deliberately distinct from a measured zero.  A limit file that exists but cannot be parsed
// makes the sample unknown (fail closed); a file that is absent (no such controller, not mounted) is ignored.
// Not a reservation: other writers can take the room after the sample.

enum class MemorySource { meminfo, cgroup, flag };

const char* memory_source_name(MemorySource source);

/// One sample.  `available` is the smallest term; `source`, `limit` and `current` describe the term that was the
/// smallest (meminfo: MemTotal and MemTotal - MemAvailable; cgroup: that group's limit and memory.current; flag: the
/// operator's cap and the usage it was measured against).  `mem_available` is MemAvailable by itself (0 if unknown).
struct HostMemoryReading {
    uint64_t available = 0;
    MemorySource source = MemorySource::meminfo;
    uint64_t limit = 0;
    uint64_t current = 0;        ///< memory.current (meminfo: MemTotal - MemAvailable), before the credit
    uint64_t credit = 0;         ///< the clean inactive file cache counted as reclaimable (0 for meminfo)
    uint64_t mem_available = 0;
};

/// The files the sampler reads; the defaults are the real ones (tests point them at a fixture directory).
struct MemoryProbePaths {
    std::string meminfo = "/proc/meminfo";
    std::string self_cgroup = "/proc/self/cgroup";
    std::string cgroup_root = "/sys/fs/cgroup";
};

/// The operator's cap in bytes for the container/cgroup this engine runs in (0 = none).  Set once at start.
void set_memory_limit_bytes(uint64_t bytes);
uint64_t memory_limit_bytes();

/// Linux: reads `paths`.  `explicit_limit` 0 = no operator cap.  nullopt when the RAM cannot be determined.
std::optional<HostMemoryReading> sample_host_memory(const MemoryProbePaths& paths, uint64_t explicit_limit);

/// The real files (Windows: GlobalMemoryStatusEx) and the cap set by set_memory_limit_bytes().
std::optional<HostMemoryReading> sample_host_memory();

std::optional<uint64_t> available_host_bytes();

/// #3493: the conversation cache budget (MiB) --serve uses when --conversation-cache-mib was not given, from the RAM that is available
/// once the model is loaded: 40% of what is left above the parking floor, at most 8192 (four 100K-token agent conversations were
/// parked in 8 GiB in the report), in steps of 256, and 0 (off) when less than 1024 would be left to give.  Unknown telemetry: 0.
inline int64_t auto_conversation_cache_mib(std::optional<uint64_t> available, int64_t min_free_mib) {
    if (!available) return 0;
    const int64_t usable = (int64_t) (*available >> 20) - min_free_mib;
    if (usable <= 0) return 0;
    int64_t mib = usable * 2 / 5;
    if (mib > 8192) mib = 8192;
    mib -= mib % 256;
    return mib >= 1024 ? mib : 0;
}

std::optional<uint64_t> conversation_mem_available(std::istream& meminfo);

inline bool conversation_memory_admit(std::optional<uint64_t> available,
                                      uint64_t allocation, uint64_t floor) {
    return available && *available >= floor && allocation <= *available - floor;
}

// ---- STRATA_GATE_EVICT=1 (default off): the physical-RAM gates' evict-to-fit loop with a stop rule (#3115)
//
// The gates in generate.cpp (a park's admission, a batch slot's capture) evict the least recently active parked
// conversations until the reading admits the allocation.  Whether an eviction raises the next reading depends on the
// allocator (conversation_alloc.hpp, STRATA_CONV_MMAP): with plain malloc, glibc keeps what an eviction frees in its
// arenas, MemAvailable stays where it was, and the old loop emptied the whole cache and refused anyway (measured on the
// production host).  This loop evicts one entry at a time as before, but
//   * not at all when evicting every evictable entry could not cover the need even if all of it came back
//     (available + evictable < allocation + floor), or when the reading is unknown (the old loop evicted everything
//     against an unknown reading, which never admits);
//   * stops when the rest of the cache could no longer cover the need from the current reading;
//   * stops after `stall_limit` evictions in a row that each did not raise the reading by at least half of the
//     evicted entry's accounted bytes (gate_evict_returned) - the memory is not coming back to the kernel, so
//     further evictions only throw away cache for nothing.  A returning eviction resets the count.
// Not a reservation and not exact: other writers move the reading between samples, which is what the half-size
// margin and the k-in-a-row rule absorb (a lone noisy sample stops nothing).

/// Did one eviction give its memory back?  `before`/`after` the readings around it, `freed` its accounted bytes.
/// An unknown reading on either side counts as not returned.
inline bool gate_evict_returned(std::optional<uint64_t> before, std::optional<uint64_t> after, uint64_t freed) {
    return before && after && *after >= *before && *after - *before >= freed / 2;
}

/// Could evicting `evictable` bytes, all of them returned, let `allocation` in above `floor`?  Unknown: no.
inline bool gate_evict_can_help(std::optional<uint64_t> available, uint64_t evictable, uint64_t allocation,
                                uint64_t floor) {
    if (!available) return false;
    const uint64_t best = evictable > UINT64_MAX - *available ? UINT64_MAX : *available + evictable;
    return conversation_memory_admit(best, allocation, floor);
}

struct GateEvictOutcome {
    bool admitted = false;   ///< the last reading admits the allocation
    bool hopeless = false;   ///< stopped (or never started) because the evictable rest could not cover the need
    bool stalled = false;    ///< stopped after stall_limit evictions in a row that did not raise the reading
    size_t evicted = 0;
    uint64_t freed = 0;      ///< the evicted entries' accounted bytes
    std::optional<uint64_t> first, last;   ///< the readings before the first eviction and after the last
    /// the reading's change from first to last in bytes (0 when either is unknown)
    int64_t rose() const { return first && last ? (int64_t) (*last - *first) : 0; }
};

/// The loop.  sample(): the guard's reading (std::optional<uint64_t>); victim_bytes(): the accounted bytes of the entry
/// evict() would take next (std::optional<uint64_t>, nullopt: none can go); evict(): evicts it (false: none went).
/// `evictable`: the accounted bytes of every entry that can go.  `max_evictions` bounds the loop (the cache's slots).
template<class Sample, class VictimBytes, class Evict>
GateEvictOutcome gate_evict_to_fit(Sample&& sample, VictimBytes&& victim_bytes, Evict&& evict, uint64_t evictable,
                                   uint64_t allocation, uint64_t floor, size_t max_evictions,
                                   unsigned stall_limit = 2) {
    GateEvictOutcome out;
    std::optional<uint64_t> now = sample();
    out.first = now;
    unsigned stalls = 0;
    for (;;) {
        if (conversation_memory_admit(now, allocation, floor)) { out.admitted = true; break; }
        if (!gate_evict_can_help(now, evictable - out.freed, allocation, floor)) { out.hopeless = true; break; }
        if (out.evicted >= max_evictions) break;
        const std::optional<uint64_t> bytes = victim_bytes();
        if (!bytes || !evict()) break;
        ++out.evicted;
        out.freed += *bytes > evictable - out.freed ? evictable - out.freed : *bytes;
        const std::optional<uint64_t> after = sample();
        stalls = gate_evict_returned(now, after, *bytes) ? 0 : stalls + 1;
        now = after;
        if (stalls >= stall_limit && !conversation_memory_admit(now, allocation, floor)) { out.stalled = true; break; }
    }
    out.last = now;
    return out;
}

} // namespace strata::core
