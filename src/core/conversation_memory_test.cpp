#include "strata/core/conversation_memory.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

using namespace strata::core;
namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
}

int main() {
    for (const char* text : {"", "MemFree: 100 kB\n", "MemAvailable: -1 kB\n",
                            "MemAvailable: +1 kB\n", "MemAvailable: 1 MB\n",
                            "MemAvailable: 1\n", "MemAvailable: 1x kB\n",
                            "MemAvailable: 18446744073709551615 kB\n",
                            "MemAvailable: 18446744073709551616 kB\n",
                            "MemAvailable: 1 kB trailing\n",
                            "MemAvailable: 1 kB\nMemAvailable: 2 kB\n"}) {
        std::istringstream input(text);
        check(!conversation_mem_available(input), "missing/malformed telemetry is unknown");
    }
    std::istringstream normal("MemTotal: 999999 kB\nMemAvailable:    12345 kB\nSwapFree: 777 kB\n");
    check(conversation_mem_available(normal) == 12345ULL * 1024, "only MemAvailable is counted");
    std::istringstream zero("MemAvailable: 0 kB");
    check(conversation_mem_available(zero) == 0, "zero available memory is known");
    std::istringstream broken("MemAvailable: 123 kB\n");
    broken.setstate(std::ios::badbit);
    check(!conversation_mem_available(broken), "I/O failure declines admission");
    check(!conversation_memory_admit({}, 0, 0), "unknown fails closed even with zero floor");
    check(conversation_memory_admit(100, 40, 60), "exact allocation plus floor fits");
    check(!conversation_memory_admit(99, 40, 60), "one byte below required memory rejected");
    check(!conversation_memory_admit(59, 0, 60), "floor subtraction cannot underflow");
    check(conversation_memory_admit(60, 0, 60), "post-capture floor check");
    check(!conversation_memory_admit(100, std::numeric_limits<uint64_t>::max(), 1), "allocation arithmetic cannot overflow");
    check(conversation_memory_admit(std::numeric_limits<uint64_t>::max(),
                                   std::numeric_limits<uint64_t>::max(), 0), "maximal exact bound");
    check(!conversation_memory_admit(std::numeric_limits<uint64_t>::max(),
                                    std::numeric_limits<uint64_t>::max(), 1), "maximal sum overflow rejected");
    // #3493: the budget used when --conversation-cache-mib is not given
    const auto GiB = [](uint64_t n) { return n << 30; };
    check(auto_conversation_cache_mib({}, 2560) == 0, "unknown telemetry: no cache");
    check(auto_conversation_cache_mib(GiB(2), 2560) == 0, "below the parking floor: off");
    check(auto_conversation_cache_mib(GiB(4), 2560) == 0, "4 GiB free: 40% of 1.5 GiB is under 1 GiB: off");
    check(auto_conversation_cache_mib(GiB(8), 2560) == 2048, "8 GiB free: 40% of 5.5 GiB, in steps of 256");
    check(auto_conversation_cache_mib(GiB(20), 2560) == 7168, "20 GiB free: 40% of 17.5 GiB");
    check(auto_conversation_cache_mib(GiB(40), 2560) == 8192, "capped at 8 GiB");
    check(auto_conversation_cache_mib(GiB(1000), 0) == 8192, "a big server: still the cap");
    check(auto_conversation_cache_mib(GiB(40), 1000000) == 0, "a floor above the RAM: off, no underflow");
    // ---- STRATA_GATE_EVICT: gate_evict_to_fit's stop rule against a fake cache and a fake reading
    check(gate_evict_returned(100, 150, 100), "an eviction that raised the reading by half its size returned");
    check(!gate_evict_returned(100, 149, 100), "one byte under half its size: not returned");
    check(!gate_evict_returned(100, 90, 0), "a falling reading is not returned, even for an empty entry");
    check(gate_evict_returned(100, 100, 1), "half of one byte rounds down: an unchanged reading counts");
    check(!gate_evict_returned({}, 200, 10) && !gate_evict_returned(100, {}, 10), "unknown on either side: not returned");
    check(gate_evict_can_help(50, 60, 40, 70), "all evictable back would just cover it");
    check(!gate_evict_can_help(50, 59, 40, 70), "one byte short even with everything back");
    check(!gate_evict_can_help({}, 1000, 0, 0), "unknown reading: evicting cannot be shown to help");
    check(gate_evict_can_help(std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max(), 1, 1),
          "available plus evictable saturates instead of wrapping");
    struct Fake {
        std::vector<uint64_t> entries;   // accounted bytes, oldest first
        std::vector<uint64_t> returns;   // what the k-th eviction gives back to the reading (default: all of it)
        std::optional<uint64_t> avail;
        size_t samples = 0, evicted = 0;
        uint64_t evictable() const { uint64_t n = 0; for (uint64_t e : entries) n += e; return n; }
        GateEvictOutcome run(uint64_t allocation, uint64_t floor, size_t max_evictions) {
            return gate_evict_to_fit(
                [&]() -> std::optional<uint64_t> { ++samples; return avail; },
                [&]() -> std::optional<uint64_t> {
                    return entries.empty() ? std::nullopt : std::optional<uint64_t>(entries.front());
                },
                [&] {
                    if (entries.empty()) return false;
                    const uint64_t back = evicted < returns.size() ? returns[evicted] : entries.front();
                    if (avail) *avail += back;
                    entries.erase(entries.begin());
                    ++evicted;
                    return true;
                },
                evictable(), allocation, floor, max_evictions);
        }
    };
    {   // it fits already: one reading, nothing evicted
        Fake f{{100, 100}, {}, 500};
        const auto r = f.run(100, 100, 8);
        check(r.admitted && r.evicted == 0 && f.samples == 1 && f.entries.size() == 2, "fits: nothing evicted");
    }
    {   // every eviction returns its memory: oldest first, stop as soon as it fits
        Fake f{{100, 100, 100, 100}, {}, 0};
        const auto r = f.run(150, 0, 8);
        check(r.admitted && r.evicted == 2 && r.freed == 200 && r.rose() == 200 && f.entries.size() == 2,
              "returning evictions: just enough of them, oldest first");
    }
    {   // malloc keeps everything (#3115): two evictions in a row gave nothing back - stop, the rest stays parked
        Fake f{{100, 100, 100, 100, 100}, {0, 0, 0, 0, 0}, 0};
        const auto r = f.run(150, 0, 8);
        check(!r.admitted && r.stalled && !r.hopeless && r.evicted == 2 && f.entries.size() == 3 && r.rose() == 0,
              "two non-returning evictions in a row stop the loop; the cache is not emptied for nothing");
    }
    {   // a returning eviction resets the count: stall, return, stall, stall -> stops after four
        Fake f{{100, 100, 100, 100, 100, 100}, {0, 100, 0, 0}, 0};
        const auto r = f.run(1000, 0, 8);
        check(r.evicted == 0 && r.hopeless, "600 evictable cannot cover 1000: nothing is evicted at all");
        Fake g{{100, 100, 100, 100, 100, 100}, {0, 100, 0, 0}, 0};
        const auto s = g.run(350, 0, 8);
        check(!s.admitted && s.stalled && s.evicted == 4 && s.rose() == 100 && g.entries.size() == 2,
              "the stall count is consecutive: a returning eviction in between resets it");
    }
    {   // half-returned is returned: 60 of 100 back each time, keeps going until it fits
        Fake f{{100, 100, 100, 100}, {60, 60, 60, 60}, 0};
        const auto r = f.run(150, 0, 8);
        check(r.admitted && r.evicted == 3 && r.rose() == 180, "evictions returning more than half their size go on");
    }
    {   // the rest can no longer cover it: stop early (hopeless), here after the first half-return
        Fake f{{100, 100, 100}, {50, 0, 0}, 0};
        const auto r = f.run(300, 0, 8);
        check(!r.admitted && r.hopeless && !r.stalled && r.evicted == 1 && f.entries.size() == 2,
              "after a partial return the rest (200) cannot lift 50 to 300: stop");
    }
    {   // the floor counts as part of the need; the slot bound caps the loop
        Fake f{{100, 100, 100, 100}, {}, 0};
        const auto r = f.run(100, 200, 2);
        check(!r.admitted && r.evicted == 2 && !r.stalled && !r.hopeless, "max_evictions bounds the loop");
        Fake g{{100, 100, 100, 100}, {}, 0};
        check(g.run(100, 200, 8).evicted == 3, "allocation plus floor: three of 100 for 100 + 200");
    }
    {   // unknown reading: no eviction (the old loop emptied the cache against it and refused anyway)
        Fake f{{100, 100}, {}, std::nullopt};
        const auto r = f.run(0, 0, 8);
        check(!r.admitted && r.hopeless && r.evicted == 0 && f.entries.size() == 2, "unknown reading: nothing evicted");
    }
    {   // nothing evictable (empty, or only pinned entries: evictable 0) and short: hopeless at once
        Fake f{{}, {}, 10};
        const auto r = f.run(100, 0, 8);
        check(!r.admitted && r.hopeless && r.evicted == 0 && f.samples == 1, "empty cache: one reading, no loop");
    }
    {   // a fit reached on the stalling eviction still admits (the stop rule only applies while it does not fit)
        Fake f{{100, 100, 100}, {0, 40}, 60};
        const auto r = f.run(100, 0, 8);
        check(r.admitted && !r.stalled && r.evicted == 2 && f.entries.size() == 1,
              "the second short return still lifts it to the need: admitted, not stalled");
    }
    // Test the real provider without assuming any particular amount of free RAM.
    const auto available = available_host_bytes();
    check(!available || conversation_memory_admit(available, 0, 0), "provider returns bytes or unknown");
#if defined(_WIN32)
    // Unknown must fail closed in production, but must not let a broken Windows provider pass this test.
    // Compare with total physical memory, not a second available reading: other processes can allocate
    // between calls. No pressure allocation or fixed free-memory assumption is needed.
    MEMORYSTATUSEX physical{};
    physical.dwLength = sizeof physical;
    check(GlobalMemoryStatusEx(&physical) != 0, "Windows physical-memory API is available");
    check(available.has_value() && *available <= physical.ullTotalPhys,
          "Windows provider returns a known, physically bounded sample");
#endif
    std::printf("conversation_memory_test: %d checks passed\n", checks);
}
