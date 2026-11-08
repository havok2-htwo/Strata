// include/strata/core/arena_carve.hpp - the verifier's device-arena carve (header-only, host: no CUDA).
//
// Verifier::init lays every device buffer out in one arena: a counting pass (base null) sizes it, a second pass with
// the allocation's base hands out the pointers.  Each buffer starts 256-aligned.  The signature is an FNV-1a hash of
// every buffer's offset and size, so two verifiers with the same signature lay their buffers out alike
// (Verifier::carve_signature; STRATA_SPEC_LANES' shared arenas check it before a verifier carves another's arena).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::core::arena_carve {

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    uint64_t sig = 1469598103934665603ull;   // FNV-1a over every buffer's offset and size
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        const uint64_t sz = (n * sizeof(T) + 255) & ~255ull;
        sig = (sig ^ used) * 1099511628211ull;
        sig = (sig ^ sz) * 1099511628211ull;
        used += sz;
        return p;
    }
};

/// Verifier::poison_arena's precondition: inside the arena [a, a + bytes) the buffers a window reads before it writes
/// them - argmax_rows' scratch (`keep0`) and the constant 1 (`one`) - lie in that order, followed by the buffer carved
/// next (`keep1`), so filling [a, keep0) and [keep1, a + bytes) leaves exactly those two alone.
inline bool keep_range_ok(const uint8_t* a, size_t bytes, const uint8_t* keep0, const uint8_t* one, const uint8_t* keep1) {
    return a != nullptr && a <= keep0 && keep0 < one && one < keep1 && keep1 <= a + bytes;
}

}  // namespace strata::core::arena_carve
