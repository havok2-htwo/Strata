// include/strata/prefill/expert_path_line.hpp - merge-228-mmq: the start-up line that names the prompt path of every expert layer, from the prompt
// path's plan (prefill.cpp mmq_plan).  One line per process, in an MMQ build (-DSTRATA_MMQ=ON) and in one without:
//
//   strata: prompt expert paths (MMQ build): 48 of 48 layers MMQ (48 in place, 48 group-sorted), 0 fused, 0 FP16 WMMA, 0 FP16 GEMM; layers 0-47 mmq-direct+sort
//
// The labels per layer: mmq-direct (pointer-table MMQ on the resident experts, STRATA_MMQ_DIRECT=1), mmq (MMQ on gathered experts), mmq-wmma (the MMQ
// grouping on FP16 WMMA tiles, STRATA_PF_WMMA=1), fused (no MMQ tile, Strata's fused kernels cover the formats), fp16 (dequantize + FP16 GEMM).
// "+sort": STRATA_MMQ_GROUP_SORT=1 sorts that layer's full groups.  It is the plan: per chunk the prompt path may still hand a chunk a path's floor does
// not reach to the FP16 path (a short chunk on a fused layer).  A pure function: no GPU, no model; expert_path_line_test pins it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::prefill {

enum class ExpertPath : uint8_t { Mmq, MmqDirect, MmqWmma, Fused, Fp16 };

inline const char* expert_path_name(ExpertPath p) {
    switch (p) {
        case ExpertPath::Mmq: return "mmq";
        case ExpertPath::MmqDirect: return "mmq-direct";
        case ExpertPath::MmqWmma: return "mmq-wmma";
        case ExpertPath::Fused: return "fused";
        case ExpertPath::Fp16: return "fp16";
    }
    return "?";
}

/// The plan's path of one layer: `on` = the plan is in force (MMQ built or the fused-only build's plan, STRATA_PREFILL_MMQ not 0), then the plan's
/// per-layer flags (wmma_only, layer = MMQ, direct, fo = fused-only).
inline ExpertPath expert_path_of(bool on, bool wmma_only, bool mmq, bool direct, bool fused_only) {
    if (!on) return ExpertPath::Fp16;
    if (wmma_only) return ExpertPath::MmqWmma;
    if (mmq) return direct ? ExpertPath::MmqDirect : ExpertPath::Mmq;
    if (fused_only) return ExpertPath::Fused;
    return ExpertPath::Fp16;
}

/// The line.  `path` one entry per expert layer, `group_sort` the plan's per-layer verdict (shorter or empty: none sorted), `mmq_build` whether this
/// engine has llama.cpp's MMQ kernels.  Empty with no layers.
inline std::string expert_path_line(const std::vector<ExpertPath>& path, const std::vector<char>& group_sort, bool mmq_build) {
    const size_t n = path.size();
    if (n == 0) return std::string();
    auto sorted = [&](size_t l) { return l < group_sort.size() && group_sort[l] != 0; };
    long long mmq = 0, direct = 0, sorts = 0, wmma = 0, fused = 0, fp16 = 0;
    for (size_t l = 0; l < n; ++l) {
        switch (path[l]) {
            case ExpertPath::MmqDirect: ++direct; [[fallthrough]];
            case ExpertPath::Mmq: ++mmq; break;
            case ExpertPath::MmqWmma: ++wmma; break;
            case ExpertPath::Fused: ++fused; break;
            case ExpertPath::Fp16: ++fp16; break;
        }
        if ((path[l] == ExpertPath::Mmq || path[l] == ExpertPath::MmqDirect) && sorted(l)) ++sorts;
    }
    std::string t = std::string("strata: prompt expert paths (") + (mmq_build ? "MMQ build" : "build without MMQ") + "): " + std::to_string(mmq) + " of " +
                    std::to_string(n) + " layers MMQ (" + std::to_string(direct) + " in place, " + std::to_string(sorts) + " group-sorted), " +
                    std::to_string(fused) + " fused, " + std::to_string(wmma) + " FP16 WMMA, " + std::to_string(fp16) + " FP16 GEMM; layers";
    auto label = [&](size_t l) {
        std::string s = expert_path_name(path[l]);
        if ((path[l] == ExpertPath::Mmq || path[l] == ExpertPath::MmqDirect) && sorted(l)) s += "+sort";
        return s;
    };
    for (size_t a = 0; a < n;) {
        const std::string s = label(a);
        size_t b = a;
        while (b + 1 < n && label(b + 1) == s) ++b;
        t += (a == 0 ? " " : ", ") + std::to_string(a) + (b > a ? "-" + std::to_string(b) : std::string()) + " " + s;
        a = b + 1;
    }
    return t;
}

}  // namespace strata::prefill
