// expert_path_line (include/strata/prefill/expert_path_line.hpp): the start-up line naming each expert layer's prompt path.  No GPU, no model.
#include "strata/prefill/expert_path_line.hpp"

#include <cstdio>
#include <string>
#include <vector>

using strata::prefill::ExpertPath;
using strata::prefill::expert_path_line;
using strata::prefill::expert_path_of;

static int failed = 0;
static void expect(const std::string& got, const std::string& want, const char* what) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s:\n  got  %s\n  want %s\n", what, got.c_str(), want.c_str());
        ++failed;
    }
}
static void expect_path(ExpertPath got, ExpertPath want, const char* what) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failed;
    }
}

int main() {
    // production (v3.1 pack, STRATA_MMQ_DIRECT=1 + STRATA_MMQ_GROUP_SORT=1, Q5_0 pointer table): every layer in place and sorted
    {
        std::vector<ExpertPath> p(48, ExpertPath::MmqDirect);
        std::vector<char> gs(48, 1);
        expect(expert_path_line(p, gs, true),
               "strata: prompt expert paths (MMQ build): 48 of 48 layers MMQ (48 in place, 48 group-sorted), 0 fused, 0 FP16 WMMA, 0 FP16 GEMM; layers 0-47 mmq-direct+sort",
               "production");
    }
    // the same pack in a build without the Q5_0 table: 33 Q5_0-down layers gathered (here 1-33), the rest in place, no sort
    {
        std::vector<ExpertPath> p(48, ExpertPath::MmqDirect);
        for (int l = 1; l <= 33; ++l) p[(size_t) l] = ExpertPath::Mmq;
        expect(expert_path_line(p, {}, true),
               "strata: prompt expert paths (MMQ build): 48 of 48 layers MMQ (15 in place, 0 group-sorted), 0 fused, 0 FP16 WMMA, 0 FP16 GEMM; layers 0 mmq-direct, 1-33 mmq, 34-47 mmq-direct",
               "gathered run");
    }
    // a build without MMQ: fused and FP16 layers
    {
        std::vector<ExpertPath> p = {ExpertPath::Fused, ExpertPath::Fused, ExpertPath::Fp16, ExpertPath::MmqWmma};
        expect(expert_path_line(p, std::vector<char>(4, 1), false),
               "strata: prompt expert paths (build without MMQ): 0 of 4 layers MMQ (0 in place, 0 group-sorted), 2 fused, 1 FP16 WMMA, 1 FP16 GEMM; layers 0-1 fused, 2 fp16, 3 mmq-wmma",
               "own-only");
    }
    expect(expert_path_line({}, {}, true), "", "no layers");
    // the plan flags -> path
    expect_path(expert_path_of(false, false, true, true, false), ExpertPath::Fp16, "plan off");
    expect_path(expert_path_of(true, true, true, false, false), ExpertPath::MmqWmma, "wmma first");
    expect_path(expert_path_of(true, false, true, true, false), ExpertPath::MmqDirect, "direct");
    expect_path(expert_path_of(true, false, true, false, true), ExpertPath::Mmq, "mmq before fused");
    expect_path(expert_path_of(true, false, false, false, true), ExpertPath::Fused, "fused");
    expect_path(expert_path_of(true, false, false, false, false), ExpertPath::Fp16, "fp16");
    if (failed) {
        std::fprintf(stderr, "expert_path_line_test: %d check(s) failed\n", failed);
        return 1;
    }
    std::printf("expert_path_line_test: OK\n");
    return 0;
}
