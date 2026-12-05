// dense_mmq_notice (include/strata/prefill/dense_mmq_notice.hpp, #6269): the start-up line of an engine without MMQ for a STRATA_DENSE_MMQ that is set on.  No GPU, no model.
#include <cstdio>
#include <string>

#include "strata/prefill/dense_mmq_notice.hpp"

using strata::prefill::dense_mmq_notice;
using strata::prefill::expert_mmq_notice;
using strata::prefill::fp16_expert_layers_notice;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    CHECK(dense_mmq_notice(nullptr).empty());   // not set: nothing
    CHECK(dense_mmq_notice("").empty());
    CHECK(dense_mmq_notice("0").empty());       // off: nothing to say
    const std::string on = dense_mmq_notice("1");
    CHECK(on == "strata: STRATA_DENSE_MMQ has no effect in this engine (it has no MMQ kernels): the dense projections of a prompt run on the FP16 path.");
    CHECK(!dense_mmq_notice("on").empty());
    CHECK(!dense_mmq_notice("true").empty());
    CHECK(!dense_mmq_notice("00").empty());     // only the exact "0" is off
    // merge-228: the expert-MMQ switches of the production series
    CHECK(expert_mmq_notice("STRATA_MMQ_DIRECT", nullptr).empty());
    CHECK(expert_mmq_notice("STRATA_MMQ_DIRECT", "0").empty());
    CHECK(expert_mmq_notice("STRATA_MMQ_DIRECT", "").empty());
    CHECK(expert_mmq_notice("STRATA_MMQ_DIRECT", "1") == "strata: STRATA_MMQ_DIRECT has no effect in this engine (it has no MMQ kernels): the expert products of a prompt run on the fused kernels where they take the layer, else on the FP16 path.");
    CHECK(!expert_mmq_notice("STRATA_MMQ_GROUP_SORT", "2").empty());
    // the FP16-layer hint: nothing when every layer is fused; the v3.1 UD-IQ4_XS shape (33 Q5_0 downs of 48) names the switch
    CHECK(fp16_expert_layers_notice(0, 48, 0, 0, false, false).empty());
    CHECK(fp16_expert_layers_notice(33, 48, 33, 0, false, false) == "strata: 33 of 48 expert layers have no prompt kernel in this engine (no MMQ) and take the dequantize + FP16 GEMM path (STRATA_PF_FUSED_Q50=1 puts its 33 Q5_0-down layers on the fused kernels).");
    CHECK(fp16_expert_layers_notice(5, 48, 0, 5, false, false) == "strata: 5 of 48 expert layers have no prompt kernel in this engine (no MMQ) and take the dequantize + FP16 GEMM path (STRATA_PF_FUSED_Q8D=1 its 5 Q8_0-down layers).");
    CHECK(fp16_expert_layers_notice(38, 48, 33, 5, false, false).find("Q50=1 puts its 33 Q5_0-down layers on the fused kernels, STRATA_PF_FUSED_Q8D=1 its 5") != std::string::npos);
    CHECK(fp16_expert_layers_notice(2, 48, 0, 0, true, true) == "strata: 2 of 48 expert layers have no prompt kernel in this engine (no MMQ) and take the dequantize + FP16 GEMM path.");
    CHECK(fp16_expert_layers_notice(33, 48, 33, 0, true, false).find("STRATA_PF_FUSED") == std::string::npos);   // switch on, the kernels refused: no hint
    if (failed) { std::fprintf(stderr, "%d failed\n", failed); return 1; }
    std::printf("dense_mmq_notice_test: all ok\n");
    return 0;
}
