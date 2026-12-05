// include/strata/prefill/dense_mmq_notice.hpp - #6269: STRATA_DENSE_MMQ=1 in an engine built without llama.cpp's MMQ kernels does nothing (the dense projections
// of a prompt take the dequantize + FP16 GEMM path).  The setting used to switch the dense projections to the MMQ int8 kernels; an owner who still has it in a
// config gets this one line at start-up instead of a setting that silently does nothing.  A pure function: no GPU, no model.
#pragma once

#include <string>

namespace strata::prefill {

/// The start-up line for the value of STRATA_DENSE_MMQ (nullptr: not set) in an engine built without MMQ.  Empty: nothing to say (not set, or off).
/// A line is for the values that used to turn the path on; anything but "0" and an empty value counts, as the old reader's `1` did not stand alone in the docs.
inline std::string dense_mmq_notice(const char* value) {
    if (value == nullptr || value[0] == '\0' || (value[0] == '0' && value[1] == '\0')) return std::string();
    return "strata: STRATA_DENSE_MMQ has no effect in this engine (it has no MMQ kernels): the dense projections of a prompt run on the FP16 path.";
}

/// merge-228: the production series' expert-MMQ switches (STRATA_MMQ_DIRECT, STRATA_MMQ_GROUP_SORT, STRATA_MMQ_KQ) in an engine built without MMQ.  A
/// v0.2.12-era config keeps them, and they used to decide the prompt path of every expert layer; here they do nothing.  Empty: nothing to say (not set,
/// or exactly "0").  `name` is the variable's name as set.
inline std::string expert_mmq_notice(const char* name, const char* value) {
    if (name == nullptr || value == nullptr || value[0] == '\0' || (value[0] == '0' && value[1] == '\0')) return std::string();
    return std::string("strata: ") + name + " has no effect in this engine (it has no MMQ kernels): the expert products of a prompt run on the fused "
           "kernels where they take the layer, else on the FP16 path.";
}

/// merge-228: the hint for the expert layers the fused kernels do not take in an engine without MMQ (`fp16_layers` of `layers` take the dequantize +
/// FP16 GEMM path), naming the opt-ins that put a Q5_0 / Q8_0 down on the fused kernels when such a layer is among them and its switch is not on.
/// Empty: every layer is on the fused kernels.
inline std::string fp16_expert_layers_notice(long long fp16_layers, long long layers, long long q50_fp16, long long q8d_fp16, bool q50_on, bool q8d_on) {
    if (fp16_layers <= 0) return std::string();
    std::string t = "strata: " + std::to_string(fp16_layers) + " of " + std::to_string(layers) +
                    " expert layers have no prompt kernel in this engine (no MMQ) and take the dequantize + FP16 GEMM path";
    std::string hint;
    if (q50_fp16 > 0 && !q50_on) hint += "STRATA_PF_FUSED_Q50=1 puts its " + std::to_string(q50_fp16) + " Q5_0-down layers on the fused kernels";
    if (q8d_fp16 > 0 && !q8d_on)
        hint += (hint.empty() ? "" : ", ") + std::string("STRATA_PF_FUSED_Q8D=1 its ") + std::to_string(q8d_fp16) + " Q8_0-down layers";
    if (!hint.empty()) t += " (" + hint + ")";
    return t + ".";
}

}  // namespace strata::prefill
