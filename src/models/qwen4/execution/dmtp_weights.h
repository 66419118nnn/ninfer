#pragma once

#include "core/buffer.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/dmtp.h"
#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/projection_weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::qwen4::execution {

struct DmtpHcParameters {
    Tensor norm;              // BF16 [2048, 4] (zero-centered 1+w)
    ops::HcMixWeights mix;    // HcFp8MixWeights (down [256, 8192], up [8192, 256], inj BF16 [4, 8192])
};

struct DmtpFinalHcParameters {
    Tensor norm;                  // BF16 [2048, 4]
    ops::HcFinalMixWeights mix;   // HcFp8FinalMixWeights
};

struct DmtpDynamicConvParameters {
    Tensor base_kernel;                 // BF16 [2048, 2, 2]
    ops::SingleProjectionWeight proj;   // FP8 [512, 2048]
};

struct DmtpLayerParameters {
    DmtpHcParameters attn_hc;
    DmtpHcParameters mlp_hc;
    DmtpDynamicConvParameters attention_conv;
    DmtpDynamicConvParameters mlp_conv;
    ops::SingleProjectionWeight qkvg;      // FP8 [9216, 2048] (q, gate, k, v)
    ops::SingleProjectionWeight ctx_kv;    // FP8 [1024, 2048] (k, v)
    Tensor q_norm;                         // BF16 [256] (zero-centered 1+w)
    Tensor k_norm;                         // BF16 [256] (zero-centered 1+w)
    ops::SingleProjectionWeight o_proj;    // FP8 [2048, 4096]
    ops::SingleProjectionWeight gate_up;   // FP8 [1024, 2048]
    ops::SingleProjectionWeight down_proj; // FP8 [2048, 512]
};

struct DmtpConditionerParameters {
    Tensor norm;                        // BF16 [2048] (plain w, unit_offset=false)
    ops::SingleProjectionWeight down;   // BF16 [256, 2048]
    ops::SingleProjectionWeight proj;   // BF16 [2048, 256]
};

struct DmtpSelectorParameters {
    ops::SingleProjectionWeight hidden_projection; // BF16 [256, 2048]
    Weight predecessor_codebook;                   // BF16 [248320, 256]
    Weight successor_codebook;                     // BF16 [248320, 256]
};

struct DmtpWeights {
    ops::SingleProjectionWeight fc; // FP8 [2048, 10240]
    Tensor hidden_norm;             // BF16 [2048] (zero-centered 1+w)
    DmtpFinalHcParameters hc_mixer;
    std::array<DmtpLayerParameters, ops::kDmtpLayers> layers;
    DmtpConditionerParameters conditioner;
    DmtpSelectorParameters selector;

    // Optional 64K bilingual FP8 draft shortlist gathered from the full output_head on GPU.
    Weight shortlist_head{};
    Tensor shortlist_id_map;             // I32 [N_short]
    std::vector<std::uint8_t> in_shortlist; // host bitmap [public_tokens]

    DeviceBuffer fp8_storage;
    DeviceBuffer bf16_storage;
    DeviceBuffer shortlist_storage;

    [[nodiscard]] bool has_shortlist() const noexcept {
        return shortlist_head.qdata != nullptr && shortlist_id_map.data != nullptr &&
               shortlist_head.n > 0;
    }

    [[nodiscard]] std::size_t device_bytes() const noexcept {
        return fp8_storage.size() + bf16_storage.size() + shortlist_storage.size();
    }

    // Validate config.json and return exact device VRAM bytes needed for DMTP weights.
    [[nodiscard]] static std::size_t estimate_vram_bytes(const std::filesystem::path& dir,
                                                         std::int32_t vocab_size,
                                                         std::int32_t shortlist_rows = 0);

    // Load BF16 safetensors from `dir`, quantize linear matrices to FP8_E4M3FN_ROW_BF16 on GPU,
    // optionally gather a bilingual FP8 shortlist from `full_head`, and return immutable weights.
    [[nodiscard]] static std::shared_ptr<const DmtpWeights>
    load(const std::filesystem::path& dir, std::int32_t vocab_size, DeviceContext& device,
         const Weight* full_head = nullptr, std::span<const std::int32_t> shortlist_ids = {},
         std::int32_t public_tokens = 0);
};

} // namespace ninfer::models::qwen4::execution
