#pragma once

#include "core/device.h"
#include "core/tensor.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr std::int32_t kDmtpHidden      = 2048;
inline constexpr std::int32_t kDmtpLayers      = 5;
inline constexpr std::int32_t kDmtpTaps        = 5;
inline constexpr std::int32_t kDmtpQHeads      = 16;
inline constexpr std::int32_t kDmtpKvHeads     = 2;
inline constexpr std::int32_t kDmtpHeadDim     = 256;
inline constexpr std::int32_t kDmtpRotaryDim   = 64;
inline constexpr std::int32_t kDmtpQDim        = kDmtpQHeads * kDmtpHeadDim;  // 4096
inline constexpr std::int32_t kDmtpKvDim       = kDmtpKvHeads * kDmtpHeadDim; // 512
inline constexpr std::int32_t kDmtpQkvgRows    = 2 * kDmtpQDim + 2 * kDmtpKvDim; // 9216
inline constexpr std::int32_t kDmtpInter       = 512;
inline constexpr std::int32_t kDmtpBlock       = 8;
inline constexpr std::int32_t kDmtpDraftTokens = 7;
inline constexpr std::int32_t kDmtpScored      = 6;
inline constexpr std::int32_t kDmtpMaskBase    = 248280;
inline constexpr std::int32_t kDmtpSwaSlots    = 2048;
inline constexpr std::int32_t kDmtpFullSlots   = 16384;
inline constexpr std::int32_t kDmtpSwaSplits   = 64;
inline constexpr std::int32_t kDmtpFullSplits  = 170;
inline constexpr std::int32_t kDmtpSplitStride = kDmtpHeadDim + 4;
inline constexpr float kDmtpMlpClip            = 1000.0f;
inline constexpr std::int32_t kDmtpShortlistSize = 65536;
inline constexpr std::int32_t kDmtpMaxSupplement = 512;

// Per-layer view into sequence-indexed StateImage DMTP ring buffers.
// Sequence b's storage starts at `base + state_offsets[b]`.
struct DmtpCacheLayerView {
    std::byte* base                  = nullptr;
    const std::int64_t* state_offsets = nullptr;
    std::size_t k_field_offset       = 0;
    std::size_t v_field_offset       = 0;
    std::size_t scales_field_offset  = 0; // non-zero when is_fp8
    std::int32_t capacity_mask       = 0; // capacity - 1 (power of two)
    bool is_fp8                      = false;
};

[[nodiscard]] constexpr std::int32_t dmtp_attention_splits(bool full,
                                                           std::int32_t batch) noexcept {
    const std::int32_t max_splits = full ? kDmtpFullSplits : kDmtpSwaSplits;
    const std::int32_t b          = batch > 0 ? batch : 1;
    const std::int32_t s          = (kDmtpFullSplits + b - 1) / b;
    return s < 1 ? 1 : (s > max_splits ? max_splits : s);
}

[[nodiscard]] constexpr std::size_t dmtp_attention_workspace_bytes(std::int32_t max_batch) noexcept {
    std::size_t peak = 0;
    for (std::int32_t b = 1; b <= max_batch; ++b) {
        const std::size_t splits = static_cast<std::size_t>(dmtp_attention_splits(true, b));
        const std::size_t bytes =
            std::size_t(b) * kDmtpBlock * kDmtpQHeads * splits * kDmtpSplitStride * sizeof(float);
        if (bytes > peak) peak = bytes;
    }
    return peak;
}

// Quantize BF16 [N, K] row-major weights to FP8 E4M3FN row-scaled with BF16 per-row scales.
void bf16_to_fp8_row_quantize(const Tensor& src_bf16, void* fp8_codes, void* bf16_scales,
                              CudaExecutionView execution);

// Quantize BF16 [N, K] (K multiple of 32) row-major codebook to Q8_G32_FP16 (RowSplit):
// int8_t[N, K] codes + __half[N, K/32] per-group scales.
void bf16_to_q8_g32_fp16_quantize(const Tensor& src_bf16, void* q8_codes, void* fp16_scales,
                                  CudaExecutionView execution);

// Write DMTP context K/V into each sequence's StateImage ring buffer (BF16 or FP8).
// kv_raw: BF16 [1024, T, B], k_norm: BF16 [256] (zero-centered 1+w),
// positions: I32 [T, B], valid_columns: I32 [B].
void dmtp_ctx_kv_write(const Tensor& kv_raw, const Tensor& k_norm, const Tensor& positions,
                       const Tensor& valid_columns, const DmtpCacheLayerView& cache,
                       CudaExecutionView execution);

// Ragged packed-prefill overload. kv_raw: BF16 [1024, total], positions: I32 [total],
// cu_seqlens: I32 [S+1], token_to_seq: I32 [total].
void dmtp_ctx_kv_write_ragged(const Tensor& kv_raw, const Tensor& k_norm, const Tensor& positions,
                              const Tensor& cu_seqlens, const Tensor& token_to_seq,
                              const DmtpCacheLayerView& cache, CudaExecutionView execution);

// Select T1 from MTP's top-16 (scores [16, B], ids [16, B]) with exact top_k/min_p/top_p
// alignment, write slot 0 of drafts [7, B] / candidate_ids [16, 7, B] / proposal_q [16, 7, B] /
// confidences [7, B], populate t1_ids [B] and t1_frontiers [B] (= frontiers[b] + 1), write
// tail_ran [1] (0 or 1), and update CUDA 13.4 conditional handle when non-zero.
void dmtp_t1_select(const Tensor& scores_top16, const Tensor& ids_top16,
                    const SamplingConfig* configs, const Tensor& frontiers,
                    const Tensor& live_rows, const float* early_exit_tau_dev, Tensor& drafts_out,
                    Tensor& candidate_ids_out, Tensor& proposal_q_out, Tensor& confidences_out,
                    Tensor& t1_ids_out, Tensor& t1_frontiers_out, Tensor& tail_ran_out,
                    CudaExecutionView execution,
#if CUDART_VERSION >= 12040
                    cudaGraphConditionalHandle cond_handle = 0
#else
                    std::uint64_t cond_handle = 0
#endif
);

// Build 4-stream BF16 residual [2048, 4, 8*B] for [anchor, T1, 248281..248286] with T1 residual
// delta [2048, B] added to slot 1.
void dmtp_embed_block(const void* embed_table_bf16, const Tensor& anchors, const Tensor& t1_ids,
                      const Tensor& cond_delta, Tensor& residual_bf16,
                      CudaExecutionView execution);

// Format-agnostic two-step variant for quantized embed_tokens (via ops::embedding):
// 1) dmtp_build_block_ids writes [anchors[b], t1_ids[b], 248281..248286] into block_ids [8*B].
// 2) dmtp_broadcast_block_residual adds cond_delta [2048, B] to slot 1 and broadcasts
//    block_emb [2048, 8*B] to 4-stream BF16 residual [2048, 4, 8*B].
void dmtp_build_block_ids(const Tensor& anchors, const Tensor& t1_ids, Tensor& block_ids,
                          CudaExecutionView execution);
void dmtp_broadcast_block_residual(const Tensor& block_emb, const Tensor& cond_delta,
                                   Tensor& residual_bf16, CudaExecutionView execution);

// Side-0 grouped conv (kernel=2, group=16): x [2048, 8, B], proj_out [512, 8, B],
// base_kernel [2048, 2, 2] -> prepared [2048, 8, B].
void dmtp_conv_prepare(const Tensor& x, const Tensor& proj_out, const Tensor& base_kernel,
                       Tensor& prepared, CudaExecutionView execution);

// Side-1 grouped conv + optional +-clip + 4-stream HC combine into BF16 residual [2048, 4, 8*B].
void dmtp_conv_finish_combine(const Tensor& sub_out, const Tensor& proj_out,
                              const Tensor& base_kernel, const Tensor& injection_f32, float clip,
                              Tensor& residual_bf16, CudaExecutionView execution);

// Zero-centered Q/K RMSNorm (BF16 1+w) + partial NeoX RoPE (64/256, theta=1e7) + V split.
// qkvg: BF16 [9216, 8, B] -> q [4096, 8, B], k [512, 8, B], v [512, 8, B].
void dmtp_qk_norm_rope(const Tensor& qkvg, const Tensor& q_norm, const Tensor& k_norm,
                       const Tensor& frontiers, Tensor& q_out, Tensor& k_out, Tensor& v_out,
                       CudaExecutionView execution);

// Non-causal Tensor-Core split-K GQA (16 Q / 2 KV, D=256) with sigmoid output gate from qkvg.
void dmtp_attention(const Tensor& q, const Tensor& k_block, const Tensor& v_block,
                    const DmtpCacheLayerView& cache, const Tensor& frontiers,
                    const Tensor& live_rows, std::int32_t lookback, std::int32_t splits,
                    const Tensor& qkvg, Tensor& attn_out, Tensor& split_ws,
                    CudaExecutionView execution);

// FP32 CUDA-core reference implementation for validation tests.
void dmtp_attention_reference(const Tensor& q, const Tensor& k_block, const Tensor& v_block,
                              const DmtpCacheLayerView& cache, const Tensor& frontiers,
                              const Tensor& live_rows, std::int32_t lookback, std::int32_t splits,
                              const Tensor& qkvg, Tensor& attn_out, Tensor& split_ws,
                              CudaExecutionView execution);

// Pack rows 1..6 of dmtp_out [2048, 8, B] into contiguous scored [2048, 6*B].
void dmtp_pack_scored_rows(const Tensor& dmtp_out, Tensor& scored, CudaExecutionView execution);

// Subtract uncommitted T1 presence/frequency penalty delta from tail top-16 scores [16, 6, B].
void dmtp_apply_t1_penalty_delta(const Tensor& cand_ids_tail, Tensor& scores_tail,
                                 const Tensor& t1_ids, const SamplingConfig* configs,
                                 const Tensor& live_rows, CudaExecutionView execution);

// Copy tail selector outputs ([6, B] / [16, 6, B]) into slots 1..6 of full ([7, B] / [16, 7, B]).
void dmtp_merge_proposals(const Tensor& drafts_tail, const Tensor& cand_ids_tail,
                          const Tensor& proposal_q_tail, const Tensor& confidences_tail,
                          Tensor& drafts, Tensor& candidate_ids, Tensor& proposal_q,
                          Tensor& confidences, CudaExecutionView execution);

// Gather selected FP8_E4M3FN_ROW_BF16 rows (codes [N_src, K] + BF16 scales [N_src]) on GPU into
// contiguous shortlist storage [N_dst, K] + [N_dst] using I32 row_ids [N_dst].
void dmtp_gather_fp8_rows(const void* src_codes, const void* src_scales, std::int32_t k,
                          const Tensor& row_ids, void* dst_codes, void* dst_scales,
                          CudaExecutionView execution);

// Score each live request's per-sequence dynamic supplement (<= 512 out-of-shortlist token IDs)
// against the full FP8_E4M3FN_ROW_BF16 head [N_full, 2048], apply committed-token penalties,
// and merge into the existing top-16 candidate_ids [16, C] / candidate_scores [16, C].
// C = steps_per_row * B. Zero workspace, fixed grid (CUDA-graph safe).
void dmtp_merge_supplement_fp8(const Tensor& hidden, const void* full_codes,
                               const void* full_scales, const Tensor& supp_ids,
                               const Tensor& supp_counts, const Tensor& live_rows,
                               const SamplingConfig* configs, std::int32_t steps_per_row,
                               Tensor& candidate_ids, Tensor& candidate_scores,
                               CudaExecutionView execution);

} // namespace ninfer::ops
