#include "models/qwen4/execution/dmtp.h"

#include "core/layout.h"
#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/dmtp.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_topk.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/silu_mul.h"

#include <algorithm>

namespace ninfer::models::qwen4::execution {
namespace {

constexpr float kDmtpEps = 1e-6f;
constexpr int kTopK      = 16;

void scratch(WorkspaceLayoutBuilder& arena, std::size_t bytes) {
    auto scope = arena.scope();
    if (bytes) (void)arena.alloc_bytes(bytes);
}

std::size_t fp8_linear_ws(std::int32_t n, std::int32_t k, std::int32_t lo, std::int32_t hi) {
    return ops::linear_workspace_capacity_bytes(QType::FP8_E4M3FN_ROW_BF16, n, k,
                                                ops::LinearPolicy::AllowA8, lo, hi);
}

ops::HcFp8MixProfile dmtp_hc_profile() {
    constexpr std::int32_t H = ops::kDmtpHidden;
    constexpr std::int32_t S = 4;
    constexpr std::int32_t R = 256;
    return {
        {QType::FP8_E4M3FN_ROW_BF16, R, S * H, ops::LinearPolicy::AllowA8, QuantLayout::RowScale},
        {QType::FP8_E4M3FN_ROW_BF16, S * H, R, ops::LinearPolicy::AllowA8, QuantLayout::RowScale},
        {QType::BF16, S, S * H, ops::LinearPolicy::A16Only, QuantLayout::Contiguous}};
}

ops::HcFp8FinalMixProfile dmtp_final_hc_profile() {
    constexpr std::int32_t H = ops::kDmtpHidden;
    constexpr std::int32_t S = 4;
    constexpr std::int32_t R = 256;
    return {
        {QType::FP8_E4M3FN_ROW_BF16, R, S * H, ops::LinearPolicy::AllowA8, QuantLayout::RowScale},
        {QType::FP8_E4M3FN_ROW_BF16, S * H, R, ops::LinearPolicy::AllowA8, QuantLayout::RowScale}};
}

void run_hc_mix(const Tensor& residual, const DmtpHcParameters& hc, MemoryArena& arena,
                Tensor& block_in, Tensor& injection, CudaExecutionView cuda) {
    auto scope  = arena.scope();
    auto norm_s = arena.alloc(DType::BF16, {residual.ne[0], residual.ne[1], residual.ne[2]});
    ops::hc_grouped_rmsnorm(residual, hc.norm, kDmtpEps, norm_s, cuda);
    ops::hc_mix(norm_s, hc.mix, arena, block_in, injection, cuda);
}

Tensor normalize_context_features(const DmtpWeights& w, MemoryArena& arena, const Tensor& features,
                                  std::int32_t columns, CudaExecutionView cuda) {
    auto norm = arena.alloc(DType::BF16, {ops::kDmtpHidden, columns});
    {
        auto scope = arena.scope();
        auto proj  = arena.alloc(DType::BF16, {ops::kDmtpHidden, columns});
        ops::linear(features.view({ops::kDmtpTaps * ops::kDmtpHidden, columns}), w.fc.weight, proj,
                    w.fc.policy, arena, cuda);
        ops::rmsnorm(proj, w.hidden_norm, kDmtpEps, /*unit_offset=*/true, norm, cuda);
    }
    return norm;
}

} // namespace

void dmtp_propose_t1(const Parameters& parameters, DmtpExecution exec, const DmtpT1Inputs& in,
                     DmtpOutputs& out, CudaExecutionView cuda,
#if CUDART_VERSION >= 12040
                     cudaGraphConditionalHandle cond_handle
#else
                     std::uint64_t cond_handle
#endif
) {
    const std::int32_t batch = in.h_mtp.ne[1];
    auto& arena              = exec.workspace;
    auto scope               = arena.scope();
    auto ids16               = arena.alloc(DType::I32, {kTopK, batch});
    auto scores16            = arena.alloc(DType::FP32, {kTopK, batch});
    {
        auto topk_scope = arena.scope();
        const auto penalty = ops::LinearTopKPenalty{in.sampling, 1};
        if (parameters.dmtp && parameters.dmtp->has_shortlist()) {
            const auto& w = *parameters.dmtp;
            ops::linear_topk(in.h_mtp, w.shortlist_head, w.shortlist_id_map, ids16, scores16, arena,
                             cuda, penalty);
            if (in.supp_ids.data && in.supp_counts.data) {
                ops::dmtp_merge_supplement_fp8(in.h_mtp, parameters.mtp->head.weight.qdata,
                                               parameters.mtp->head.weight.scales, in.supp_ids,
                                               in.supp_counts, in.live_rows, in.sampling, 1, ids16,
                                               scores16, cuda);
            }
        } else {
            ops::linear_topk(in.h_mtp, parameters.mtp->head.weight,
                             dimension(parameters.profile->public_tokens), ids16, scores16, arena,
                             cuda, penalty);
        }
    }
    ops::dmtp_t1_select(scores16, ids16, in.sampling, in.frontiers, in.live_rows,
                        in.early_exit_tau_dev, out.drafts, out.candidate_ids, out.proposal_q,
                        out.confidences, out.t1_ids, out.t1_frontiers, out.tail_ran, cuda,
                        cond_handle);
}

void dmtp_propose_tail(const Parameters& parameters, DmtpExecution exec, const DmtpTailInputs& in,
                       DmtpOutputs& out, CudaExecutionView cuda) {
    const auto& w            = *parameters.dmtp;
    const std::int32_t batch = in.h_mtp.ne[1];
    const std::int32_t M     = ops::kDmtpBlock * batch;
    constexpr std::int32_t H = ops::kDmtpHidden;
    auto& arena              = exec.workspace;
    auto scope               = arena.scope();

    auto residual = arena.alloc(DType::BF16, {H, 4, M});
    {
        auto stem_scope = arena.scope();
        auto cond_n     = arena.alloc(DType::BF16, {H, batch});
        auto cond_r     = arena.alloc(DType::BF16, {256, batch});
        auto cond_delta = arena.alloc(DType::BF16, {H, batch});
        ops::rmsnorm(in.h_mtp, w.conditioner.norm, kDmtpEps, /*unit_offset=*/false, cond_n, cuda);
        ops::linear(cond_n, w.conditioner.down.weight, cond_r, w.conditioner.down.policy, arena,
                    cuda);
        ops::linear(cond_r, w.conditioner.proj.weight, cond_delta, w.conditioner.proj.policy, arena,
                    cuda);
        auto block_ids = arena.alloc(DType::I32, {M});
        auto block_emb = arena.alloc(DType::BF16, {H, M});
        ops::dmtp_build_block_ids(in.anchors, out.t1_ids, block_ids, cuda);
        ops::embedding(block_ids, parameters.text.embedding, block_emb, cuda);
        ops::dmtp_broadcast_block_residual(block_emb, cond_delta, residual, cuda);
    }

    for (std::int32_t l = 0; l < ops::kDmtpLayers; ++l) {
        const auto& L    = w.layers[static_cast<std::size_t>(l)];
        const bool full  = (l + 1 == ops::kDmtpLayers);
        // Attention sub-block
        {
            auto attn_scope = arena.scope();
            auto m_in       = arena.alloc(DType::BF16, {H, M});
            auto inj        = arena.alloc(DType::FP32, {4, M});
            run_hc_mix(residual, L.attn_hc, arena, m_in, inj, cuda);

            auto conv_proj = arena.alloc(DType::BF16, {512, M});
            auto conv_in   = arena.alloc(DType::BF16, {H, M});
            {
                auto lin_scope = arena.scope();
                ops::linear(m_in, L.attention_conv.proj.weight, conv_proj,
                            L.attention_conv.proj.policy, arena, cuda);
            }
            auto conv_in_3d = conv_in.view({H, ops::kDmtpBlock, batch});
            ops::dmtp_conv_prepare(m_in.view({H, ops::kDmtpBlock, batch}),
                                   conv_proj.view({512, ops::kDmtpBlock, batch}),
                                   L.attention_conv.base_kernel, conv_in_3d, cuda);

            auto sub_out = arena.alloc(DType::BF16, {H, M});
            {
                auto qkv_scope = arena.scope();
                auto qkvg      = arena.alloc(DType::BF16, {ops::kDmtpQkvgRows, M});
                {
                    auto lin_scope = arena.scope();
                    ops::linear(conv_in, L.qkvg.weight, qkvg, L.qkvg.policy, arena, cuda);
                }
                auto q        = arena.alloc(DType::BF16, {ops::kDmtpQDim, ops::kDmtpBlock, batch});
                auto k_block  = arena.alloc(DType::BF16, {ops::kDmtpKvDim, ops::kDmtpBlock, batch});
                auto v_block  = arena.alloc(DType::BF16, {ops::kDmtpKvDim, ops::kDmtpBlock, batch});
                auto attn_out = arena.alloc(DType::BF16, {ops::kDmtpQDim, ops::kDmtpBlock, batch});
                auto qkvg_3d  = qkvg.view({ops::kDmtpQkvgRows, ops::kDmtpBlock, batch});
                ops::dmtp_qk_norm_rope(qkvg_3d, L.q_norm, L.k_norm, in.frontiers, q, k_block,
                                       v_block, cuda);
                {
                    auto split_scope = arena.scope();
                    const std::int32_t splits = ops::dmtp_attention_splits(full, batch);
                    const std::size_t ws_floats =
                        std::size_t(batch) * ops::kDmtpBlock * ops::kDmtpQHeads *
                        static_cast<std::size_t>(splits) * ops::kDmtpSplitStride;
                    auto split_ws =
                        arena.alloc(DType::FP32, {static_cast<std::int32_t>(ws_floats)});
                    ops::dmtp_attention(q, k_block, v_block,
                                        exec.states.dmtp_layer(static_cast<std::uint32_t>(l),
                                                               in.state_offsets),
                                        in.frontiers, in.live_rows,
                                        full ? ops::kDmtpFullSlots : ops::kDmtpSwaSlots, splits,
                                        qkvg_3d, attn_out, split_ws, cuda);
                }
                {
                    auto lin_scope = arena.scope();
                    ops::linear(attn_out.view({ops::kDmtpQDim, M}), L.o_proj.weight, sub_out,
                                L.o_proj.policy, arena, cuda);
                }
            }
            ops::dmtp_conv_finish_combine(sub_out.view({H, ops::kDmtpBlock, batch}),
                                          conv_proj.view({512, ops::kDmtpBlock, batch}),
                                          L.attention_conv.base_kernel, inj, 0.0f, residual, cuda);
        }
        // MLP sub-block
        {
            auto mlp_scope = arena.scope();
            auto m_in      = arena.alloc(DType::BF16, {H, M});
            auto inj       = arena.alloc(DType::FP32, {4, M});
            run_hc_mix(residual, L.mlp_hc, arena, m_in, inj, cuda);

            auto conv_proj = arena.alloc(DType::BF16, {512, M});
            auto conv_in   = arena.alloc(DType::BF16, {H, M});
            {
                auto lin_scope = arena.scope();
                ops::linear(m_in, L.mlp_conv.proj.weight, conv_proj, L.mlp_conv.proj.policy, arena,
                            cuda);
            }
            auto conv_in_3d = conv_in.view({H, ops::kDmtpBlock, batch});
            ops::dmtp_conv_prepare(m_in.view({H, ops::kDmtpBlock, batch}),
                                   conv_proj.view({512, ops::kDmtpBlock, batch}),
                                   L.mlp_conv.base_kernel, conv_in_3d, cuda);

            auto sub_out = arena.alloc(DType::BF16, {H, M});
            {
                auto ffn_scope = arena.scope();
                auto gate_up   = arena.alloc(DType::BF16, {2 * ops::kDmtpInter, M});
                auto mlp_h     = arena.alloc(DType::BF16, {ops::kDmtpInter, M});
                {
                    auto lin_scope = arena.scope();
                    ops::linear(conv_in, L.gate_up.weight, gate_up, L.gate_up.policy, arena, cuda);
                }
                ops::silu_mul(gate_up.slice(0, 0, ops::kDmtpInter),
                              gate_up.slice(0, ops::kDmtpInter, ops::kDmtpInter), mlp_h, cuda);
                {
                    auto lin_scope = arena.scope();
                    ops::linear(mlp_h, L.down_proj.weight, sub_out, L.down_proj.policy, arena,
                                cuda);
                }
            }
            ops::dmtp_conv_finish_combine(sub_out.view({H, ops::kDmtpBlock, batch}),
                                          conv_proj.view({512, ops::kDmtpBlock, batch}),
                                          L.mlp_conv.base_kernel, inj, ops::kDmtpMlpClip, residual,
                                          cuda);
        }
    }

    // Final HC mixer -> pack scored rows 1..6 -> top-16 -> T1 penalty delta -> selector -> merge
    {
        auto tail_scope = arena.scope();
        auto scored     = arena.alloc(DType::BF16, {H, ops::kDmtpScored * batch});
        {
            auto mix_scope = arena.scope();
            auto norm_s    = arena.alloc(DType::BF16, {H, 4, M});
            auto dmtp_out  = arena.alloc(DType::BF16, {H, M});
            ops::hc_grouped_rmsnorm(residual, w.hc_mixer.norm, kDmtpEps, norm_s, cuda);
            ops::hc_mix(norm_s, w.hc_mixer.mix, arena, dmtp_out, cuda);
            ops::dmtp_pack_scored_rows(dmtp_out.view({H, ops::kDmtpBlock, batch}), scored, cuda);
        }
        auto tail_ids    = arena.alloc(DType::I32, {kTopK, ops::kDmtpScored, batch});
        auto tail_scores = arena.alloc(DType::FP32, {kTopK, ops::kDmtpScored, batch});
        auto projected   = arena.alloc(DType::BF16, {256, ops::kDmtpScored, batch});
        auto tail_drafts = arena.alloc(DType::I32, {ops::kDmtpScored, batch});
        auto tail_q      = arena.alloc(DType::FP32, {kTopK, ops::kDmtpScored, batch});
        auto tail_conf   = arena.alloc(DType::FP32, {ops::kDmtpScored, batch});
        {
            auto topk_scope = arena.scope();
            auto ids_flat   = tail_ids.view({kTopK, ops::kDmtpScored * batch});
            auto sc_flat    = tail_scores.view({kTopK, ops::kDmtpScored * batch});
            const auto penalty = ops::LinearTopKPenalty{in.sampling, ops::kDmtpScored};
            if (w.has_shortlist()) {
                ops::linear_topk(scored, w.shortlist_head, w.shortlist_id_map, ids_flat, sc_flat,
                                 arena, cuda, penalty);
                if (in.supp_ids.data && in.supp_counts.data) {
                    ops::dmtp_merge_supplement_fp8(
                        scored, parameters.mtp->head.weight.qdata,
                        parameters.mtp->head.weight.scales, in.supp_ids, in.supp_counts,
                        in.live_rows, in.sampling, ops::kDmtpScored, ids_flat, sc_flat, cuda);
                }
            } else {
                ops::linear_topk(scored, parameters.mtp->head.weight,
                                 dimension(parameters.profile->public_tokens), ids_flat, sc_flat,
                                 arena, cuda, penalty);
            }
        }
        ops::dmtp_apply_t1_penalty_delta(tail_ids, tail_scores, out.t1_ids, in.sampling,
                                         in.live_rows, cuda);
        {
            auto proj_scope = arena.scope();
            auto proj_flat  = projected.view({256, ops::kDmtpScored * batch});
            ops::linear(scored, w.selector.hidden_projection.weight, proj_flat,
                        w.selector.hidden_projection.policy, arena, cuda);
        }
        {
            auto sel_scope = arena.scope();
            ops::candidate_selector_path(
                tail_ids, tail_scores, projected, out.t1_ids, w.selector.predecessor_codebook,
                w.selector.successor_codebook, parameters.profile->public_tokens, out.t1_frontiers,
                in.sampling, tail_drafts, tail_q, tail_conf, in.live_rows, arena, cuda);
        }
        ops::dmtp_merge_proposals(tail_drafts, tail_ids, tail_q, tail_conf, out.drafts,
                                  out.candidate_ids, out.proposal_q, out.confidences, cuda);
    }
}

void dmtp_append_context(const Parameters& parameters, DmtpExecution exec, const Tensor& features,
                         const Tensor& positions, const Tensor& valid_columns,
                         const Tensor& state_offsets, CudaExecutionView cuda) {
    const auto& w        = *parameters.dmtp;
    const std::int32_t T = features.ne[1];
    const std::int32_t B = features.ne[2];
    const std::int32_t N = T * B;
    if (N <= 0) return;
    auto& arena = exec.workspace;
    auto scope  = arena.scope();
    const auto norm = normalize_context_features(w, arena, features, N, cuda);
    auto kv_raw     = arena.alloc(DType::BF16, {2 * ops::kDmtpKvDim, N});
    for (std::int32_t l = 0; l < ops::kDmtpLayers; ++l) {
        const auto& L = w.layers[static_cast<std::size_t>(l)];
        {
            auto lin_scope = arena.scope();
            ops::linear(norm, L.ctx_kv.weight, kv_raw, L.ctx_kv.policy, arena, cuda);
        }
        ops::dmtp_ctx_kv_write(kv_raw.view({2 * ops::kDmtpKvDim, T, B}), L.k_norm, positions,
                               valid_columns,
                               exec.states.dmtp_layer(static_cast<std::uint32_t>(l), state_offsets),
                               cuda);
    }
}

void dmtp_append_context(const Parameters& parameters, DmtpExecution exec, const Tensor& features,
                         const Tensor& positions, const ops::RaggedSequenceView& ragged,
                         const Tensor& state_offsets, CudaExecutionView cuda) {
    const auto& w        = *parameters.dmtp;
    const std::int32_t N = ragged.total_tokens();
    if (N <= 0) return;
    auto& arena     = exec.workspace;
    auto scope      = arena.scope();
    const auto norm = normalize_context_features(w, arena, features, N, cuda);
    auto kv_raw     = arena.alloc(DType::BF16, {2 * ops::kDmtpKvDim, N});
    for (std::int32_t l = 0; l < ops::kDmtpLayers; ++l) {
        const auto& L = w.layers[static_cast<std::size_t>(l)];
        {
            auto lin_scope = arena.scope();
            ops::linear(norm, L.ctx_kv.weight, kv_raw, L.ctx_kv.policy, arena, cuda);
        }
        ops::dmtp_ctx_kv_write_ragged(
            kv_raw, L.k_norm, positions, ragged.cu_seqlens, ragged.token_to_seq,
            exec.states.dmtp_layer(static_cast<std::uint32_t>(l), state_offsets), cuda);
    }
}

std::size_t dmtp_workspace_capacity(const ModelProfile& profile, std::int32_t max_batch) {
    WorkspaceLayoutBuilder arena;
    constexpr std::int32_t H = ops::kDmtpHidden;
    const auto& head         = profile.mtp->head;
    const auto hc_prof       = dmtp_hc_profile();
    const auto final_hc_prof = dmtp_final_hc_profile();

    for (std::int32_t b = 1; b <= max_batch; ++b) {
        const std::int32_t M = ops::kDmtpBlock * b;
        // T1 stage
        {
            auto scope = arena.scope();
            (void)arena.alloc(DType::I32, {kTopK, b});
            (void)arena.alloc(DType::FP32, {kTopK, b});
            scratch(arena, ops::linear_topk_workspace_capacity_bytes(head.qtype, head.n, head.k, b,
                                                                     b));
        }
        // Tail stage
        {
            auto scope = arena.scope();
            (void)arena.alloc(DType::BF16, {H, 4, M});
            // Stem
            {
                auto s = arena.scope();
                (void)arena.alloc(DType::BF16, {H, b});
                (void)arena.alloc(DType::BF16, {256, b});
                (void)arena.alloc(DType::BF16, {H, b});
                (void)arena.alloc(DType::I32, {M});
                (void)arena.alloc(DType::BF16, {H, M});
            }
            // Attention sub-block
            {
                auto s = arena.scope();
                (void)arena.alloc(DType::BF16, {H, M});
                (void)arena.alloc(DType::FP32, {4, M});
                {
                    auto hc = arena.scope();
                    (void)arena.alloc(DType::BF16, {H, 4, M});
                    scratch(arena, ops::hc_mix_workspace_capacity_bytes(hc_prof, M, M));
                }
                (void)arena.alloc(DType::BF16, {512, M});
                (void)arena.alloc(DType::BF16, {H, M});
                scratch(arena, fp8_linear_ws(512, H, M, M));
                (void)arena.alloc(DType::BF16, {H, M});
                {
                    auto qkv = arena.scope();
                    (void)arena.alloc(DType::BF16, {ops::kDmtpQkvgRows, M});
                    scratch(arena, fp8_linear_ws(ops::kDmtpQkvgRows, H, M, M));
                    (void)arena.alloc(DType::BF16, {ops::kDmtpQDim, ops::kDmtpBlock, b});
                    (void)arena.alloc(DType::BF16, {ops::kDmtpKvDim, ops::kDmtpBlock, b});
                    (void)arena.alloc(DType::BF16, {ops::kDmtpKvDim, ops::kDmtpBlock, b});
                    (void)arena.alloc(DType::BF16, {ops::kDmtpQDim, ops::kDmtpBlock, b});
                    const std::size_t ws_bytes =
                        std::size_t(b) * ops::kDmtpBlock * ops::kDmtpQHeads *
                        static_cast<std::size_t>(ops::dmtp_attention_splits(true, b)) *
                        ops::kDmtpSplitStride * sizeof(float);
                    scratch(arena, ws_bytes);
                    scratch(arena, fp8_linear_ws(H, ops::kDmtpQDim, M, M));
                }
            }
            // MLP sub-block
            {
                auto s = arena.scope();
                (void)arena.alloc(DType::BF16, {H, M});
                (void)arena.alloc(DType::FP32, {4, M});
                (void)arena.alloc(DType::BF16, {512, M});
                (void)arena.alloc(DType::BF16, {H, M});
                (void)arena.alloc(DType::BF16, {H, M});
                (void)arena.alloc(DType::BF16, {2 * ops::kDmtpInter, M});
                (void)arena.alloc(DType::BF16, {ops::kDmtpInter, M});
                scratch(arena, fp8_linear_ws(2 * ops::kDmtpInter, H, M, M));
                scratch(arena, fp8_linear_ws(H, ops::kDmtpInter, M, M));
            }
            // Tail scoring + selector
            {
                auto s            = arena.scope();
                const int columns = ops::kDmtpScored * b;
                (void)arena.alloc(DType::BF16, {H, columns});
                {
                    auto mx = arena.scope();
                    (void)arena.alloc(DType::BF16, {H, 4, M});
                    (void)arena.alloc(DType::BF16, {H, M});
                    scratch(arena, ops::hc_mix_workspace_capacity_bytes(final_hc_prof, M, M));
                }
                (void)arena.alloc(DType::I32, {kTopK, ops::kDmtpScored, b});
                (void)arena.alloc(DType::FP32, {kTopK, ops::kDmtpScored, b});
                (void)arena.alloc(DType::BF16, {256, ops::kDmtpScored, b});
                (void)arena.alloc(DType::I32, {ops::kDmtpScored, b});
                (void)arena.alloc(DType::FP32, {kTopK, ops::kDmtpScored, b});
                (void)arena.alloc(DType::FP32, {ops::kDmtpScored, b});
                scratch(arena, ops::linear_topk_workspace_capacity_bytes(head.qtype, head.n, head.k,
                                                                         columns, columns));
                scratch(arena, ops::candidate_selector_path_workspace_capacity_bytes(
                                   ops::CandidateSelectorInput::Candidates, ops::kDmtpScored,
                                   ops::kDmtpScored, b, b));
            }
        }
    }
    return arena.peak_bytes();
}

std::size_t dmtp_context_workspace_bytes(std::int32_t max_cols) {
    if (max_cols <= 0) return 0;
    WorkspaceLayoutBuilder arena;
    constexpr std::int32_t H = ops::kDmtpHidden;
    auto scope               = arena.scope();
    (void)arena.alloc(DType::BF16, {H, max_cols});
    {
        auto s1 = arena.scope();
        (void)arena.alloc(DType::BF16, {H, max_cols});
        scratch(arena, fp8_linear_ws(H, ops::kDmtpTaps * H, 1, max_cols));
    }
    {
        auto s2 = arena.scope();
        (void)arena.alloc(DType::BF16, {2 * ops::kDmtpKvDim, max_cols});
        scratch(arena, fp8_linear_ws(2 * ops::kDmtpKvDim, H, 1, max_cols));
    }
    return arena.peak_bytes();
}

std::size_t dmtp_context_workspace_capacity(const ModelProfile& profile, const ExecutionShape& s) {
    WorkspaceLayoutBuilder arena;
    constexpr std::int32_t H = ops::kDmtpHidden;
    const auto max_cols = std::max<std::int32_t>(
        dimension(s.prefill_chunk), dimension(s.max_concurrency * (s.draft_tokens + 1)));
    const auto ctx_bytes = dmtp_context_workspace_bytes(max_cols);
    // Account for TextRun::finish full final_hc.mix during packed prefill
    {
        auto scope = arena.scope();
        (void)arena.alloc(DType::BF16, {H, dimension(s.prefill_chunk)});
        scratch(arena, ops::hc_mix_workspace_capacity_bytes(profile.text.final_hc, 1,
                                                            dimension(s.prefill_chunk)));
    }
    return std::max(ctx_bytes, arena.peak_bytes());
}

} // namespace ninfer::models::qwen4::execution
