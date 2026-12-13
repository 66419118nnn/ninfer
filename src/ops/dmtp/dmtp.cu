#include "ninfer/ops/dmtp.h"

#include "core/device.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/cuda/pipeline.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/quant/fp8.cuh"
#include "ops/sampling/kernels/random.cuh"

#include <cub/warp/warp_merge_sort.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

using namespace common;
using sampling_detail::sampling_uniform;

constexpr float kDmtpEps             = 1e-6f;
constexpr int kCandidates            = 16;
constexpr unsigned kFullWarpMask     = 0xffffffffu;
constexpr int kMmaWarps              = 4;
constexpr int kMmaThreads            = kMmaWarps * 32;
constexpr int kGroupHeads            = kDmtpQHeads / kDmtpKvHeads; // 8
constexpr int kMmaRows               = kDmtpBlock * kGroupHeads;   // 64
constexpr int kChunk                 = 16;
constexpr int kSmemStride            = kDmtpHeadDim + 8;
constexpr float kScaleLog2e          = 0.0625f * 1.4426950408889634f;
constexpr float kLn2                 = 0.6931471805599453f;
constexpr int kRawKv                 = kChunk * kDmtpHeadDim;
constexpr int kRawStage              = 2 * kRawKv + kChunk * 16;
constexpr int kRefTileKeys           = 16;

static_assert(2 * 2 * kChunk <= kMmaRows);
static_assert(2 * kChunk * kSmemStride * 2 + 2 * kRawStage <= kMmaRows * kSmemStride * 2);

__device__ __forceinline__ float bf16_round(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

__device__ __forceinline__ unsigned pack_bf16x2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&v);
}

__device__ __forceinline__ float dmtp_exp2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void load8(const __nv_bfloat16* p, float* out) {
    const uint4 raw = *reinterpret_cast<const uint4*>(p);
    const auto* b   = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) out[i] = __bfloat162float(b[i]);
}

// Partial NeoX RoPE over the first 64 of 256 dims: inv_freq_i = 1e7^(-2i/64), i < 32.
__device__ __forceinline__ void dmtp_rope_sincos(std::int32_t pos, int i, float& sine,
                                                 float& cosine) {
    constexpr double kLnTheta  = 16.11809565095831977; // ln(1e7)
    constexpr double kInvTwoPi = 1.59154943091895336e-01;
    constexpr double kTwoPi    = 6.28318530717958648e+00;
    const double inv           = exp(-double(i) * (2.0 / double(kDmtpRotaryDim)) * kLnTheta);
    const double angle         = double(pos) * inv;
    const float reduced        = float(angle - nearbyint(angle * kInvTwoPi) * kTwoPi);
    sincosf(reduced, &sine, &cosine);
}

__device__ __forceinline__ void norm_rope_values(const __nv_bfloat16* __restrict__ src,
                                                 const __nv_bfloat16* __restrict__ w_bf16,
                                                 std::int32_t pos, float* red, float* xs, float& y0,
                                                 float& y1) {
    const int tid  = static_cast<int>(threadIdx.x);
    const float x0 = __bfloat162float(src[tid]);
    const float x1 = __bfloat162float(src[tid + 128]);
    const float ss = warp_sum(x0 * x0 + x1 * x1);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    const float rstd = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / 256.0f) + kDmtpEps);
    const float g0   = 1.0f + __bfloat162float(w_bf16[tid]);
    const float g1   = 1.0f + __bfloat162float(w_bf16[tid + 128]);
    xs[tid]          = bf16_round(x0 * rstd * g0);
    xs[tid + 128]    = bf16_round(x1 * rstd * g1);
    __syncthreads();
    float y = xs[tid];
    if (tid < kDmtpRotaryDim) {
        const int half = kDmtpRotaryDim / 2;
        float s, c;
        dmtp_rope_sincos(pos, tid & (half - 1), s, c);
        y = tid < half ? xs[tid] * c - xs[tid + half] * s : xs[tid] * c + xs[tid - half] * s;
    }
    y0 = y;
    y1 = xs[tid + 128];
}

__device__ __forceinline__ void norm_rope_head(const __nv_bfloat16* __restrict__ src,
                                               const __nv_bfloat16* __restrict__ w_bf16,
                                               std::int32_t pos, __nv_bfloat16* __restrict__ dst,
                                               float* red, float* xs) {
    float y0, y1;
    norm_rope_values(src, w_bf16, pos, red, xs, y0, y1);
    dst[threadIdx.x]       = __float2bfloat16(y0);
    dst[threadIdx.x + 128] = __float2bfloat16(y1);
}

__device__ __forceinline__ void store_fp8_head(float y0, float y1, unsigned char* __restrict__ dst,
                                               float* __restrict__ scale_out, float* red) {
    const int tid = static_cast<int>(threadIdx.x);
    const float m = warp_max(fmaxf(fabsf(y0), fabsf(y1)));
    if ((tid & 31) == 0) red[tid >> 5] = m;
    __syncthreads();
    const float amax  = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    const float scale = amax > 0.0f ? amax / 448.0f : 1.0f;
    dst[tid]          = __nv_fp8_e4m3(y0 / scale).__x;
    dst[tid + 128]    = __nv_fp8_e4m3(y1 / scale).__x;
    if (tid == 0) *scale_out = scale;
}

// ---------------------------------------------------------------------------
// 1. Startup BF16 -> FP8_E4M3FN_ROW_BF16 row quantizer

__global__ void bf16_to_fp8_row_quantize_kernel(const __nv_bfloat16* __restrict__ src,
                                                std::int32_t K, unsigned char* __restrict__ codes,
                                                __nv_bfloat16* __restrict__ scales) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* row_in = src + static_cast<std::int64_t>(row) * K;
    unsigned char* row_out      = codes + static_cast<std::int64_t>(row) * K;

    float local_max = 0.0f;
    for (int c = tid; c < K; c += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(row_in[c])));
    }
    local_max = warp_max(local_max);
    __shared__ float warp_red[8];
    if ((tid & 31) == 0) warp_red[tid >> 5] = local_max;
    __syncthreads();
    float amax = 0.0f;
    if (tid == 0) {
        const int warps = static_cast<int>(blockDim.x) >> 5;
        for (int w = 0; w < warps; ++w) amax = fmaxf(amax, warp_red[w]);
        const float raw_scale       = amax > 0.0f ? amax / 448.0f : 1.0f;
        const __nv_bfloat16 bf_s    = __float2bfloat16(raw_scale);
        scales[row]                 = bf_s;
        const float rounded_scale   = __bfloat162float(bf_s);
        warp_red[0]                 = rounded_scale > 0.0f ? (1.0f / rounded_scale) : 1.0f;
    }
    __syncthreads();
    const float inv_scale = warp_red[0];
    for (int c = tid; c < K; c += blockDim.x) {
        row_out[c] = __nv_fp8_e4m3(__bfloat162float(row_in[c]) * inv_scale).__x;
    }
}

__global__ void bf16_to_q8_g32_fp16_quantize_kernel(const __nv_bfloat16* __restrict__ src,
                                                    std::int32_t K,
                                                    std::int8_t* __restrict__ codes,
                                                    __half* __restrict__ scales) {
    constexpr int kGroup = 32;
    const int row        = static_cast<int>(blockIdx.x);
    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int num_warps  = static_cast<int>(blockDim.x) >> 5;
    const int groups     = K / kGroup;

    const __nv_bfloat16* row_in = src + static_cast<std::int64_t>(row) * K;
    std::int8_t* row_out        = codes + static_cast<std::int64_t>(row) * K;
    __half* row_scales          = scales + static_cast<std::int64_t>(row) * groups;

    for (int g = warp; g < groups; g += num_warps) {
        const int col   = g * kGroup + lane;
        const float val = __bfloat162float(row_in[col]);
        const float amax = warp_max(fabsf(val));
        const float raw  = amax > 0.0f ? (amax / 127.0f) : 1.0f;
        const __half hs  = __float2half_rn(raw);
        const float s    = __half2float(hs);
        if (lane == 0) row_scales[g] = hs;
        const float inv = s > 0.0f ? (1.0f / s) : 0.0f;
        int q           = __float2int_rn(val * inv);
        q               = max(-127, min(127, q));
        row_out[col]    = static_cast<std::int8_t>(q);
    }
}

// ---------------------------------------------------------------------------
// 2. Context KV write (batched & ragged)

__device__ __forceinline__ void write_kv_slot(const __nv_bfloat16* __restrict__ row,
                                              const __nv_bfloat16* __restrict__ k_norm,
                                              std::int32_t pos, int head, std::int64_t state_off,
                                              DmtpCacheLayerView cache) {
    const std::int32_t slot = pos & cache.capacity_mask;
    const int tid           = static_cast<int>(threadIdx.x);
    std::byte* seq_base     = cache.base + state_off;
    std::byte* k_base       = seq_base + cache.k_field_offset;
    std::byte* v_base       = seq_base + cache.v_field_offset;
    float* fp8_scales =
        cache.is_fp8 ? reinterpret_cast<float*>(seq_base + cache.scales_field_offset) : nullptr;
    if (head >= kDmtpKvHeads) {
        const int vh             = head - kDmtpKvHeads;
        const __nv_bfloat16* src = row + kDmtpKvDim + vh * kDmtpHeadDim;
        const std::int64_t off   = static_cast<std::int64_t>(slot) * kDmtpKvDim + vh * kDmtpHeadDim;
        if (cache.is_fp8) {
            __shared__ float vred[4];
            store_fp8_head(__bfloat162float(src[tid]), __bfloat162float(src[tid + 128]),
                           reinterpret_cast<unsigned char*>(v_base) + off,
                           fp8_scales + static_cast<std::int64_t>(slot) * 4 + 2 + vh, vred);
            return;
        }
        auto* dst      = reinterpret_cast<__nv_bfloat16*>(v_base) + off;
        dst[tid]       = src[tid];
        dst[tid + 128] = src[tid + 128];
        return;
    }
    __shared__ float red[4];
    __shared__ float xs[kDmtpHeadDim];
    const std::int64_t off = static_cast<std::int64_t>(slot) * kDmtpKvDim + head * kDmtpHeadDim;
    if (cache.is_fp8) {
        float y0, y1;
        norm_rope_values(row + head * kDmtpHeadDim, k_norm, pos, red, xs, y0, y1);
        store_fp8_head(bf16_round(y0), bf16_round(y1),
                       reinterpret_cast<unsigned char*>(k_base) + off,
                       fp8_scales + static_cast<std::int64_t>(slot) * 4 + head, red);
        return;
    }
    norm_rope_head(row + head * kDmtpHeadDim, k_norm, pos,
                   reinterpret_cast<__nv_bfloat16*>(k_base) + off, red, xs);
}

__global__ void dmtp_ctx_kv_write_kernel(const __nv_bfloat16* __restrict__ kv_raw,
                                         const __nv_bfloat16* __restrict__ k_norm,
                                         const std::int32_t* __restrict__ positions,
                                         const std::int32_t* __restrict__ valid_columns,
                                         std::int32_t T, DmtpCacheLayerView cache) {
    const int t    = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int b    = static_cast<int>(blockIdx.z);
    if (t >= valid_columns[b]) return;
    const std::int64_t state_off = cache.state_offsets[b];
    if (state_off < 0) return;
    // Skip overwritten prefix tokens when T > ring capacity to avoid slot collision races.
    const std::int32_t valid = valid_columns[b];
    if (t < valid - (cache.capacity_mask + 1)) return;
    const std::int64_t col = static_cast<std::int64_t>(b) * T + t;
    write_kv_slot(kv_raw + col * (2 * kDmtpKvDim), k_norm, positions[col], head, state_off, cache);
}

__global__ void dmtp_ctx_kv_write_ragged_kernel(const __nv_bfloat16* __restrict__ kv_raw,
                                                const __nv_bfloat16* __restrict__ k_norm,
                                                const std::int32_t* __restrict__ positions,
                                                const std::int32_t* __restrict__ cu_seqlens,
                                                const std::int32_t* __restrict__ token_to_seq,
                                                DmtpCacheLayerView cache) {
    const int idx  = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int seg  = token_to_seq[idx];
    const int end  = cu_seqlens[seg + 1];
    if (idx < end - (cache.capacity_mask + 1)) return;
    const std::int64_t state_off = cache.state_offsets[seg];
    if (state_off < 0) return;
    write_kv_slot(kv_raw + static_cast<std::int64_t>(idx) * (2 * kDmtpKvDim), k_norm,
                  positions[idx], head, state_off, cache);
}

// ---------------------------------------------------------------------------
// 3. T1 selection with exact top_k / min_p / top_p alignment + CUDA 13.4 conditional handle

__device__ __forceinline__ std::uint32_t ordered_score_bits(float score) {
    const auto bits = __float_as_uint(score);
    return (bits & 0x80000000U) ? ~bits : (bits ^ 0x80000000U);
}

__device__ __forceinline__ std::uint64_t score_id_order_key(float score, int rank) {
    return (std::uint64_t(ordered_score_bits(score)) << 32) |
           std::uint64_t(0xFFFFFFFFU - static_cast<std::uint32_t>(rank));
}

__device__ __forceinline__ float score_from_order_key(std::uint64_t key) {
    const auto ordered = static_cast<std::uint32_t>(key >> 32);
    const auto bits    = (ordered & 0x80000000U) ? (ordered ^ 0x80000000U) : ~ordered;
    return __uint_as_float(bits);
}

__device__ __forceinline__ int id_from_order_key(std::uint64_t key) {
    return static_cast<int>(0xFFFFFFFFU - static_cast<std::uint32_t>(key));
}

__device__ __forceinline__ std::uint64_t bitonic_sort16_desc(std::uint64_t key, int lane) {
#pragma unroll
    for (int size = 2; size <= kCandidates; size <<= 1) {
        const bool dir = (lane & size) == 0;
#pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const auto other    = __shfl_xor_sync(kFullWarpMask, key, stride);
            const bool want_max = ((lane & stride) == 0) == dir;
            key = want_max ? (key > other ? key : other) : (key < other ? key : other);
        }
    }
    return key;
}

__device__ __forceinline__ float scaled_score_diff(float score, float maximum, float temperature) {
    if (!isfinite(score)) return -CUDART_INF_F;
    if (score == maximum) return 0.0f;
    return (score - maximum) / temperature;
}

__global__ void dmtp_t1_select_kernel(const float* __restrict__ scores_top16,
                                      const std::int32_t* __restrict__ ids_top16,
                                      const SamplingConfig* __restrict__ configs,
                                      const std::int32_t* __restrict__ frontiers,
                                      const std::int32_t* __restrict__ live_rows,
                                      const float* __restrict__ early_exit_tau_dev,
                                      std::int32_t batch, std::int32_t draft_stride,
                                      std::int32_t* __restrict__ drafts_out,
                                      std::int32_t* __restrict__ candidate_ids_out,
                                      float* __restrict__ proposal_q_out,
                                      float* __restrict__ confidences_out,
                                      std::int32_t* __restrict__ t1_ids_out,
                                      std::int32_t* __restrict__ t1_frontiers_out,
                                      std::int32_t* __restrict__ tail_ran_out,
#if CUDART_VERSION >= 12040
                                      cudaGraphConditionalHandle cond_handle
#else
                                      std::uint64_t cond_handle
#endif
) {
    const int b    = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    __shared__ int row_want[32];
    __shared__ float prob_scratch[32][kCandidates];

    const bool active = b < batch && (!live_rows || live_rows[b] != 0);
    int want_tail     = 0;
    if (b < batch) {
        const std::int64_t slot0_off = static_cast<std::int64_t>(b) * draft_stride;
        if (!active) {
            if (lane < kCandidates) {
                candidate_ids_out[slot0_off * kCandidates + lane] = 0;
                proposal_q_out[slot0_off * kCandidates + lane]    = 0.0f;
            }
            if (lane == 0) {
                drafts_out[slot0_off]      = 0;
                confidences_out[slot0_off] = 0.0f;
                t1_ids_out[b]              = 0;
                t1_frontiers_out[b]        = 0;
            }
        } else {
            const SamplingConfig cfg = configs[b];
            const float edge =
                lane < kCandidates ? scores_top16[static_cast<std::int64_t>(b) * kCandidates + lane]
                                   : -CUDART_INF_F;
            const std::int32_t id =
                lane < kCandidates ? ids_top16[static_cast<std::int64_t>(b) * kCandidates + lane]
                                   : INT_MAX;
            const float maximum     = warp_max(edge);
            const float temperature = cfg.temperature;
            float confidence        = 0.0f;
            float probability       = 0.0f;
            int selected            = 0;
            float ee_prob           = 0.0f;

            if (temperature <= 0.0f) {
                const float w    = (lane < kCandidates && isfinite(edge)) ? __expf(edge - maximum) : 0.0f;
                const float mass = warp_sum(w);
                confidence       = mass > 0.0f ? (1.0f / mass) : 0.0f;
                const unsigned winners =
                    __ballot_sync(kFullWarpMask, lane < kCandidates && edge == maximum);
                selected    = winners == 0 ? 0 : __ffs(winners) - 1;
                probability = (lane == selected) ? 1.0f : 0.0f;
                ee_prob     = confidence;
            } else {
                const float weight =
                    lane < kCandidates ? __expf(scaled_score_diff(edge, maximum, temperature)) : 0.0f;
                const float mass = warp_sum(weight);
                confidence       = mass > 0.0f ? (1.0f / mass) : 0.0f;
                const bool truncate =
                    (cfg.top_k > 0 && cfg.top_k < kCandidates) || cfg.min_p > 0.0f || cfg.top_p < 1.0f;
                if (!truncate) {
                    probability = (lane < kCandidates && mass > 0.0f) ? (weight / mass) : 0.0f;
                } else {
                    const std::uint64_t raw_key =
                        (lane < kCandidates && isfinite(edge)) ? score_id_order_key(edge, lane) : 0ULL;
                    const std::uint64_t sorted_key = bitonic_sort16_desc(raw_key, lane);
                    const int cap =
                        (cfg.top_k > 0 && cfg.top_k < kCandidates) ? cfg.top_k : kCandidates;
                    const float sorted_edge = (lane < kCandidates && sorted_key != 0ULL)
                                                  ? score_from_order_key(sorted_key)
                                                  : -CUDART_INF_F;
                    const float w_sorted =
                        (lane < cap && sorted_key != 0ULL)
                            ? __expf(scaled_score_diff(sorted_edge, maximum, temperature))
                            : 0.0f;
                    const float top_k_sum = warp_sum(lane < kCandidates ? w_sorted : 0.0f);
                    float cum_sorted      = lane < kCandidates ? w_sorted : 0.0f;
#pragma unroll
                    for (int offset = 1; offset < kCandidates; offset *= 2) {
                        const float prev = __shfl_up_sync(kFullWarpMask, cum_sorted, offset);
                        if (lane >= offset && lane < kCandidates) cum_sorted += prev;
                    }
                    const float shifted_cum = __shfl_up_sync(kFullWarpMask, cum_sorted, 1);
                    const float prev_cum    = (lane > 0 && lane < kCandidates) ? shifted_cum : 0.0f;
                    const bool pass_min_p   = (lane == 0) || !(cfg.min_p > 0.0f && w_sorted < cfg.min_p);
                    const bool top_p_active = cfg.top_p < 1.0f;
                    const float top_p_goal  = cfg.top_p * top_k_sum;
                    const bool keep =
                        (lane < cap && sorted_key != 0ULL) &&
                        (lane == 0 || (pass_min_p && !(top_p_active && prev_cum >= top_p_goal)));
                    const float kept_w      = keep ? w_sorted : 0.0f;
                    const float ssum        = warp_sum(lane < kCandidates ? kept_w : 0.0f);
                    const float sorted_prob = (keep && ssum > 0.0f) ? (kept_w / ssum) : 0.0f;
                    if (lane < kCandidates) prob_scratch[b][lane] = 0.0f;
                    __syncwarp();
                    if (lane < kCandidates && sorted_key != 0ULL)
                        prob_scratch[b][id_from_order_key(sorted_key)] = sorted_prob;
                    __syncwarp();
                    probability = lane < kCandidates ? prob_scratch[b][lane] : 0.0f;
                }
                float uniform = lane == 0
                                    ? sampling_uniform(cfg.seed, frontiers[b],
                                                       kSamplePurposeDFlash2Proposal, 0U)
                                    : 0.0f;
                uniform          = __shfl_sync(kFullWarpMask, uniform, 0);
                float cumulative = probability;
#pragma unroll
                for (int offset = 1; offset < kCandidates; offset *= 2) {
                    const float prev = __shfl_up_sync(kFullWarpMask, cumulative, offset);
                    if (lane >= offset) cumulative += prev;
                }
                const unsigned hits =
                    __ballot_sync(kFullWarpMask, lane < kCandidates && probability > 0.0f &&
                                                     uniform < cumulative);
                const unsigned positive =
                    __ballot_sync(kFullWarpMask, lane < kCandidates && probability > 0.0f);
                selected = hits ? (__ffs(hits) - 1) : (positive ? (31 - __clz(positive)) : 0);
                ee_prob  = __shfl_sync(kFullWarpMask, probability, selected);
            }

            const std::int32_t chosen_id = __shfl_sync(kFullWarpMask, id, selected);
            if (lane < kCandidates) {
                candidate_ids_out[slot0_off * kCandidates + lane] = id;
                proposal_q_out[slot0_off * kCandidates + lane]    = probability;
            }
            if (lane == 0) {
                drafts_out[slot0_off]      = chosen_id;
                confidences_out[slot0_off] = confidence;
                t1_ids_out[b]              = chosen_id;
                t1_frontiers_out[b]        = frontiers[b] + 1;
                const float tau            = early_exit_tau_dev ? *early_exit_tau_dev : 0.0f;
                want_tail                  = (draft_stride > 1 && (tau <= 0.0f || ee_prob >= tau)) ? 1 : 0;
            }
        }
    }
    if (lane == 0 && b < batch) row_want[b] = want_tail;
    __syncthreads();
    if (threadIdx.x == 0) {
        int any = 0;
        for (int i = 0; i < batch; ++i) any |= row_want[i];
        *tail_ran_out = any;
#if CUDART_VERSION >= 12040
        if (cond_handle != 0) cudaGraphSetConditional(cond_handle, any ? 1u : 0u);
#else
        (void)cond_handle;
#endif
    }
}

// ---------------------------------------------------------------------------
// 4. Block embedding into 4-stream BF16 residual [2048, 4, 8*B]

__global__ void dmtp_embed_block_kernel(const __nv_bfloat16* __restrict__ embed_table,
                                        const std::int32_t* __restrict__ anchors,
                                        const std::int32_t* __restrict__ t1_ids,
                                        const __nv_bfloat16* __restrict__ cond_delta,
                                        __nv_bfloat16* __restrict__ residual) {
    const int s   = static_cast<int>(blockIdx.x);
    const int b   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const std::int32_t tok =
        s == 0 ? anchors[b] : (s == 1 ? t1_ids[b] : (kDmtpMaskBase + s - 1));
    uint4 out_vec =
        reinterpret_cast<const uint4*>(embed_table + static_cast<std::int64_t>(tok) * kDmtpHidden)[tid];
    if (s == 1) {
        const uint4 dv = reinterpret_cast<const uint4*>(
            cond_delta + static_cast<std::int64_t>(b) * kDmtpHidden)[tid];
        const auto* eb = reinterpret_cast<const __nv_bfloat16*>(&out_vec);
        const auto* db = reinterpret_cast<const __nv_bfloat16*>(&dv);
        uint4 sum_vec;
        auto* ob = reinterpret_cast<__nv_bfloat16*>(&sum_vec);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            ob[i] = __float2bfloat16(__bfloat162float(eb[i]) + __bfloat162float(db[i]));
        out_vec = sum_vec;
    }
    const std::int64_t m = static_cast<std::int64_t>(b) * kDmtpBlock + s;
    __nv_bfloat16* col   = residual + m * 4 * kDmtpHidden + tid * 8;
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        *reinterpret_cast<uint4*>(col + st * kDmtpHidden) = out_vec;
    }
}

__global__ void dmtp_build_block_ids_kernel(const std::int32_t* __restrict__ anchors,
                                            const std::int32_t* __restrict__ t1_ids,
                                            std::int32_t* __restrict__ block_ids,
                                            std::int32_t batch) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= batch * kDmtpBlock) return;
    const int b = idx / kDmtpBlock;
    const int s = idx % kDmtpBlock;
    block_ids[idx] = s == 0 ? anchors[b] : (s == 1 ? t1_ids[b] : (kDmtpMaskBase + s - 1));
}

__global__ void dmtp_broadcast_block_residual_kernel(const __nv_bfloat16* __restrict__ block_emb,
                                                     const __nv_bfloat16* __restrict__ cond_delta,
                                                     __nv_bfloat16* __restrict__ residual) {
    const int s          = static_cast<int>(blockIdx.x);
    const int b          = static_cast<int>(blockIdx.y);
    const int tid        = static_cast<int>(threadIdx.x);
    const std::int64_t m = static_cast<std::int64_t>(b) * kDmtpBlock + s;
    uint4 out_vec = reinterpret_cast<const uint4*>(block_emb + m * kDmtpHidden)[tid];
    if (s == 1) {
        const uint4 dv = reinterpret_cast<const uint4*>(
            cond_delta + static_cast<std::int64_t>(b) * kDmtpHidden)[tid];
        const auto* eb = reinterpret_cast<const __nv_bfloat16*>(&out_vec);
        const auto* db = reinterpret_cast<const __nv_bfloat16*>(&dv);
        uint4 sum_vec;
        auto* ob = reinterpret_cast<__nv_bfloat16*>(&sum_vec);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            ob[i] = __float2bfloat16(__bfloat162float(eb[i]) + __bfloat162float(db[i]));
        out_vec = sum_vec;
    }
    __nv_bfloat16* col = residual + m * 4 * kDmtpHidden + tid * 8;
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        *reinterpret_cast<uint4*>(col + st * kDmtpHidden) = out_vec;
    }
}

// ---------------------------------------------------------------------------
// 5. Dynamic grouped conv (side-0 prepare & side-1 finish + clamp + HC combine)

__global__ void dmtp_conv_prepare_kernel(const __nv_bfloat16* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ proj_out,
                                         const __nv_bfloat16* __restrict__ base_kernel,
                                         __nv_bfloat16* __restrict__ prepared) {
    constexpr int kGroups = kDmtpHidden / 16; // 128
    const int t           = static_cast<int>(blockIdx.x);
    const int b           = static_cast<int>(blockIdx.y);
    const int tid         = static_cast<int>(threadIdx.x);
    const int g           = tid >> 1;
    const std::int64_t m  = static_cast<std::int64_t>(b) * kDmtpBlock + t;
    const __nv_bfloat16* proj_row = proj_out + m * 512;
    const float d0        = __bfloat162float(proj_row[0 * kGroups + g]);
    const float d1        = __bfloat162float(proj_row[1 * kGroups + g]);
    float b0[8], b1[8], x0[8], x1[8] = {};
    load8(base_kernel + 0 * kDmtpHidden + tid * 8, b0);
    load8(base_kernel + 1 * kDmtpHidden + tid * 8, b1);
    load8(x + m * kDmtpHidden + tid * 8, x0);
    if (t >= 1) load8(x + (m - 1) * kDmtpHidden + tid * 8, x1);
    uint4 out_vec;
    auto* ob = reinterpret_cast<__nv_bfloat16*>(&out_vec);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = (b0[i] + d0) * x0[i];
        if (t >= 1) acc += (b1[i] + d1) * x1[i];
        ob[i] = __float2bfloat16(acc);
    }
    *reinterpret_cast<uint4*>(prepared + m * kDmtpHidden + tid * 8) = out_vec;
}

__global__ void dmtp_conv_finish_combine_kernel(const __nv_bfloat16* __restrict__ sub_out,
                                                const __nv_bfloat16* __restrict__ proj_out,
                                                const __nv_bfloat16* __restrict__ base_kernel,
                                                const float* __restrict__ inj, float clip,
                                                __nv_bfloat16* __restrict__ residual) {
    constexpr int kGroups = kDmtpHidden / 16; // 128
    const int t           = static_cast<int>(blockIdx.x);
    const int b           = static_cast<int>(blockIdx.y);
    const int tid         = static_cast<int>(threadIdx.x);
    const int g           = tid >> 1;
    const std::int64_t m  = static_cast<std::int64_t>(b) * kDmtpBlock + t;
    const __nv_bfloat16* proj_row = proj_out + m * 512;
    const float d0        = __bfloat162float(proj_row[2 * kGroups + g]);
    const float d1        = __bfloat162float(proj_row[3 * kGroups + g]);
    float b0[8], b1[8], x0[8], x1[8] = {};
    load8(base_kernel + 2 * kDmtpHidden + tid * 8, b0);
    load8(base_kernel + 3 * kDmtpHidden + tid * 8, b1);
    load8(sub_out + m * kDmtpHidden + tid * 8, x0);
    if (t >= 1) load8(sub_out + (m - 1) * kDmtpHidden + tid * 8, x1);
    float a[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = (b0[i] + d0) * x0[i];
        if (t >= 1) acc += (b1[i] + d1) * x1[i];
        a[i] = bf16_round(acc);
        if (clip > 0.0f) a[i] = fminf(fmaxf(a[i], -clip), clip);
    }
    const float4 gates = reinterpret_cast<const float4*>(inj)[m];
    const float gs[4]  = {gates.x, gates.y, gates.z, gates.w};
    __nv_bfloat16* col = residual + m * 4 * kDmtpHidden + tid * 8;
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        float cur[8];
        load8(col + st * kDmtpHidden, cur);
        uint4 out_vec;
        auto* ob = reinterpret_cast<__nv_bfloat16*>(&out_vec);
#pragma unroll
        for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16(fmaf(a[i], gs[st], cur[i]));
        *reinterpret_cast<uint4*>(col + st * kDmtpHidden) = out_vec;
    }
}

// ---------------------------------------------------------------------------
// 6. Block Q/K norm + partial NeoX RoPE + V split

__global__ void dmtp_qk_norm_rope_kernel(const __nv_bfloat16* __restrict__ qkvg,
                                         const __nv_bfloat16* __restrict__ q_norm,
                                         const __nv_bfloat16* __restrict__ k_norm,
                                         const std::int32_t* __restrict__ frontiers,
                                         __nv_bfloat16* __restrict__ q_out,
                                         __nv_bfloat16* __restrict__ k_out,
                                         __nv_bfloat16* __restrict__ v_out) {
    const int t              = static_cast<int>(blockIdx.x);
    const int head           = static_cast<int>(blockIdx.y);
    const int b              = static_cast<int>(blockIdx.z);
    const int tid            = static_cast<int>(threadIdx.x);
    const std::int64_t m     = static_cast<std::int64_t>(b) * kDmtpBlock + t;
    const __nv_bfloat16* row = qkvg + m * kDmtpQkvgRows;
    const __nv_bfloat16* kv  = row + 2 * kDmtpQDim;
    if (head >= kDmtpQHeads + kDmtpKvHeads) {
        const int vh             = head - kDmtpQHeads - kDmtpKvHeads;
        const __nv_bfloat16* src = kv + kDmtpKvDim + vh * kDmtpHeadDim;
        __nv_bfloat16* dst       = v_out + m * kDmtpKvDim + vh * kDmtpHeadDim;
        dst[tid]                 = src[tid];
        dst[tid + 128]           = src[tid + 128];
        return;
    }
    __shared__ float red[4];
    __shared__ float xs[kDmtpHeadDim];
    const std::int32_t pos = frontiers[b] + t;
    if (head < kDmtpQHeads) {
        norm_rope_head(row + head * kDmtpHeadDim, q_norm, pos,
                       q_out + m * kDmtpQDim + head * kDmtpHeadDim, red, xs);
    } else {
        const int kh = head - kDmtpQHeads;
        norm_rope_head(kv + kh * kDmtpHeadDim, k_norm, pos,
                       k_out + m * kDmtpKvDim + kh * kDmtpHeadDim, red, xs);
    }
}

// ---------------------------------------------------------------------------
// 7. Non-causal Tensor-Core Split-K GQA Attention (BF16 ring & FP8 ring)

__device__ __forceinline__ void dmtp_load_chunk(__nv_bfloat16* sk, __nv_bfloat16* sv,
                                                const __nv_bfloat16* __restrict__ k_block,
                                                const __nv_bfloat16* __restrict__ v_block,
                                                const __nv_bfloat16* __restrict__ k_cache,
                                                const __nv_bfloat16* __restrict__ v_cache,
                                                std::int32_t p0, std::int32_t k_end,
                                                std::int32_t frontier, std::int32_t cache_mask,
                                                int kvh) {
    for (int i = static_cast<int>(threadIdx.x); i < kChunk * 32; i += kMmaThreads) {
        const int key           = i >> 5;
        const int part          = i & 31;
        const std::int32_t p    = p0 + key;
        const int col           = kvh * kDmtpHeadDim + part * 8;
        const __nv_bfloat16* kp = k_cache;
        const __nv_bfloat16* vp = v_cache;
        int bytes               = 0;
        if (p < k_end) {
            bytes = 16;
            if (p < frontier) {
                const std::int64_t off =
                    static_cast<std::int64_t>(p & cache_mask) * kDmtpKvDim + col;
                kp = k_cache + off;
                vp = v_cache + off;
            } else {
                const std::int64_t off =
                    static_cast<std::int64_t>(p - frontier) * kDmtpKvDim + col;
                kp = k_block + off;
                vp = v_block + off;
            }
        }
        cp_async_zfill<16, Cache::cg>(sk + key * kSmemStride + part * 8, kp, bytes);
        cp_async_zfill<16, Cache::cg>(sv + key * kSmemStride + part * 8, vp, bytes);
    }
    cp_commit();
}

__device__ __forceinline__ void dmtp_load_chunk_fp8(unsigned char* raw,
                                                    const unsigned char* __restrict__ k_cache,
                                                    const unsigned char* __restrict__ v_cache,
                                                    const float* __restrict__ scales,
                                                    std::int32_t p0, std::int32_t k_end,
                                                    std::int32_t frontier, std::int32_t cache_mask,
                                                    int kvh) {
    for (int i = static_cast<int>(threadIdx.x); i < kChunk * 16; i += kMmaThreads) {
        const int key        = i >> 4;
        const int part       = i & 15;
        const std::int32_t p = p0 + key;
        const bool live      = p < k_end && p < frontier;
        const std::int64_t off =
            live ? static_cast<std::int64_t>(p & cache_mask) * kDmtpKvDim + kvh * kDmtpHeadDim +
                       part * 16
                 : 0;
        cp_async_zfill<16, Cache::cg>(raw + key * kDmtpHeadDim + part * 16, k_cache + off,
                                      live ? 16 : 0);
        cp_async_zfill<16, Cache::cg>(raw + kRawKv + key * kDmtpHeadDim + part * 16, v_cache + off,
                                      live ? 16 : 0);
    }
    if (threadIdx.x < kChunk) {
        const std::int32_t p = p0 + static_cast<int>(threadIdx.x);
        const bool live      = p < k_end && p < frontier;
        const float* src     = live ? scales + static_cast<std::int64_t>(p & cache_mask) * 4 : scales;
        cp_async_zfill<16, Cache::cg>(raw + 2 * kRawKv + threadIdx.x * 16, src, live ? 16 : 0);
    }
    cp_commit();
}

__device__ __forceinline__ unsigned fp8x2_to_bf16x2(unsigned short v) {
    const __half2_raw h    = __nv_cvt_fp8x2_to_halfraw2(v, __NV_E4M3);
    const float2 f         = __half22float2(*reinterpret_cast<const __half2*>(&h));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const unsigned*>(&b);
}

__device__ __forceinline__ void dmtp_convert_chunk_fp8(__nv_bfloat16* sk, __nv_bfloat16* sv,
                                                       const unsigned char* raw,
                                                       const __nv_bfloat16* __restrict__ k_block,
                                                       const __nv_bfloat16* __restrict__ v_block,
                                                       std::int32_t p0, std::int32_t k_end,
                                                       std::int32_t frontier, int kvh) {
    for (int i = static_cast<int>(threadIdx.x); i < 2 * kChunk * 16; i += kMmaThreads) {
        const int is_v       = i >= kChunk * 16;
        const int j          = i - is_v * kChunk * 16;
        const int key        = j >> 4;
        const int part       = j & 15;
        const std::int32_t p = p0 + key;
        __nv_bfloat16* dst   = (is_v ? sv : sk) + key * kSmemStride + part * 16;
        uint4 lo, hi;
        if (p >= frontier && p < k_end) {
            const __nv_bfloat16* src =
                (is_v ? v_block : k_block) +
                static_cast<std::int64_t>(p - frontier) * kDmtpKvDim + kvh * kDmtpHeadDim +
                part * 16;
            lo = load_vec<uint4>(src);
            hi = load_vec<uint4>(src + 8);
        } else {
            const uint4 r = load_vec<uint4>(raw + is_v * kRawKv + key * kDmtpHeadDim + part * 16);
            lo = make_uint4(fp8x2_to_bf16x2(r.x & 0xffffu), fp8x2_to_bf16x2(r.x >> 16),
                            fp8x2_to_bf16x2(r.y & 0xffffu), fp8x2_to_bf16x2(r.y >> 16));
            hi = make_uint4(fp8x2_to_bf16x2(r.z & 0xffffu), fp8x2_to_bf16x2(r.z >> 16),
                            fp8x2_to_bf16x2(r.w & 0xffffu), fp8x2_to_bf16x2(r.w >> 16));
        }
        store_vec(dst, lo);
        store_vec(dst + 8, hi);
    }
}

template <bool kFp8>
__launch_bounds__(kMmaThreads, 2) __global__
    void dmtp_attn_mma_kernel(const __nv_bfloat16* __restrict__ q_all,
                              const __nv_bfloat16* __restrict__ k_block_all,
                              const __nv_bfloat16* __restrict__ v_block_all,
                              DmtpCacheLayerView cache, const std::int32_t* __restrict__ frontiers,
                              const std::int32_t* __restrict__ live_rows, std::int32_t lookback,
                              std::int32_t splits, float* __restrict__ split_ws_all) {
    __shared__ __align__(16) __nv_bfloat16 smem[kMmaRows * kSmemStride];
    const int split  = static_cast<int>(blockIdx.x);
    const int kvh    = static_cast<int>(blockIdx.y);
    const int b      = static_cast<int>(blockIdx.z);
    const int thread = static_cast<int>(threadIdx.x);
    const int warp   = thread >> 5;
    const int lane   = thread & 31;
    const int g      = lane >> 2;
    const int c      = lane & 3;

    const std::int64_t ws_row_stride =
        static_cast<std::int64_t>(kDmtpBlock) * kDmtpQHeads * splits * kDmtpSplitStride;
    float* split_ws = split_ws_all + static_cast<std::int64_t>(b) * ws_row_stride;
    auto out_ptr = [&](int j, int h) {
        return split_ws +
               ((static_cast<std::int64_t>(j) * kDmtpQHeads + kvh * kGroupHeads + h) * splits +
                split) *
                   kDmtpSplitStride;
    };

    const std::int64_t state_off = cache.state_offsets[b];
    if ((live_rows && live_rows[b] == 0) || state_off < 0) {
        if (thread < kMmaRows) {
            float* out            = out_ptr(thread >> 3, thread & 7);
            out[kDmtpHeadDim]     = -INFINITY;
            out[kDmtpHeadDim + 1] = 0.0f;
        }
        return;
    }

    const __nv_bfloat16* q       = q_all + static_cast<std::int64_t>(b) * kDmtpBlock * kDmtpQDim;
    const __nv_bfloat16* k_block = k_block_all + static_cast<std::int64_t>(b) * kDmtpBlock * kDmtpKvDim;
    const __nv_bfloat16* v_block = v_block_all + static_cast<std::int64_t>(b) * kDmtpBlock * kDmtpKvDim;
    const std::byte* seq_base    = cache.base + state_off;
    const auto* k_cache          = reinterpret_cast<const __nv_bfloat16*>(seq_base + cache.k_field_offset);
    const auto* v_cache          = reinterpret_cast<const __nv_bfloat16*>(seq_base + cache.v_field_offset);
    const auto* cache_scales     = kFp8 ? reinterpret_cast<const float*>(seq_base + cache.scales_field_offset)
                                        : nullptr;

    const std::int32_t frontier = frontiers[b];
    const std::int32_t lo_all   = lookback < 0 ? 0 : max(0, frontier - lookback);
    const std::int32_t end_all  = frontier + kDmtpBlock;
    const std::int32_t chunks   = (end_all - lo_all + kChunk - 1) / kChunk;
    const std::int32_t per      = (chunks + splits - 1) / splits;
    const std::int32_t k_begin  = lo_all + split * per * kChunk;
    const std::int32_t k_end    = min(end_all, k_begin + per * kChunk);
    if (k_begin >= k_end) {
        if (thread < kMmaRows) {
            float* out            = out_ptr(thread >> 3, thread & 7);
            out[kDmtpHeadDim]     = -INFINITY;
            out[kDmtpHeadDim + 1] = 0.0f;
        }
        return;
    }

    for (int i = thread; i < kMmaRows * 32; i += kMmaThreads) {
        const int row = i >> 5;
        const int j   = row >> 3;
        const uint4 v = load_vec<uint4>(
            q + (static_cast<std::int64_t>(j) * kDmtpQHeads + kvh * kGroupHeads + (row & 7)) *
                    kDmtpHeadDim +
            (i & 31) * 8);
        store_vec(smem + row * kSmemStride + (i & 31) * 8, v);
    }
    __syncthreads();
    unsigned qa[kDmtpHeadDim / 16][4];
#pragma unroll
    for (int ks = 0; ks < kDmtpHeadDim / 16; ++ks) {
        const int offset = (warp * 16 + (lane & 15)) * kSmemStride + ks * 16 + (lane >> 4) * 8;
        ldmatrix_x4(qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], smem_addr(smem + offset));
    }
    __syncthreads();

    const int j0            = warp * 2;
    const std::int32_t vis0 = lookback < 0 ? INT_MIN : frontier + j0 - lookback;
    const std::int32_t vis1 = lookback < 0 ? INT_MIN : frontier + j0 + 1 - lookback;
    float o[kDmtpHeadDim / 8][4] = {};
    float m_run[2]               = {-INFINITY, -INFINITY};
    float l_run[2]               = {0.0f, 0.0f};

    const int nchunks = (k_end - k_begin + kChunk - 1) / kChunk;
    auto stage_k      = [&](int st) { return smem + st * 2 * kChunk * kSmemStride; };
    auto raw_stage    = [&](int st) {
        return reinterpret_cast<unsigned char*>(smem + 2 * kChunk * kSmemStride) + st * kRawStage;
    };
    const auto* k8 = reinterpret_cast<const unsigned char*>(k_cache);
    const auto* v8 = reinterpret_cast<const unsigned char*>(v_cache);
    auto load      = [&](int c_index) {
        const std::int32_t p = k_begin + c_index * kChunk;
        if constexpr (kFp8) {
            dmtp_load_chunk_fp8(raw_stage(c_index & 1), k8, v8, cache_scales, p, k_end, frontier,
                                cache.capacity_mask, kvh);
        } else {
            __nv_bfloat16* nk = stage_k(c_index & 1);
            dmtp_load_chunk(nk, nk + kChunk * kSmemStride, k_block, v_block, k_cache, v_cache, p,
                            k_end, frontier, cache.capacity_mask, kvh);
        }
    };
    load(0);
    for (int ch = 0; ch < nchunks; ++ch) {
        if (ch + 1 < nchunks) {
            load(ch + 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        const __nv_bfloat16* sk = stage_k(kFp8 ? 0 : (ch & 1));
        const __nv_bfloat16* sv = sk + kChunk * kSmemStride;
        const float* sc         = nullptr;
        if constexpr (kFp8) {
            dmtp_convert_chunk_fp8(smem, smem + kChunk * kSmemStride, raw_stage(ch & 1), k_block,
                                   v_block, k_begin + ch * kChunk, k_end, frontier, kvh);
            sc = reinterpret_cast<const float*>(raw_stage(ch & 1) + 2 * kRawKv);
            __syncthreads();
        }

        float s[2][4] = {};
#pragma unroll
        for (int ks = 0; ks < kDmtpHeadDim / 16; ks += 2) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                unsigned b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3,
                            smem_addr(sk + (nt * 8 + (lane & 7)) * kSmemStride + ks * 16 +
                                      (lane >> 3) * 8));
                mma_bf16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], qa[ks][0], qa[ks][1], qa[ks][2],
                         qa[ks][3], b0, b1);
                mma_bf16(s[nt][0], s[nt][1], s[nt][2], s[nt][3], qa[ks + 1][0], qa[ks + 1][1],
                         qa[ks + 1][2], qa[ks + 1][3], b2, b3);
            }
        }

        const std::int32_t p0 = k_begin + ch * kChunk;
        float mx[2]           = {-INFINITY, -INFINITY};
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const std::int32_t p = p0 + nt * 8 + 2 * c + e;
                const bool ok        = p < k_end;
                const bool ctx       = p < frontier;
                float k_scale        = kScaleLog2e;
                if constexpr (kFp8) {
                    if (ctx) k_scale *= sc[(nt * 8 + 2 * c + e) * 4 + kvh];
                }
                s[nt][e]     = ok && (!ctx || p >= vis0) ? s[nt][e] * k_scale : -INFINITY;
                s[nt][2 + e] = ok && (!ctx || p >= vis1) ? s[nt][2 + e] * k_scale : -INFINITY;
                mx[0]        = fmaxf(mx[0], s[nt][e]);
                mx[1]        = fmaxf(mx[1], s[nt][2 + e]);
            }
        }
        float alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(kFullWarpMask, mx[r], 1));
            mx[r] = fmaxf(mx[r], __shfl_xor_sync(kFullWarpMask, mx[r], 2));
            const float m_new = fmaxf(m_run[r], mx[r]);
            const float m_use = m_new == -INFINITY ? 0.0f : m_new;
            alpha[r] = (m_run[r] == -INFINITY) ? 0.0f : dmtp_exp2_approx(m_run[r] - m_use);
            float sum = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float& v = s[nt][2 * r + e];
                    v        = (v == -INFINITY) ? 0.0f : dmtp_exp2_approx(v - m_use);
                    sum += v;
                }
            }
            sum += __shfl_xor_sync(kFullWarpMask, sum, 1);
            sum += __shfl_xor_sync(kFullWarpMask, sum, 2);
            l_run[r] = l_run[r] * alpha[r] + sum;
            m_run[r] = m_new;
        }
#pragma unroll
        for (int n = 0; n < kDmtpHeadDim / 8; ++n) {
            o[n][0] *= alpha[0];
            o[n][1] *= alpha[0];
            o[n][2] *= alpha[1];
            o[n][3] *= alpha[1];
        }
        if constexpr (kFp8) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int key = nt * 8 + 2 * c + e;
                    if (p0 + key < frontier) {
                        const float v_scale = sc[key * 4 + 2 + kvh];
                        s[nt][e] *= v_scale;
                        s[nt][2 + e] *= v_scale;
                    }
                }
            }
        }
        const unsigned a0 = pack_bf16x2(s[0][0], s[0][1]);
        const unsigned a1 = pack_bf16x2(s[0][2], s[0][3]);
        const unsigned a2 = pack_bf16x2(s[1][0], s[1][1]);
        const unsigned a3 = pack_bf16x2(s[1][2], s[1][3]);
#pragma unroll
        for (int np = 0; np < kDmtpHeadDim / 16; ++np) {
            const int key = (lane & 7) + (((lane >> 3) & 1) << 3);
            const int dim = np * 16 + ((lane >> 4) << 3);
            unsigned b0, b1, b2, b3;
            ldmatrix_x4_t(b0, b1, b2, b3, smem_addr(sv + key * kSmemStride + dim));
            mma_bf16(o[2 * np][0], o[2 * np][1], o[2 * np][2], o[2 * np][3], a0, a1, a2, a3, b0,
                     b1);
            mma_bf16(o[2 * np + 1][0], o[2 * np + 1][1], o[2 * np + 1][2], o[2 * np + 1][3], a0, a1,
                     a2, a3, b2, b3);
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int j = j0 + r;
        float* out  = out_ptr(j, g);
#pragma unroll
        for (int n = 0; n < kDmtpHeadDim / 8; ++n) {
            store_vec(out + n * 8 + 2 * c, make_float2(o[n][2 * r], o[n][2 * r + 1]));
        }
        if (c == 0) {
            out[kDmtpHeadDim]     = m_run[r] * kLn2;
            out[kDmtpHeadDim + 1] = l_run[r];
        }
    }
}

__launch_bounds__(kDmtpHeadDim) __global__
    void dmtp_attn_merge_wide_kernel(const float* __restrict__ split_ws_all, std::int32_t splits,
                                     const __nv_bfloat16* __restrict__ qkvg_all,
                                     const std::int32_t* __restrict__ live_rows,
                                     __nv_bfloat16* __restrict__ attn_out_all) {
    __shared__ float weight[kDmtpFullSplits];
    __shared__ int active_splits[kDmtpFullSplits];
    __shared__ int n_active;
    __shared__ float inv_total;
    const int h = static_cast<int>(blockIdx.x);
    const int j = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int t = static_cast<int>(threadIdx.x);

    const std::int64_t m = static_cast<std::int64_t>(b) * kDmtpBlock + j;
    if (live_rows && live_rows[b] == 0) {
        attn_out_all[(m * kDmtpQHeads + h) * kDmtpHeadDim + t] = __float2bfloat16(0.0f);
        return;
    }

    const std::int64_t ws_row_stride =
        static_cast<std::int64_t>(kDmtpBlock) * kDmtpQHeads * splits * kDmtpSplitStride;
    const float* base = split_ws_all + static_cast<std::int64_t>(b) * ws_row_stride +
                        (static_cast<std::int64_t>(j) * kDmtpQHeads + h) * splits *
                            kDmtpSplitStride;
    if (t < 32) {
        float m_max = -INFINITY;
        for (int s = t; s < splits; s += 32) {
            const float* p = base + static_cast<std::int64_t>(s) * kDmtpSplitStride;
            if (p[kDmtpHeadDim + 1] > 0.0f) m_max = fmaxf(m_max, p[kDmtpHeadDim]);
        }
        m_max         = warp_max(m_max);
        float l_tot   = 0.0f;
        int live_base = 0;
        for (int s0 = 0; s0 < splits; s0 += 32) {
            const int s = s0 + t;
            float ls    = 0.0f;
            float w     = 0.0f;
            if (s < splits) {
                const float* p = base + static_cast<std::int64_t>(s) * kDmtpSplitStride;
                ls             = p[kDmtpHeadDim + 1];
                if (ls > 0.0f) {
                    w     = __expf(p[kDmtpHeadDim] - m_max);
                    l_tot = fmaf(ls, w, l_tot);
                }
            }
            const bool live     = w != 0.0f;
            const unsigned mask = __ballot_sync(kFullWarpMask, live);
            if (live) {
                const int pos      = live_base + __popc(mask & ((1u << t) - 1u));
                active_splits[pos] = s;
                weight[pos]        = w;
            }
            live_base += __popc(mask);
        }
        l_tot = warp_sum(l_tot);
        if (t == 0) {
            n_active  = live_base;
            inv_total = l_tot > 0.0f ? (1.0f / l_tot) : 0.0f;
        }
    }
    __syncthreads();
    float acc    = 0.0f;
    const int na = n_active;
    for (int i = 0; i < na; ++i) {
        acc = fmaf(base[static_cast<std::int64_t>(active_splits[i]) * kDmtpSplitStride + t],
                   weight[i], acc);
    }
    const float a    = bf16_round(acc * inv_total);
    const float gate = __bfloat162float(
        qkvg_all[m * kDmtpQkvgRows + kDmtpQDim + h * kDmtpHeadDim + t]);
    attn_out_all[(m * kDmtpQHeads + h) * kDmtpHeadDim + t] =
        __float2bfloat16(a * (1.0f / (1.0f + __expf(-gate))));
}

// Reference FP32 CUDA-core split kernel (supports both BF16 and FP8 caches)
__device__ __forceinline__ void warp_sum8(const float* v, float* out, int lane) {
    const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0, b2 = (lane & 4) != 0;
    float w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float send = b4 ? v[i] : v[i + 4];
        const float keep = b4 ? v[i + 4] : v[i];
        w[i]             = keep + __shfl_xor_sync(kFullWarpMask, send, 16);
    }
    float x[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float send = b3 ? w[i] : w[i + 2];
        const float keep = b3 ? w[i + 2] : w[i];
        x[i]             = keep + __shfl_xor_sync(kFullWarpMask, send, 8);
    }
    float y = (b2 ? x[1] : x[0]) + __shfl_xor_sync(kFullWarpMask, b2 ? x[0] : x[1], 4);
    y += __shfl_xor_sync(kFullWarpMask, y, 2);
    y += __shfl_xor_sync(kFullWarpMask, y, 1);
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const int src = ((h >> 2) & 1) * 16 + ((h >> 1) & 1) * 8 + (h & 1) * 4;
        out[h]        = __shfl_sync(kFullWarpMask, y, src);
    }
}

__launch_bounds__(256) __global__
    void dmtp_attn_ref_split_kernel(const __nv_bfloat16* __restrict__ q_all,
                                    const __nv_bfloat16* __restrict__ k_block_all,
                                    const __nv_bfloat16* __restrict__ v_block_all,
                                    DmtpCacheLayerView cache,
                                    const std::int32_t* __restrict__ frontiers,
                                    const std::int32_t* __restrict__ live_rows,
                                    std::int32_t lookback, std::int32_t splits,
                                    float* __restrict__ split_ws_all) {
    constexpr int kHeads = kGroupHeads;
    const int split      = static_cast<int>(blockIdx.x);
    const int kvh        = static_cast<int>(blockIdx.y);
    const int b          = static_cast<int>(blockIdx.z);
    const int j          = static_cast<int>(threadIdx.x) >> 5;
    const int lane       = static_cast<int>(threadIdx.x) & 31;

    const std::int64_t ws_row_stride =
        static_cast<std::int64_t>(kDmtpBlock) * kDmtpQHeads * splits * kDmtpSplitStride;
    float* split_ws = split_ws_all + static_cast<std::int64_t>(b) * ws_row_stride;
    auto out_ptr    = [&](int h) {
        return split_ws +
               ((static_cast<std::int64_t>(j) * kDmtpQHeads + kvh * kHeads + h) * splits + split) *
                   kDmtpSplitStride;
    };

    const std::int64_t state_off = cache.state_offsets[b];
    if ((live_rows && live_rows[b] == 0) || state_off < 0) {
        if (lane == 0) {
#pragma unroll
            for (int h = 0; h < kHeads; ++h) {
                out_ptr(h)[kDmtpHeadDim]     = -INFINITY;
                out_ptr(h)[kDmtpHeadDim + 1] = 0.0f;
            }
        }
        return;
    }

    const std::int32_t frontier = frontiers[b];
    const std::int32_t lo_all   = lookback < 0 ? 0 : max(0, frontier - lookback);
    const std::int32_t hi_all   = frontier + kDmtpBlock - 1;
    const std::int32_t per      = (hi_all - lo_all + splits) / splits;
    const std::int32_t k_begin  = lo_all + split * per;
    const std::int32_t k_end    = min(hi_all + 1, k_begin + per);
    if (k_begin >= k_end) {
        if (lane == 0) {
#pragma unroll
            for (int h = 0; h < kHeads; ++h) {
                out_ptr(h)[kDmtpHeadDim]     = -INFINITY;
                out_ptr(h)[kDmtpHeadDim + 1] = 0.0f;
            }
        }
        return;
    }

    const __nv_bfloat16* q       = q_all + static_cast<std::int64_t>(b) * kDmtpBlock * kDmtpQDim;
    const __nv_bfloat16* k_block = k_block_all + static_cast<std::int64_t>(b) * kDmtpBlock * kDmtpKvDim;
    const __nv_bfloat16* v_block = v_block_all + static_cast<std::int64_t>(b) * kDmtpBlock * kDmtpKvDim;
    const std::byte* seq_base    = cache.base + state_off;
    const std::byte* k_base      = seq_base + cache.k_field_offset;
    const std::byte* v_base      = seq_base + cache.v_field_offset;
    const float* scales          = cache.is_fp8
                                       ? reinterpret_cast<const float*>(seq_base + cache.scales_field_offset)
                                       : nullptr;

    const std::int32_t my_lo = lookback < 0 ? 0 : max(0, frontier + j - lookback);
    constexpr float kScale   = 0.0625f;
    float qr[kHeads][8];
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
        load8(q + (static_cast<std::int64_t>(j) * kDmtpQHeads + kvh * kHeads + h) * kDmtpHeadDim +
                  lane * 8,
              qr[h]);
#pragma unroll
        for (int i = 0; i < 8; ++i) qr[h][i] *= kScale;
    }
    float o[kHeads][8] = {};
    float m[kHeads], l[kHeads];
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
        m[h] = -INFINITY;
        l[h] = 0.0f;
    }

    __shared__ float s_k[kRefTileKeys][kDmtpHeadDim];
    __shared__ float s_v[kRefTileKeys][kDmtpHeadDim];
    for (std::int32_t p0 = k_begin; p0 < k_end; p0 += kRefTileKeys) {
        const int count = min(kRefTileKeys, k_end - p0);
        for (int i = static_cast<int>(threadIdx.x); i < count * kDmtpHeadDim; i += 256) {
            const int key        = i / kDmtpHeadDim;
            const int dim        = i % kDmtpHeadDim;
            const std::int32_t p = p0 + key;
            if (p < frontier) {
                const std::int64_t slot = p & cache.capacity_mask;
                const std::int64_t off  = slot * kDmtpKvDim + kvh * kDmtpHeadDim + dim;
                if (cache.is_fp8) {
                    const float ks = scales[slot * 4 + kvh];
                    const float vs = scales[slot * 4 + 2 + kvh];
                    __nv_fp8_e4m3 kb, vb;
                    kb.__x        = reinterpret_cast<const unsigned char*>(k_base)[off];
                    vb.__x        = reinterpret_cast<const unsigned char*>(v_base)[off];
                    s_k[key][dim] = float(kb) * ks;
                    s_v[key][dim] = float(vb) * vs;
                } else {
                    s_k[key][dim] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(k_base)[off]);
                    s_v[key][dim] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(v_base)[off]);
                }
            } else {
                const std::int64_t off =
                    static_cast<std::int64_t>(p - frontier) * kDmtpKvDim + kvh * kDmtpHeadDim + dim;
                s_k[key][dim] = __bfloat162float(k_block[off]);
                s_v[key][dim] = __bfloat162float(v_block[off]);
            }
        }
        __syncthreads();
        for (int tk = max(0, my_lo - p0); tk < count; ++tk) {
            float part[kHeads];
#pragma unroll
            for (int h = 0; h < kHeads; ++h) {
                float acc = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc = fmaf(qr[h][i], s_k[tk][lane * 8 + i], acc);
                part[h] = acc;
            }
            float dot[kHeads];
            warp_sum8(part, dot, lane);
#pragma unroll
            for (int h = 0; h < kHeads; ++h) {
                const float m_new = fmaxf(m[h], dot[h]);
                const float a     = m[h] == -INFINITY ? 0.0f : __expf(m[h] - m_new);
                const float w     = __expf(dot[h] - m_new);
                l[h]              = fmaf(l[h], a, w);
                m[h]              = m_new;
#pragma unroll
                for (int i = 0; i < 8; ++i) o[h][i] = fmaf(o[h][i], a, w * s_v[tk][lane * 8 + i]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
        float* out = out_ptr(h);
        reinterpret_cast<float4*>(out + lane * 8)[0] =
            make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
        reinterpret_cast<float4*>(out + lane * 8)[1] =
            make_float4(o[h][4], o[h][5], o[h][6], o[h][7]);
        if (lane == 0) {
            out[kDmtpHeadDim]     = m[h];
            out[kDmtpHeadDim + 1] = l[h];
        }
    }
}

// ---------------------------------------------------------------------------
// 8. Scored-row packing, T1 uncommitted penalty delta, and proposal merging

__global__ void dmtp_pack_scored_rows_kernel(const __nv_bfloat16* __restrict__ dmtp_out,
                                             __nv_bfloat16* __restrict__ scored) {
    const int s   = static_cast<int>(blockIdx.x); // 0..5 -> slot s + 1
    const int b   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const std::int64_t src_col = static_cast<std::int64_t>(b) * kDmtpBlock + (s + 1);
    const std::int64_t dst_col = static_cast<std::int64_t>(b) * kDmtpScored + s;
    reinterpret_cast<uint4*>(scored + dst_col * kDmtpHidden)[tid] =
        reinterpret_cast<const uint4*>(dmtp_out + src_col * kDmtpHidden)[tid];
}

__global__ void dmtp_apply_t1_penalty_delta_kernel(const std::int32_t* __restrict__ cand_ids,
                                                   float* __restrict__ scores,
                                                   const std::int32_t* __restrict__ t1_ids,
                                                   const SamplingConfig* __restrict__ configs,
                                                   const std::int32_t* __restrict__ live_rows,
                                                   std::int32_t batch) {
    const int c    = static_cast<int>(threadIdx.x);
    const int step = static_cast<int>(blockIdx.x);
    const int b    = static_cast<int>(blockIdx.y);
    if (b >= batch || c >= kCandidates || (live_rows && live_rows[b] == 0)) return;
    const SamplingConfig cfg = configs[b];
    if (cfg.presence_penalty == 0.0f && cfg.frequency_penalty == 0.0f) return;
    const std::int64_t idx =
        (static_cast<std::int64_t>(b) * kDmtpScored + step) * kCandidates + c;
    const std::int32_t cid = cand_ids[idx];
    if (cid != t1_ids[b] || cid == INT_MAX) return;
    float s = scores[idx];
    if (!isfinite(s)) return;
    if (cfg.presence_penalty != 0.0f) {
        const int committed = cfg.token_counts ? cfg.token_counts[cid] : 0;
        if (committed == 0) s -= cfg.presence_penalty;
    }
    if (cfg.frequency_penalty != 0.0f) s -= cfg.frequency_penalty;
    scores[idx] = s;
}

__global__ void dmtp_merge_proposals_kernel(const std::int32_t* __restrict__ drafts_tail,
                                            const std::int32_t* __restrict__ cand_ids_tail,
                                            const float* __restrict__ proposal_q_tail,
                                            const float* __restrict__ confidences_tail,
                                            std::int32_t draft_stride,
                                            std::int32_t* __restrict__ drafts,
                                            std::int32_t* __restrict__ candidate_ids,
                                            float* __restrict__ proposal_q,
                                            float* __restrict__ confidences) {
    const int step = static_cast<int>(blockIdx.x); // 0..5 -> slot step + 1
    if (step + 1 >= draft_stride) return;
    const int b    = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const std::int64_t src_slot = static_cast<std::int64_t>(b) * kDmtpScored + step;
    const std::int64_t dst_slot = static_cast<std::int64_t>(b) * draft_stride + (step + 1);
    if (lane < kCandidates) {
        candidate_ids[dst_slot * kCandidates + lane] =
            cand_ids_tail[src_slot * kCandidates + lane];
        proposal_q[dst_slot * kCandidates + lane] = proposal_q_tail[src_slot * kCandidates + lane];
    }
    if (lane == 0) {
        drafts[dst_slot]      = drafts_tail[src_slot];
        confidences[dst_slot] = confidences_tail[src_slot];
    }
}

} // namespace

void bf16_to_fp8_row_quantize(const Tensor& src_bf16, void* fp8_codes, void* bf16_scales,
                              CudaExecutionView execution) {
    if (src_bf16.dtype != DType::BF16 || !src_bf16.is_contiguous())
        throw std::invalid_argument("bf16_to_fp8_row_quantize requires contiguous BF16 input");
    const std::int32_t K = src_bf16.ne[0];
    const std::int32_t N = src_bf16.ne[1];
    if (K <= 0 || N <= 0) return;
    bf16_to_fp8_row_quantize_kernel<<<dim3(static_cast<unsigned>(N)), 256, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(src_bf16.data), K,
        static_cast<unsigned char*>(fp8_codes), static_cast<__nv_bfloat16*>(bf16_scales));
    CUDA_CHECK(cudaGetLastError());
}

void bf16_to_q8_g32_fp16_quantize(const Tensor& src_bf16, void* q8_codes, void* fp16_scales,
                                  CudaExecutionView execution) {
    if (src_bf16.dtype != DType::BF16 || !src_bf16.is_contiguous())
        throw std::invalid_argument("bf16_to_q8_g32_fp16_quantize requires contiguous BF16 input");
    const std::int32_t K = src_bf16.ne[0];
    const std::int32_t N = src_bf16.ne[1];
    if (K <= 0 || (K % 32) != 0 || N <= 0)
        throw std::invalid_argument("bf16_to_q8_g32_fp16_quantize requires positive K % 32 == 0");
    bf16_to_q8_g32_fp16_quantize_kernel<<<dim3(static_cast<unsigned>(N)), 256, 0,
                                          execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(src_bf16.data), K, static_cast<std::int8_t*>(q8_codes),
        static_cast<__half*>(fp16_scales));
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_ctx_kv_write(const Tensor& kv_raw, const Tensor& k_norm, const Tensor& positions,
                       const Tensor& valid_columns, const DmtpCacheLayerView& cache,
                       CudaExecutionView execution) {
    const std::int32_t T = kv_raw.ne[1];
    const std::int32_t B = kv_raw.ne[2];
    if (T <= 0 || B <= 0) return;
    dmtp_ctx_kv_write_kernel<<<dim3(static_cast<unsigned>(T), 2 * kDmtpKvHeads,
                                    static_cast<unsigned>(B)),
                               128, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(kv_raw.data),
        static_cast<const __nv_bfloat16*>(k_norm.data),
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(valid_columns.data), T, cache);
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_ctx_kv_write_ragged(const Tensor& kv_raw, const Tensor& k_norm, const Tensor& positions,
                              const Tensor& cu_seqlens, const Tensor& token_to_seq,
                              const DmtpCacheLayerView& cache, CudaExecutionView execution) {
    const std::int32_t total = kv_raw.ne[1];
    if (total <= 0) return;
    dmtp_ctx_kv_write_ragged_kernel<<<dim3(static_cast<unsigned>(total), 2 * kDmtpKvHeads), 128, 0,
                                      execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(kv_raw.data),
        static_cast<const __nv_bfloat16*>(k_norm.data),
        static_cast<const std::int32_t*>(positions.data),
        static_cast<const std::int32_t*>(cu_seqlens.data),
        static_cast<const std::int32_t*>(token_to_seq.data), cache);
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_t1_select(const Tensor& scores_top16, const Tensor& ids_top16,
                    const SamplingConfig* configs, const Tensor& frontiers,
                    const Tensor& live_rows, const float* early_exit_tau_dev, Tensor& drafts_out,
                    Tensor& candidate_ids_out, Tensor& proposal_q_out, Tensor& confidences_out,
                    Tensor& t1_ids_out, Tensor& t1_frontiers_out, Tensor& tail_ran_out,
                    CudaExecutionView execution,
#if CUDART_VERSION >= 12040
                    cudaGraphConditionalHandle cond_handle
#else
                    std::uint64_t cond_handle
#endif
) {
    const std::int32_t batch        = scores_top16.ne[1];
    const std::int32_t draft_stride = drafts_out.ne[0];
    if (batch < 1 || batch > 32)
        throw std::invalid_argument("dmtp_t1_select supports batch size 1..32");
    dmtp_t1_select_kernel<<<1, static_cast<unsigned>(batch * 32), 0, execution.stream()>>>(
        static_cast<const float*>(scores_top16.data),
        static_cast<const std::int32_t*>(ids_top16.data), configs,
        static_cast<const std::int32_t*>(frontiers.data),
        live_rows.data ? static_cast<const std::int32_t*>(live_rows.data) : nullptr,
        early_exit_tau_dev, batch, draft_stride, static_cast<std::int32_t*>(drafts_out.data),
        static_cast<std::int32_t*>(candidate_ids_out.data), static_cast<float*>(proposal_q_out.data),
        static_cast<float*>(confidences_out.data), static_cast<std::int32_t*>(t1_ids_out.data),
        static_cast<std::int32_t*>(t1_frontiers_out.data),
        static_cast<std::int32_t*>(tail_ran_out.data), cond_handle);
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_embed_block(const void* embed_table_bf16, const Tensor& anchors, const Tensor& t1_ids,
                      const Tensor& cond_delta, Tensor& residual_bf16,
                      CudaExecutionView execution) {
    const std::int32_t batch = anchors.ne[0];
    dmtp_embed_block_kernel<<<dim3(kDmtpBlock, static_cast<unsigned>(batch)), 256, 0,
                              execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(embed_table_bf16),
        static_cast<const std::int32_t*>(anchors.data),
        static_cast<const std::int32_t*>(t1_ids.data),
        static_cast<const __nv_bfloat16*>(cond_delta.data),
        static_cast<__nv_bfloat16*>(residual_bf16.data));
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_build_block_ids(const Tensor& anchors, const Tensor& t1_ids, Tensor& block_ids,
                          CudaExecutionView execution) {
    const std::int32_t batch = anchors.ne[0];
    const int total          = batch * kDmtpBlock;
    dmtp_build_block_ids_kernel<<<static_cast<unsigned>((total + 63) / 64), 64, 0,
                                  execution.stream()>>>(
        static_cast<const std::int32_t*>(anchors.data),
        static_cast<const std::int32_t*>(t1_ids.data),
        static_cast<std::int32_t*>(block_ids.data), batch);
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_broadcast_block_residual(const Tensor& block_emb, const Tensor& cond_delta,
                                   Tensor& residual_bf16, CudaExecutionView execution) {
    const std::int32_t batch = cond_delta.ne[1];
    dmtp_broadcast_block_residual_kernel<<<dim3(kDmtpBlock, static_cast<unsigned>(batch)), 256, 0,
                                           execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(block_emb.data),
        static_cast<const __nv_bfloat16*>(cond_delta.data),
        static_cast<__nv_bfloat16*>(residual_bf16.data));
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_conv_prepare(const Tensor& x, const Tensor& proj_out, const Tensor& base_kernel,
                       Tensor& prepared, CudaExecutionView execution) {
    const std::int32_t batch = x.ne[2];
    dmtp_conv_prepare_kernel<<<dim3(kDmtpBlock, static_cast<unsigned>(batch)), 256, 0,
                               execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const __nv_bfloat16*>(proj_out.data),
        static_cast<const __nv_bfloat16*>(base_kernel.data),
        static_cast<__nv_bfloat16*>(prepared.data));
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_conv_finish_combine(const Tensor& sub_out, const Tensor& proj_out,
                              const Tensor& base_kernel, const Tensor& injection_f32, float clip,
                              Tensor& residual_bf16, CudaExecutionView execution) {
    const std::int32_t batch = sub_out.ne[2];
    dmtp_conv_finish_combine_kernel<<<dim3(kDmtpBlock, static_cast<unsigned>(batch)), 256, 0,
                                      execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(sub_out.data),
        static_cast<const __nv_bfloat16*>(proj_out.data),
        static_cast<const __nv_bfloat16*>(base_kernel.data),
        static_cast<const float*>(injection_f32.data), clip,
        static_cast<__nv_bfloat16*>(residual_bf16.data));
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_qk_norm_rope(const Tensor& qkvg, const Tensor& q_norm, const Tensor& k_norm,
                       const Tensor& frontiers, Tensor& q_out, Tensor& k_out, Tensor& v_out,
                       CudaExecutionView execution) {
    const std::int32_t batch = qkvg.ne[2];
    dmtp_qk_norm_rope_kernel<<<dim3(kDmtpBlock, kDmtpQHeads + 2 * kDmtpKvHeads,
                                    static_cast<unsigned>(batch)),
                               128, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(qkvg.data),
        static_cast<const __nv_bfloat16*>(q_norm.data),
        static_cast<const __nv_bfloat16*>(k_norm.data),
        static_cast<const std::int32_t*>(frontiers.data),
        static_cast<__nv_bfloat16*>(q_out.data), static_cast<__nv_bfloat16*>(k_out.data),
        static_cast<__nv_bfloat16*>(v_out.data));
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_attention(const Tensor& q, const Tensor& k_block, const Tensor& v_block,
                    const DmtpCacheLayerView& cache, const Tensor& frontiers,
                    const Tensor& live_rows, std::int32_t lookback, std::int32_t splits,
                    const Tensor& qkvg, Tensor& attn_out, Tensor& split_ws,
                    CudaExecutionView execution) {
    const std::int32_t batch = q.ne[2];
    if (splits < 1 || splits > kDmtpFullSplits)
        throw std::invalid_argument("dmtp_attention: invalid split count");
    const dim3 grid(static_cast<unsigned>(splits), kDmtpKvHeads, static_cast<unsigned>(batch));
    const auto* live_ptr =
        live_rows.data ? static_cast<const std::int32_t*>(live_rows.data) : nullptr;
    if (cache.is_fp8) {
        dmtp_attn_mma_kernel<true><<<grid, kMmaThreads, 0, execution.stream()>>>(
            static_cast<const __nv_bfloat16*>(q.data),
            static_cast<const __nv_bfloat16*>(k_block.data),
            static_cast<const __nv_bfloat16*>(v_block.data), cache,
            static_cast<const std::int32_t*>(frontiers.data), live_ptr, lookback, splits,
            static_cast<float*>(split_ws.data));
    } else {
        dmtp_attn_mma_kernel<false><<<grid, kMmaThreads, 0, execution.stream()>>>(
            static_cast<const __nv_bfloat16*>(q.data),
            static_cast<const __nv_bfloat16*>(k_block.data),
            static_cast<const __nv_bfloat16*>(v_block.data), cache,
            static_cast<const std::int32_t*>(frontiers.data), live_ptr, lookback, splits,
            static_cast<float*>(split_ws.data));
    }
    CUDA_CHECK(cudaGetLastError());
    dmtp_attn_merge_wide_kernel<<<dim3(kDmtpQHeads, kDmtpBlock, static_cast<unsigned>(batch)),
                                  kDmtpHeadDim, 0, execution.stream()>>>(
        static_cast<const float*>(split_ws.data), splits,
        static_cast<const __nv_bfloat16*>(qkvg.data), live_ptr,
        static_cast<__nv_bfloat16*>(attn_out.data));
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_attention_reference(const Tensor& q, const Tensor& k_block, const Tensor& v_block,
                              const DmtpCacheLayerView& cache, const Tensor& frontiers,
                              const Tensor& live_rows, std::int32_t lookback, std::int32_t splits,
                              const Tensor& qkvg, Tensor& attn_out, Tensor& split_ws,
                              CudaExecutionView execution) {
    const std::int32_t batch = q.ne[2];
    const dim3 grid(static_cast<unsigned>(splits), kDmtpKvHeads, static_cast<unsigned>(batch));
    const auto* live_ptr =
        live_rows.data ? static_cast<const std::int32_t*>(live_rows.data) : nullptr;
    dmtp_attn_ref_split_kernel<<<grid, 256, 0, execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(k_block.data),
        static_cast<const __nv_bfloat16*>(v_block.data), cache,
        static_cast<const std::int32_t*>(frontiers.data), live_ptr, lookback, splits,
        static_cast<float*>(split_ws.data));
    CUDA_CHECK(cudaGetLastError());
    dmtp_attn_merge_wide_kernel<<<dim3(kDmtpQHeads, kDmtpBlock, static_cast<unsigned>(batch)),
                                  kDmtpHeadDim, 0, execution.stream()>>>(
        static_cast<const float*>(split_ws.data), splits,
        static_cast<const __nv_bfloat16*>(qkvg.data), live_ptr,
        static_cast<__nv_bfloat16*>(attn_out.data));
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_pack_scored_rows(const Tensor& dmtp_out, Tensor& scored, CudaExecutionView execution) {
    const std::int32_t batch = dmtp_out.ne[2];
    dmtp_pack_scored_rows_kernel<<<dim3(kDmtpScored, static_cast<unsigned>(batch)), 256, 0,
                                   execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(dmtp_out.data),
        static_cast<__nv_bfloat16*>(scored.data));
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_apply_t1_penalty_delta(const Tensor& cand_ids_tail, Tensor& scores_tail,
                                 const Tensor& t1_ids, const SamplingConfig* configs,
                                 const Tensor& live_rows, CudaExecutionView execution) {
    const std::int32_t batch = cand_ids_tail.ne[2];
    dmtp_apply_t1_penalty_delta_kernel<<<dim3(kDmtpScored, static_cast<unsigned>(batch)), 32, 0,
                                         execution.stream()>>>(
        static_cast<const std::int32_t*>(cand_ids_tail.data),
        static_cast<float*>(scores_tail.data), static_cast<const std::int32_t*>(t1_ids.data),
        configs, live_rows.data ? static_cast<const std::int32_t*>(live_rows.data) : nullptr,
        batch);
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_merge_proposals(const Tensor& drafts_tail, const Tensor& cand_ids_tail,
                          const Tensor& proposal_q_tail, const Tensor& confidences_tail,
                          Tensor& drafts, Tensor& candidate_ids, Tensor& proposal_q,
                          Tensor& confidences, CudaExecutionView execution) {
    const std::int32_t batch        = drafts_tail.ne[1];
    const std::int32_t draft_stride = drafts.ne[0];
    dmtp_merge_proposals_kernel<<<dim3(kDmtpScored, static_cast<unsigned>(batch)), 32, 0,
                                  execution.stream()>>>(
        static_cast<const std::int32_t*>(drafts_tail.data),
        static_cast<const std::int32_t*>(cand_ids_tail.data),
        static_cast<const float*>(proposal_q_tail.data),
        static_cast<const float*>(confidences_tail.data), draft_stride,
        static_cast<std::int32_t*>(drafts.data), static_cast<std::int32_t*>(candidate_ids.data),
        static_cast<float*>(proposal_q.data), static_cast<float*>(confidences.data));
    CUDA_CHECK(cudaGetLastError());
}

namespace {

__global__ void dmtp_gather_fp8_rows_kernel(const std::uint8_t* __restrict__ src_codes,
                                            const std::uint16_t* __restrict__ src_scales,
                                            std::int32_t k,
                                            const std::int32_t* __restrict__ row_ids,
                                            std::int32_t dst_rows,
                                            std::uint8_t* __restrict__ dst_codes,
                                            std::uint16_t* __restrict__ dst_scales) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int vecs = k / 16;
    for (int out_row = static_cast<int>(blockIdx.x); out_row < dst_rows;
         out_row += static_cast<int>(gridDim.x)) {
        const std::int32_t src_row = row_ids[out_row];
        const auto* src_v = reinterpret_cast<const uint4*>(
            src_codes + static_cast<std::size_t>(src_row) * static_cast<std::size_t>(k));
        auto* dst_v = reinterpret_cast<uint4*>(
            dst_codes + static_cast<std::size_t>(out_row) * static_cast<std::size_t>(k));
        for (int v = tid; v < vecs; v += static_cast<int>(blockDim.x)) dst_v[v] = src_v[v];
        if (tid == 0) dst_scales[out_row] = src_scales[src_row];
    }
}

using DmtpSuppMergeSort = cub::WarpMergeSort<std::uint64_t, 1, 32>;

__global__ void dmtp_merge_supplement_fp8_kernel(
    const __nv_bfloat16* __restrict__ hidden, const std::uint8_t* __restrict__ full_codes,
    const __nv_bfloat16* __restrict__ full_scales, const std::int32_t* __restrict__ supp_ids,
    const std::int32_t* __restrict__ supp_counts, const std::int32_t* __restrict__ live_rows,
    const SamplingConfig* __restrict__ configs, std::int32_t steps_per_row,
    std::int32_t* __restrict__ cand_ids, float* __restrict__ cand_scores) {
    const int col = static_cast<int>(blockIdx.x);
    const int b   = col / steps_per_row;
    if (live_rows && !live_rows[b]) return;
    int count = supp_counts[b];
    if (count <= 0) return;
    if (count > kDmtpMaxSupplement) count = kDmtpMaxSupplement;

    __shared__ __align__(16) __nv_bfloat16 s_x[kDmtpHidden];
    __shared__ __align__(16) std::uint64_t s_supp_keys[kDmtpMaxSupplement];
    __shared__ typename DmtpSuppMergeSort::TempStorage s_sort;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Load hidden[:, col] (2048 BF16 = 4096 bytes = 256 x uint4) into shared memory.
    if (tid < kDmtpHidden / 8) {
        reinterpret_cast<uint4*>(s_x)[tid] = reinterpret_cast<const uint4*>(
            hidden + static_cast<std::size_t>(col) * kDmtpHidden)[tid];
    }
    __syncthreads();

    const std::int32_t* row_supp = supp_ids + static_cast<std::size_t>(b) * kDmtpMaxSupplement;
    constexpr int kWarps         = 16; // 512 threads

    for (int idx = warp; idx < count; idx += kWarps) {
        const std::int32_t tok = row_supp[idx];
        const std::uint8_t* w_row =
            full_codes + static_cast<std::size_t>(tok) * static_cast<std::size_t>(kDmtpHidden);
        float acc = 0.0f;
        // 2048 elements across 32 lanes = 64 elements/lane = 4 x 16B FP8 chunks.
#pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int base = (chunk * 32 + lane) * 16;
            const uint4 wv = *reinterpret_cast<const uint4*>(w_row + base);
            const uint4 x0 = *reinterpret_cast<const uint4*>(s_x + base);
            const uint4 x1 = *reinterpret_cast<const uint4*>(s_x + base + 8);
            const std::uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
            const std::uint32_t xwords[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const std::uint32_t w32 = wwords[u];
                const unsigned b0       = common::fp8_e4m3x2_to_bf16x2_bits(w32 & 0xffffu);
                const unsigned b1       = common::fp8_e4m3x2_to_bf16x2_bits(w32 >> 16);
                const __nv_bfloat162 wf0 = *reinterpret_cast<const __nv_bfloat162*>(&b0);
                const __nv_bfloat162 wf1 = *reinterpret_cast<const __nv_bfloat162*>(&b1);
                const __nv_bfloat162 xf0 =
                    *reinterpret_cast<const __nv_bfloat162*>(&xwords[2 * u]);
                const __nv_bfloat162 xf1 =
                    *reinterpret_cast<const __nv_bfloat162*>(&xwords[2 * u + 1]);
                const float2 wf0f = __bfloat1622float2(wf0);
                const float2 wf1f = __bfloat1622float2(wf1);
                const float2 xf0f = __bfloat1622float2(xf0);
                const float2 xf1f = __bfloat1622float2(xf1);
                acc = fmaf(wf0f.x, xf0f.x, acc);
                acc = fmaf(wf0f.y, xf0f.y, acc);
                acc = fmaf(wf1f.x, xf1f.x, acc);
                acc = fmaf(wf1f.y, xf1f.y, acc);
            }
        }
        acc = common::warp_reduce_sum(acc);
        if (lane == 0) {
            float score = acc * __bfloat162float(full_scales[tok]);
            if (configs != nullptr) {
                const auto& cfg = configs[b];
                if (cfg.token_counts != nullptr && tok >= 0) {
                    const int tc = cfg.token_counts[tok];
                    if (tc > 0) {
                        score -= cfg.presence_penalty;
                        score -= cfg.frequency_penalty * static_cast<float>(tc);
                    }
                }
            }
            s_supp_keys[idx] = common::score_id_order_key(score, tok);
        }
    }
    __syncthreads();

    if (warp == 0) {
        const std::size_t out_off = static_cast<std::size_t>(col) * kCandidates;
        std::uint64_t key[1]      = {0};
        if (lane < kCandidates) {
            key[0] = common::score_id_order_key(cand_scores[out_off + lane],
                                                cand_ids[out_off + lane]);
        }
        for (int base = 0; base < count; base += kCandidates) {
            if (lane >= kCandidates) {
                const int idx = base + (lane - kCandidates);
                key[0]        = idx < count ? s_supp_keys[idx] : 0ull;
            }
            DmtpSuppMergeSort(s_sort).Sort(key, common::ScoreIdOrderGreater{});
        }
        if (lane < kCandidates) {
            cand_scores[out_off + lane] = common::score_from_order_key(key[0]);
            cand_ids[out_off + lane]    = common::id_from_order_key(key[0]);
        }
    }
}

} // namespace

void dmtp_gather_fp8_rows(const void* src_codes, const void* src_scales, std::int32_t k,
                          const Tensor& row_ids, void* dst_codes, void* dst_scales,
                          CudaExecutionView execution) {
    const std::int32_t n = row_ids.ne[0];
    if (n <= 0) return;
    if ((k & 15) != 0) throw std::invalid_argument("dmtp_gather_fp8_rows: k must be multiple of 16");
    const unsigned blocks = static_cast<unsigned>(n < 65536 ? n : 65536);
    dmtp_gather_fp8_rows_kernel<<<blocks, 128, 0, execution.stream()>>>(
        static_cast<const std::uint8_t*>(src_codes), static_cast<const std::uint16_t*>(src_scales),
        k, static_cast<const std::int32_t*>(row_ids.data), n, static_cast<std::uint8_t*>(dst_codes),
        static_cast<std::uint16_t*>(dst_scales));
    CUDA_CHECK(cudaGetLastError());
}

void dmtp_merge_supplement_fp8(const Tensor& hidden, const void* full_codes,
                               const void* full_scales, const Tensor& supp_ids,
                               const Tensor& supp_counts, const Tensor& live_rows,
                               const SamplingConfig* configs, std::int32_t steps_per_row,
                               Tensor& candidate_ids, Tensor& candidate_scores,
                               CudaExecutionView execution) {
    const std::int32_t columns = hidden.ne[1];
    if (columns <= 0 || steps_per_row <= 0) return;
    dmtp_merge_supplement_fp8_kernel<<<static_cast<unsigned>(columns), 512, 0,
                                       execution.stream()>>>(
        static_cast<const __nv_bfloat16*>(hidden.data),
        static_cast<const std::uint8_t*>(full_codes),
        static_cast<const __nv_bfloat16*>(full_scales),
        static_cast<const std::int32_t*>(supp_ids.data),
        static_cast<const std::int32_t*>(supp_counts.data),
        live_rows.data ? static_cast<const std::int32_t*>(live_rows.data) : nullptr, configs,
        steps_per_row, static_cast<std::int32_t*>(candidate_ids.data),
        static_cast<float*>(candidate_scores.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
