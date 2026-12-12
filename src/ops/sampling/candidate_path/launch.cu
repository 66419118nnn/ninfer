#include "ops/sampling/candidate_path/launch.h"
#include "core/device.h"
#include "core/platform.h"
#include "ops/common/cuda/pipeline.cuh"
#include <math_constants.h>
#include "ops/common/cuda/reduce.cuh"
#include "ops/reduction/online_softmax.cuh"
#include "ops/sampling/kernels/random.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>

namespace ninfer::ops::candidate_path_detail {
using namespace common;
using sampling_detail::sampling_uniform;

namespace {
constexpr int kCandidates = 16, kRank = kCodebookRank;

template <bool Gathered, int Bytes, Cache Policy>
__device__ __forceinline__ void stage_codebook_words(void* dst, const void* src, int token) {
    if constexpr (Gathered)
        cp_async_zfill<Bytes, Policy>(dst, src, token == INT_MAX ? 0 : Bytes);
    else
        cp_async<Bytes, Policy>(dst, src);
}

struct Bf16Codebook {
    using StagedSuccessors = __nv_bfloat16[kCandidates * kRank];

    const __nv_bfloat16* predecessor;
    const __nv_bfloat16* successor;

    template <bool Gathered>
    __device__ __forceinline__ void stage_successor(StagedSuccessors& staged, int c, int lane,
                                                    int token) const {
        const auto row = std::int64_t(Gathered && token == INT_MAX ? 0 : token) * kRank;
        stage_codebook_words<Gathered, 16, Cache::cg>(&staged[c * kRank + lane * 8],
                                                      successor + row + lane * 8, token);
    }

    __device__ __forceinline__ float load_predecessor(int token, int r) const {
        return __bfloat162float(predecessor[std::int64_t(token) * kRank + r]);
    }

    __device__ __forceinline__ static float load_successor(const StagedSuccessors& staged, int c,
                                                           int r) {
        return __bfloat162float(staged[c * kRank + r]);
    }
};

struct Q8Codebook {
    struct alignas(16) StagedSuccessors {
        std::int8_t codes[kCandidates][kRank];
        __half scales[kCandidates][kCodebookGroups];
    };

    const std::int8_t* predecessor;
    const std::int8_t* successor;
    const __half* predecessor_scales;
    const __half* successor_scales;

    template <bool Gathered>
    __device__ __forceinline__ void stage_successor(StagedSuccessors& staged, int c, int lane,
                                                    int token) const {
        const auto row = std::int64_t(Gathered && token == INT_MAX ? 0 : token);
        if (lane < kRank / 16)
            stage_codebook_words<Gathered, 16, Cache::cg>(
                &staged.codes[c][lane * 16], successor + row * kRank + lane * 16, token);
        // Each lane copies two FP16 scales, including when the base is only 4-byte aligned.
        if (lane < kCodebookGroups / 2)
            stage_codebook_words<Gathered, 4, Cache::ca>(
                &staged.scales[c][lane * 2], successor_scales + row * kCodebookGroups + lane * 2,
                token);
    }

    __device__ __forceinline__ float load_predecessor(int token, int r) const {
        const auto row = std::int64_t(token);
        return float(predecessor[row * kRank + r]) *
               __half2float(predecessor_scales[row * kCodebookGroups + r / kCodebookGroup]);
    }

    __device__ __forceinline__ static float load_successor(const StagedSuccessors& staged, int c,
                                                           int r) {
        return float(staged.codes[c][r]) * __half2float(staged.scales[c][r / kCodebookGroup]);
    }
};

template <class Codebook>
struct DeviceArgs {
    const std::int32_t* ids;
    const float* unary;
    const __nv_bfloat16* hidden;
    const std::int32_t* anchors;
    Codebook codebook;
    const std::int32_t* positions;
    const SamplingConfig* configs;
    std::int32_t* drafts;
    float* q;
    float* confidence;
    int steps;
    int batch;
    const unsigned long long* keys;
    std::int32_t* merged_ids;
    const std::int32_t* live_rows;
};

template <class Codebook>
__device__ void clear_row(const DeviceArgs<Codebook>& a, int batch) {
    const auto first = std::int64_t(batch) * a.steps;
    for (int i = threadIdx.x; i < a.steps * kCandidates; i += blockDim.x) {
        a.q[first * kCandidates + i] = 0.0F;
        if (a.merged_ids) a.merged_ids[first * kCandidates + i] = 0;
        if (i < a.steps) {
            a.drafts[first + i] = 0;
            if (a.confidence) a.confidence[first + i] = 0.0f;
        }
    }
}

template <class Codebook>
struct alignas(16) SelectorShared {
    typename Codebook::StagedSuccessors successors;
    alignas(16) float product[kRank];
    float edge[kCandidates];
    float prob_scratch[kCandidates];
    int chosen_drafts[15];
    int predecessor, base_position;
    SamplingConfig config;
    int ids[kCandidates];
    float unary[kCandidates];
};

// Each local list is descending. Reverse the second half to form a bitonic
// sequence, then merge in five warp exchanges without decoding or narrowing keys.
template <class Codebook>
__device__ unsigned long long merged_key(const DeviceArgs<Codebook>& a, std::int64_t column) {
    const int lane = threadIdx.x & 31;
    const int rank = lane / 16, local = rank ? 31 - lane : lane;
    auto key = a.keys[(std::int64_t(rank) * a.steps * a.batch + column) * 16 + local];
#pragma unroll
    for (int distance = 16; distance; distance /= 2) {
        const auto other = __shfl_xor_sync(kFullWarpMask, key, distance);
        key = (lane & distance) == 0 ? (key > other ? key : other) : (key < other ? key : other);
    }
    return key;
}

template <class Codebook>
__device__ void merge_current(const DeviceArgs<Codebook>& a, std::int64_t column,
                              SelectorShared<Codebook>& shared, bool publish) {
    const int lane = threadIdx.x & 31;
    const auto key = merged_key(a, column);
    if (lane < kCandidates) {
        shared.ids[lane]   = id_from_order_key(key);
        shared.unary[lane] = key ? score_from_order_key(key) : -CUDART_INF_F;
        if (publish) a.merged_ids[column * kCandidates + lane] = shared.ids[lane];
    }
}

__device__ __forceinline__ float apply_round_draft_penalty_delta(float edge, int cid, int step,
                                                                 const int* chosen_drafts,
                                                                 const SamplingConfig& cfg) {
    if (step == 0 || cid == INT_MAX || !isfinite(edge) ||
        (cfg.presence_penalty == 0.0f && cfg.frequency_penalty == 0.0f)) {
        return edge;
    }
    int overlay = 0;
    for (int j = 0; j < step; ++j) {
        if (chosen_drafts[j] == cid) { ++overlay; }
    }
    if (overlay == 0) { return edge; }
    if (cfg.presence_penalty != 0.0f) {
        const int committed = cfg.token_counts ? cfg.token_counts[cid] : 0;
        if (committed == 0) { edge -= cfg.presence_penalty; }
    }
    if (cfg.frequency_penalty != 0.0f) {
        edge -= cfg.frequency_penalty * static_cast<float>(overlay);
    }
    return edge;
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

// The probabilities written here are the same FP32 values consumed by the draw.
__device__ int draw_rank(float edge, const SamplingConfig& cfg, int position, float* q,
                         float* confidence, float* prob_scratch) {
    const int lane          = threadIdx.x & 31;
    const float temperature = cfg.temperature;
    const float maximum     = warp_max(edge);
    if (temperature <= 0.0F) {
        if (confidence) {
            const float weight = isfinite(edge) ? __expf(edge - maximum) : 0.0f;
            const float mass   = warp_sum(weight);
            if (lane == 0) *confidence = 1.0f / mass;
        }
        const unsigned winners =
            __ballot_sync(kFullWarpMask, lane < kCandidates && edge == maximum);
        const int selected = winners == 0 ? 0 : __ffs(winners) - 1;
        if (lane < kCandidates) q[lane] = lane == selected ? 1.0F : 0.0F;
        return selected;
    }
    const float weight =
        lane < kCandidates ? __expf(scaled_score_difference(edge, maximum, temperature)) : 0.0f;
    const float mass = warp_sum(weight);
    if (confidence && lane == 0) *confidence = 1.0f / mass;
    const bool truncate =
        (cfg.top_k > 0 && cfg.top_k < kCandidates) || cfg.min_p > 0.0f || cfg.top_p < 1.0f;
    float probability = 0.0f;
    if (!truncate) {
        probability = weight / mass;
    } else {
        const std::uint64_t raw_key =
            (lane < kCandidates && isfinite(edge)) ? score_id_order_key(edge, lane) : 0ULL;
        const std::uint64_t sorted_key = bitonic_sort16_desc(raw_key, lane);
        const int cap = (cfg.top_k > 0 && cfg.top_k < kCandidates) ? cfg.top_k : kCandidates;
        const float sorted_edge = (lane < kCandidates && sorted_key != 0ULL)
                                      ? score_from_order_key(sorted_key)
                                      : -CUDART_INF_F;
        const float w_sorted =
            (lane < cap && sorted_key != 0ULL)
                ? __expf(scaled_score_difference(sorted_edge, maximum, temperature))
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
        const float sorted_prob = keep ? (kept_w / ssum) : 0.0f;
        if (lane < kCandidates) prob_scratch[lane] = 0.0f;
        __syncwarp();
        if (lane < kCandidates && sorted_key != 0ULL) {
            prob_scratch[id_from_order_key(sorted_key)] = sorted_prob;
        }
        __syncwarp();
        probability = lane < kCandidates ? prob_scratch[lane] : 0.0f;
    }
    if (lane < kCandidates) q[lane] = probability;
    float uniform =
        lane == 0 ? sampling_uniform(cfg.seed, position, kSamplePurposeDFlash2Proposal, 0U) : 0.0F;
    uniform          = __shfl_sync(kFullWarpMask, uniform, 0);
    float cumulative = probability;
#pragma unroll
    for (int offset = 1; offset < kCandidates; offset *= 2) {
        const float previous = __shfl_up_sync(kFullWarpMask, cumulative, offset);
        if (lane >= offset) cumulative += previous;
    }
    const unsigned hits =
        __ballot_sync(kFullWarpMask, lane < kCandidates && probability > 0 && uniform < cumulative);
    const unsigned positive = __ballot_sync(kFullWarpMask, lane < kCandidates && probability > 0);
    return hits ? __ffs(hits) - 1 : 31 - __clz(positive);
}

#if NINFER_TARGET_SPARK
template <bool WaitForPredecessor>
__device__ void score_q8_row(const DeviceArgs<Q8Codebook>& a, std::int64_t column,
                             SelectorShared<Q8Codebook>& shared, const int* ids,
                             const float* unary) {
    const int tid = threadIdx.x, candidate = tid >> 5, lane = tid & 31;
    const auto token = std::int64_t(ids[candidate]);
    // Each warp consumes one successor row directly in registers. Issue these loads
    // before waiting for the predecessor of the current step.
    const auto codes =
        *reinterpret_cast<const uint2*>(a.codebook.successor + token * kRank + lane * 8);
    const float scale =
        __half2float(a.codebook.successor_scales[token * kCodebookGroups + lane / 4]);
    if constexpr (WaitForPredecessor) __syncthreads();
    if (tid < kRank)
        shared.product[tid] = a.codebook.load_predecessor(shared.predecessor, tid) *
                              __bfloat162float(a.hidden[column * kRank + tid]);
    __syncthreads();

    const auto* product = reinterpret_cast<const float4*>(shared.product) + lane * 2;
    const float4 lo = product[0], hi = product[1];
    const float values[]{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    float sum = 0.0f;
#    pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned word = i < 4 ? codes.x : codes.y;
        const auto code     = static_cast<std::int8_t>(word >> (8 * (i & 3)));
        sum                 = fmaf(values[i], float(code) * scale, sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) shared.edge[candidate] = unary[candidate] + sum;
    __syncthreads();
}
#endif

template <bool Gathered, int Warps, bool WaitForPredecessor = true, class Codebook>
__device__ void score_row(const DeviceArgs<Codebook>& a, std::int64_t column,
                          SelectorShared<Codebook>& shared, const int* ids, const float* unary) {
#if NINFER_TARGET_SPARK
    if constexpr (!Gathered && Warps == kCandidates && std::is_same_v<Codebook, Q8Codebook>)
        return score_q8_row<WaitForPredecessor>(a, column, shared, ids, unary);
#endif
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int c = warp; c < kCandidates; c += Warps) {
        int token = lane == 0 ? ids[c] : 0;
        token     = __shfl_sync(kFullWarpMask, token, 0);
        a.codebook.template stage_successor<Gathered>(shared.successors, c, lane, token);
    }
    cp_commit();
    if constexpr (WaitForPredecessor) __syncthreads();
    for (int r = tid; r < kRank; r += Warps * 32)
        shared.product[r] = a.codebook.load_predecessor(shared.predecessor, r) *
                            __bfloat162float(a.hidden[std::int64_t(column) * kRank + r]);
    cp_wait<0>();
    __syncthreads();
#pragma unroll
    for (int c = warp; c < kCandidates; c += Warps) {
        float sum = 0;
#pragma unroll
        for (int r = lane; r < kRank; r += 32)
            sum = fmaf(shared.product[r], Codebook::load_successor(shared.successors, c, r), sum);
        sum = warp_reduce_sum(sum);
        if (lane == 0) shared.edge[c] = unary[c] + sum;
    }
    __syncthreads();
}

template <bool Gathered, int Warps, class Codebook>
__device__ void walk_path(const DeviceArgs<Codebook>& a, SelectorShared<Codebook>& shared,
                          const int* all_ids, const float* all_unary) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, batch = blockIdx.x;
    if (tid == 0) {
        shared.predecessor   = a.anchors[batch];
        shared.base_position = a.positions[batch];
        shared.config        = a.configs[batch];
    }
#pragma unroll 1
    for (int step = 0; step < a.steps; ++step) {
        const auto column = std::int64_t(batch) * a.steps + step;
        const int* ids    = Gathered ? all_ids + step * kCandidates : a.ids + column * kCandidates;
        const float* unary =
            Gathered ? all_unary + step * kCandidates : a.unary + column * kCandidates;
        score_row<Gathered, Warps>(a, column, shared, ids, unary);
        if (warp == 0) {
            const int cid        = lane < kCandidates ? ids[lane] : INT_MAX;
            const float raw_edge = lane < kCandidates ? shared.edge[lane] : -CUDART_INF_F;
            const float edge = apply_round_draft_penalty_delta(raw_edge, cid, step,
                                                               shared.chosen_drafts, shared.config);
            const int selected = draw_rank(edge, shared.config, shared.base_position + step,
                                           a.q + column * kCandidates,
                                           a.confidence ? a.confidence + column : nullptr,
                                           shared.prob_scratch);
            if (lane == 0) {
                shared.predecessor         = ids[selected];
                shared.chosen_drafts[step] = shared.predecessor;
                a.drafts[column]           = shared.predecessor;
            }
            __syncwarp();
        }
    }
}

template <bool Gathered, int Warps, class Codebook>
__global__
__launch_bounds__(Warps * 32,
                  1) void selector_walk_kernel(const __grid_constant__ DeviceArgs<Codebook> a) {
    if (a.live_rows && !a.live_rows[blockIdx.x]) {
        clear_row(a, blockIdx.x);
        return;
    }
    __shared__ SelectorShared<Codebook> shared;
    if constexpr (Gathered) {
        // Merge independent columns before the sequential path walk.
        __shared__ int ids[15 * kCandidates];
        __shared__ float unary[15 * kCandidates];
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        for (int step = warp; step < a.steps; step += Warps) {
            const auto column = std::int64_t(blockIdx.x) * a.steps + step;
            const auto key    = merged_key(a, column);
            if (lane < kCandidates) {
                ids[step * kCandidates + lane]   = id_from_order_key(key);
                unary[step * kCandidates + lane] = key ? score_from_order_key(key) : -CUDART_INF_F;
                a.merged_ids[column * kCandidates + lane] = ids[step * kCandidates + lane];
            }
        }
        __syncthreads();
        walk_path<Gathered, Warps>(a, shared, ids, unary);
    } else {
        walk_path<Gathered, Warps>(a, shared, nullptr, nullptr);
    }
}

template <bool Gathered, int Warps, class Codebook>
__global__ __launch_bounds__(Warps * 32, 2) void selector_lattice_kernel(
    const __grid_constant__ DeviceArgs<Codebook> a, float* edges) {
    const std::int64_t column = blockIdx.x;
    const int p               = blockIdx.y;
    const int step = column % a.steps, batch = column / a.steps;
    if (a.live_rows && !a.live_rows[batch]) return;
    if (step == 0 && p != 0) return;
    __shared__ SelectorShared<Codebook> shared;
    if constexpr (Gathered) {
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        if (warp == 0) merge_current(a, column, shared, p == 0);
        if (step > 0 && warp == 1) {
            const auto key = __shfl_sync(kFullWarpMask, merged_key(a, column - 1), p);
            if (lane == 0) shared.predecessor = id_from_order_key(key);
        } else if (step == 0 && threadIdx.x == 0)
            shared.predecessor = a.anchors[batch];
        __syncthreads();
        if (shared.predecessor == INT_MAX) return;
    } else if (threadIdx.x == 0)
        shared.predecessor = step == 0 ? a.anchors[batch] : a.ids[(column - 1) * kCandidates + p];
    score_row<Gathered, Warps, !Gathered>(a, column, shared,
                                          Gathered ? shared.ids : a.ids + column * kCandidates,
                                          Gathered ? shared.unary : a.unary + column * kCandidates);
    if (threadIdx.x < kCandidates)
        edges[(static_cast<std::int64_t>(column) * kCandidates + p) * kCandidates + threadIdx.x] =
            shared.edge[threadIdx.x];
}

template <class Codebook>
__global__ __launch_bounds__(32) void selector_lattice_walk_kernel(
    const __grid_constant__ DeviceArgs<Codebook> a, const float* edges) {
    const int lane = threadIdx.x, batch = blockIdx.x;
    if (a.live_rows && !a.live_rows[batch]) {
        clear_row(a, batch);
        return;
    }
    __shared__ int chosen_drafts[15];
    __shared__ float prob_scratch[kCandidates];
    const SamplingConfig cfg = a.configs[batch];
    const int position       = a.positions[batch];
    int predecessor_rank     = 0;
#pragma unroll 1
    for (int step = 0; step < a.steps; ++step) {
        const auto column = std::int64_t(batch) * a.steps + step;
        const int cid     = lane < kCandidates ? a.ids[column * kCandidates + lane] : INT_MAX;
        const float raw_edge =
            lane < kCandidates
                ? edges[(static_cast<std::int64_t>(column) * kCandidates + predecessor_rank) *
                            kCandidates +
                        lane]
                : -CUDART_INF_F;
        const float edge =
            apply_round_draft_penalty_delta(raw_edge, cid, step, chosen_drafts, cfg);
        int selected = draw_rank(edge, cfg, position + step, a.q + column * kCandidates,
                                 a.confidence ? a.confidence + column : nullptr, prob_scratch);
        predecessor_rank = selected;
        if (lane == 0) {
            const int draft_id  = a.ids[column * kCandidates + selected];
            chosen_drafts[step] = draft_id;
            a.drafts[column]    = draft_id;
        }
        __syncwarp();
    }
}

} // namespace

void launch_candidate_path(SelectorPlan plan, CandidateSelectorInput input,
                           const Tensor& candidate_ids, const Tensor& unary_scores,
                           const Tensor& keys, const Tensor& projected_hidden,
                           const Tensor& anchors, Codebooks codebooks, const Tensor& base_positions,
                           const SamplingConfig* configs, Tensor& drafts, Tensor& proposal_q,
                           const Tensor& confidence, const Tensor& live_rows,
                           const SelectorWorkspace& workspace, cudaStream_t stream) {
    const auto launch_format = [&]<class Codebook>(Codebook codebook) {
        const DeviceArgs<Codebook> args{static_cast<const std::int32_t*>(candidate_ids.data),
                                        static_cast<const float*>(unary_scores.data),
                                        static_cast<const __nv_bfloat16*>(projected_hidden.data),
                                        static_cast<const std::int32_t*>(anchors.data),
                                        codebook,
                                        static_cast<const std::int32_t*>(base_positions.data),
                                        configs,
                                        static_cast<std::int32_t*>(drafts.data),
                                        static_cast<float*>(proposal_q.data),
                                        static_cast<float*>(confidence.data),
                                        candidate_ids.ne[1],
                                        candidate_ids.ne[2],
                                        static_cast<const unsigned long long*>(keys.data),
                                        input == CandidateSelectorInput::GatheredKeys
                                            ? static_cast<int*>(candidate_ids.data)
                                            : nullptr,
                                        static_cast<const std::int32_t*>(live_rows.data)};
        const auto launch = [&]<bool Gathered, int Warps>() {
            if (plan.route == SelectorRoute::Direct) {
                selector_walk_kernel<Gathered, Warps, Codebook>
                    <<<candidate_ids.ne[2], Warps * 32, 0, stream>>>(args);
            } else {
                auto* edges = static_cast<float*>(workspace.edges.data);
                selector_lattice_kernel<Gathered, Warps, Codebook>
                    <<<dim3(args.steps * candidate_ids.ne[2], kCandidates), Warps * 32, 0,
                       stream>>>(args, edges);
                CUDA_CHECK(cudaGetLastError());
                selector_lattice_walk_kernel<<<candidate_ids.ne[2], 32, 0, stream>>>(args, edges);
            }
        };
        const auto submit = [&]<bool Gathered>() {
            if (plan.warps == 8)
                launch.template operator()<Gathered, 8>();
            else
                launch.template operator()<Gathered, 16>();
        };
        if (input == CandidateSelectorInput::GatheredKeys)
            submit.template operator()<true>();
        else
            submit.template operator()<false>();
    };
    if (codebooks.type == QType::Q8_G32_FP16) {
        launch_format(Q8Codebook{static_cast<const std::int8_t*>(codebooks.predecessor.data),
                                 static_cast<const std::int8_t*>(codebooks.successor.data),
                                 static_cast<const __half*>(codebooks.predecessor.scales),
                                 static_cast<const __half*>(codebooks.successor.scales)});
    } else {
        launch_format(Bf16Codebook{static_cast<const __nv_bfloat16*>(codebooks.predecessor.data),
                                   static_cast<const __nv_bfloat16*>(codebooks.successor.data)});
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::candidate_path_detail
