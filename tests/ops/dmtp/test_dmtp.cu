#include "core/arena.h"
#include "core/buffer.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/dmtp.h"
#include "ninfer/ops/linear_topk.h"
#include "ninfer/ops/sampling.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::ops;

std::uint32_t mix32(std::uint32_t v) {
    v ^= v >> 16;
    v *= 0x7feb352dU;
    v ^= v >> 15;
    v *= 0x846ca68bU;
    return v ^ (v >> 16);
}

float rand_f(std::uint32_t idx, float scale = 1.0f) {
    const std::uint32_t m = mix32(idx * 0x9e3779b9U ^ 0x85ebca6bU);
    return (static_cast<float>(static_cast<int>(m & 0xFFFFU) - 32768) / 32768.0f) * scale;
}

std::uint16_t f32_to_bf16_bits(float v) {
    const __nv_bfloat16 b = __float2bfloat16(v);
    std::uint16_t out     = 0;
    std::memcpy(&out, &b, sizeof(out));
    return out;
}

float bf16_bits_to_f32(std::uint16_t bits) {
    __nv_bfloat16 b;
    std::memcpy(&b, &bits, sizeof(b));
    return __bfloat162float(b);
}

float bf16_round_host(float v) { return bf16_bits_to_f32(f32_to_bf16_bits(v)); }

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

Tensor make_tensor(Device dev, void* data, DType dtype, std::initializer_list<std::int32_t> shape) {
    return Tensor(data, dev, dtype, shape);
}

__global__ void increment_counter_kernel(int* counter) {
    if (threadIdx.x == 0 && blockIdx.x == 0) counter[0] += 1;
}

// ---------------------------------------------------------------------------
// 1. BF16 -> FP8_E4M3FN_ROW_BF16 row quantizer
void test_bf16_to_fp8_row_quantize(DeviceContext& device) {
    constexpr std::int32_t K = 1024;
    constexpr std::int32_t N = 32;
    std::vector<std::uint16_t> h_src(std::size_t(N) * K);
    for (int r = 0; r < N; ++r) {
        const float row_scale = (r == 0) ? 0.0f : (0.25f * float(r + 1));
        for (int c = 0; c < K; ++c) {
            h_src[std::size_t(r) * K + c] = f32_to_bf16_bits(rand_f(r * 4099U + c, row_scale));
        }
    }
    DeviceBuffer d_src(device.device(), h_src.size() * sizeof(std::uint16_t));
    DeviceBuffer d_codes(device.device(), h_src.size());
    DeviceBuffer d_scales(device.device(), N * sizeof(std::uint16_t));
    d_src.copy_from_host(h_src.data(), h_src.size() * sizeof(std::uint16_t));

    Tensor src_t = make_tensor(device.device(), d_src.data(), DType::BF16, {K, N});
    bf16_to_fp8_row_quantize(src_t, d_codes.data(), d_scales.data(), device.execution_view());
    device.synchronize();

    std::vector<unsigned char> h_codes(h_src.size());
    std::vector<std::uint16_t> h_scales(N);
    d_codes.copy_to_host(h_codes.data(), h_codes.size());
    d_scales.copy_to_host(h_scales.data(), h_scales.size() * sizeof(std::uint16_t));

    for (int r = 0; r < N; ++r) {
        double amax = 0.0;
        for (int c = 0; c < K; ++c)
            amax = std::max(amax, std::abs(double(bf16_bits_to_f32(h_src[std::size_t(r) * K + c]))));
        const float exp_scale = amax > 0.0 ? bf16_round_host(float(amax / 448.0)) : 1.0f;
        const float got_scale = bf16_bits_to_f32(h_scales[r]);
        require(std::abs(got_scale - exp_scale) <= 1e-6f,
                "fp8 scale mismatch at row " + std::to_string(r));
        double max_err = 0.0;
        for (int c = 0; c < K; ++c) {
            __nv_fp8_e4m3 f8;
            f8.__x        = h_codes[std::size_t(r) * K + c];
            const double dq  = double(float(f8)) * double(got_scale);
            const double ref = double(bf16_bits_to_f32(h_src[std::size_t(r) * K + c]));
            max_err          = std::max(max_err, std::abs(dq - ref));
        }
        // E4M3FN has 3 mantissa bits => <= 1/16 relative step around amax
        require(max_err <= std::max(1e-5, 0.08 * amax),
                "fp8 dequant error too large at row " + std::to_string(r));
    }
    std::cout << "[PASS] test_bf16_to_fp8_row_quantize\n";
}

void test_bf16_to_q8_g32_fp16_quantize(DeviceContext& device) {
    constexpr std::int32_t K = 256;
    constexpr std::int32_t N = 64;
    constexpr std::int32_t G = K / 32;
    std::vector<std::uint16_t> h_src(std::size_t(N) * K);
    for (int r = 0; r < N; ++r) {
        for (int g = 0; g < G; ++g) {
            const float gs = (r == 0 && g == 0) ? 0.0f : (0.1f * float((r + g) % 13 + 1));
            for (int c = 0; c < 32; ++c)
                h_src[std::size_t(r) * K + g * 32 + c] =
                    f32_to_bf16_bits(rand_f(r * 997U + g * 37U + c, gs));
        }
    }
    DeviceBuffer d_src(device.device(), h_src.size() * sizeof(std::uint16_t));
    DeviceBuffer d_codes(device.device(), h_src.size());
    DeviceBuffer d_scales(device.device(), std::size_t(N) * G * sizeof(std::uint16_t));
    d_src.copy_from_host(h_src.data(), h_src.size() * sizeof(std::uint16_t));

    Tensor src_t = make_tensor(device.device(), d_src.data(), DType::BF16, {K, N});
    bf16_to_q8_g32_fp16_quantize(src_t, d_codes.data(), d_scales.data(), device.execution_view());
    device.synchronize();

    std::vector<std::int8_t> h_codes(h_src.size());
    std::vector<__half> h_scales(std::size_t(N) * G);
    d_codes.copy_to_host(h_codes.data(), h_codes.size());
    d_scales.copy_to_host(h_scales.data(), h_scales.size() * sizeof(__half));

    double max_rel = 0.0;
    for (int r = 0; r < N; ++r) {
        for (int g = 0; g < G; ++g) {
            float amax = 0.0f;
            for (int c = 0; c < 32; ++c)
                amax = std::max(amax, std::abs(bf16_bits_to_f32(h_src[std::size_t(r) * K + g * 32 + c])));
            const float s = __half2float(h_scales[std::size_t(r) * G + g]);
            if (amax == 0.0f) {
                require(s == 1.0f, "q8 zero-group scale must be 1.0");
                for (int c = 0; c < 32; ++c)
                    require(h_codes[std::size_t(r) * K + g * 32 + c] == 0, "q8 zero code");
                continue;
            }
            for (int c = 0; c < 32; ++c) {
                const float orig = bf16_bits_to_f32(h_src[std::size_t(r) * K + g * 32 + c]);
                const float rec  = float(h_codes[std::size_t(r) * K + g * 32 + c]) * s;
                max_rel          = std::max(max_rel, std::abs(double(orig - rec)) / double(amax));
            }
        }
    }
    require(max_rel < 0.01, "q8_g32_fp16 max relative error too large: " + std::to_string(max_rel));
    std::cout << "[PASS] test_bf16_to_q8_g32_fp16_quantize max_rel=" << max_rel << "\n";
}

// ---------------------------------------------------------------------------
// 2. Conv prepare & finish+combine (with & without +-1000 clip)
void test_conv_and_combine(DeviceContext& device) {
    constexpr int B       = 3;
    constexpr int kGroups = kDmtpHidden / 16;
    const std::size_t n_x = std::size_t(B) * kDmtpBlock * kDmtpHidden;
    const std::size_t n_p = std::size_t(B) * kDmtpBlock * 512;
    const std::size_t n_b = std::size_t(4) * kDmtpHidden;
    const std::size_t n_r = std::size_t(B) * kDmtpBlock * 4 * kDmtpHidden;

    std::vector<std::uint16_t> h_x(n_x), h_proj(n_p), h_base(n_b), h_sub(n_x), h_res0(n_r);
    std::vector<float> h_inj(std::size_t(B) * kDmtpBlock * 4);
    for (std::size_t i = 0; i < n_x; ++i) {
        h_x[i]   = f32_to_bf16_bits(rand_f(static_cast<std::uint32_t>(i + 1), 2.0f));
        h_sub[i] = f32_to_bf16_bits(rand_f(static_cast<std::uint32_t>(i + 100001), 1600.0f));
    }
    for (std::size_t i = 0; i < n_p; ++i)
        h_proj[i] = f32_to_bf16_bits(rand_f(static_cast<std::uint32_t>(i + 200001), 0.5f));
    for (std::size_t i = 0; i < n_b; ++i)
        h_base[i] = f32_to_bf16_bits(rand_f(static_cast<std::uint32_t>(i + 300001), 1.0f));
    for (std::size_t i = 0; i < n_r; ++i)
        h_res0[i] = f32_to_bf16_bits(rand_f(static_cast<std::uint32_t>(i + 400001), 1.5f));
    for (std::size_t i = 0; i < h_inj.size(); ++i)
        h_inj[i] = rand_f(static_cast<std::uint32_t>(i + 500001), 0.7f);

    DeviceBuffer d_x(device.device(), n_x * 2), d_proj(device.device(), n_p * 2),
        d_base(device.device(), n_b * 2), d_prep(device.device(), n_x * 2),
        d_sub(device.device(), n_x * 2), d_inj(device.device(), h_inj.size() * 4),
        d_res(device.device(), n_r * 2);
    d_x.copy_from_host(h_x.data(), n_x * 2);
    d_proj.copy_from_host(h_proj.data(), n_p * 2);
    d_base.copy_from_host(h_base.data(), n_b * 2);
    d_sub.copy_from_host(h_sub.data(), n_x * 2);
    d_inj.copy_from_host(h_inj.data(), h_inj.size() * 4);

    Tensor t_x    = make_tensor(device.device(), d_x.data(), DType::BF16, {kDmtpHidden, kDmtpBlock, B});
    Tensor t_proj = make_tensor(device.device(), d_proj.data(), DType::BF16, {512, kDmtpBlock, B});
    Tensor t_base = make_tensor(device.device(), d_base.data(), DType::BF16, {kDmtpHidden, 2, 2});
    Tensor t_prep = make_tensor(device.device(), d_prep.data(), DType::BF16, {kDmtpHidden, kDmtpBlock, B});
    dmtp_conv_prepare(t_x, t_proj, t_base, t_prep, device.execution_view());
    device.synchronize();

    std::vector<std::uint16_t> h_prep(n_x);
    d_prep.copy_to_host(h_prep.data(), n_x * 2);
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < kDmtpBlock; ++t) {
            const int m = b * kDmtpBlock + t;
            for (int c = 0; c < kDmtpHidden; ++c) {
                const int g   = c / 16;
                const double d0 = bf16_bits_to_f32(h_proj[std::size_t(m) * 512 + g]);
                const double d1 = bf16_bits_to_f32(h_proj[std::size_t(m) * 512 + kGroups + g]);
                const double b0 = bf16_bits_to_f32(h_base[c]);
                const double b1 = bf16_bits_to_f32(h_base[kDmtpHidden + c]);
                const double x0 = bf16_bits_to_f32(h_x[std::size_t(m) * kDmtpHidden + c]);
                const double x1 =
                    t >= 1 ? bf16_bits_to_f32(h_x[std::size_t(m - 1) * kDmtpHidden + c]) : 0.0;
                const float ref = bf16_round_host(float((b0 + d0) * x0 + (t >= 1 ? (b1 + d1) * x1 : 0.0)));
                const float got = bf16_bits_to_f32(h_prep[std::size_t(m) * kDmtpHidden + c]);
                require(std::abs(got - ref) <= std::max(1e-3f, 0.01f * std::abs(ref)),
                        "dmtp_conv_prepare mismatch");
            }
        }
    }

    for (float clip : {0.0f, kDmtpMlpClip}) {
        d_res.copy_from_host(h_res0.data(), n_r * 2);
        Tensor t_sub = make_tensor(device.device(), d_sub.data(), DType::BF16, {kDmtpHidden, kDmtpBlock, B});
        Tensor t_inj = make_tensor(device.device(), d_inj.data(), DType::FP32, {4, kDmtpBlock * B});
        Tensor t_res = make_tensor(device.device(), d_res.data(), DType::BF16, {kDmtpHidden, 4, kDmtpBlock * B});
        dmtp_conv_finish_combine(t_sub, t_proj, t_base, t_inj, clip, t_res, device.execution_view());
        device.synchronize();

        std::vector<std::uint16_t> h_res(n_r);
        d_res.copy_to_host(h_res.data(), n_r * 2);
        int clamped_count = 0;
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < kDmtpBlock; ++t) {
                const int m = b * kDmtpBlock + t;
                for (int c = 0; c < kDmtpHidden; ++c) {
                    const int g     = c / 16;
                    const double d0 = bf16_bits_to_f32(h_proj[std::size_t(m) * 512 + 2 * kGroups + g]);
                    const double d1 = bf16_bits_to_f32(h_proj[std::size_t(m) * 512 + 3 * kGroups + g]);
                    const double b0 = bf16_bits_to_f32(h_base[2 * kDmtpHidden + c]);
                    const double b1 = bf16_bits_to_f32(h_base[3 * kDmtpHidden + c]);
                    const double x0 = bf16_bits_to_f32(h_sub[std::size_t(m) * kDmtpHidden + c]);
                    const double x1 =
                        t >= 1 ? bf16_bits_to_f32(h_sub[std::size_t(m - 1) * kDmtpHidden + c]) : 0.0;
                    float a = bf16_round_host(float((b0 + d0) * x0 + (t >= 1 ? (b1 + d1) * x1 : 0.0)));
                    if (clip > 0.0f && std::abs(a) > clip) {
                        ++clamped_count;
                        a = std::clamp(a, -clip, clip);
                    }
                    for (int st = 0; st < 4; ++st) {
                        const std::size_t idx = (std::size_t(m) * 4 + st) * kDmtpHidden + c;
                        const float cur       = bf16_bits_to_f32(h_res0[idx]);
                        const float gs        = h_inj[std::size_t(m) * 4 + st];
                        const float ref       = bf16_round_host(a * gs + cur);
                        const float got       = bf16_bits_to_f32(h_res[idx]);
                        require(std::abs(got - ref) <= std::max(1e-2f, 0.02f * std::abs(ref)),
                                "dmtp_conv_finish_combine mismatch");
                    }
                }
            }
        }
        if (clip > 0.0f) require(clamped_count > 100, "clip branch was not exercised");
    }
    std::cout << "[PASS] test_conv_and_combine\n";
}

// ---------------------------------------------------------------------------
// 3. Embed block, pack scored rows, T1 penalty delta, merge proposals
void test_embed_pack_penalty_merge(DeviceContext& device) {
    constexpr int B = 2;
    constexpr int V = kDmtpMaskBase + 16; // includes mask tokens 248281..248286
    std::vector<std::uint16_t> h_embed(std::size_t(V) * kDmtpHidden, 0);
    const std::vector<std::int32_t> h_anchors = {17, 42};
    const std::vector<std::int32_t> h_t1      = {99, 123};
    auto fill_tok = [&](std::int32_t tok, float base) {
        for (int c = 0; c < kDmtpHidden; ++c)
            h_embed[std::size_t(tok) * kDmtpHidden + c] = f32_to_bf16_bits(base + 0.001f * c);
    };
    fill_tok(17, 1.0f);
    fill_tok(42, 2.0f);
    fill_tok(99, 3.0f);
    fill_tok(123, 4.0f);
    for (int s = 2; s < kDmtpBlock; ++s) fill_tok(kDmtpMaskBase + s - 1, 10.0f + float(s));

    std::vector<std::uint16_t> h_delta(std::size_t(B) * kDmtpHidden);
    for (int b = 0; b < B; ++b)
        for (int c = 0; c < kDmtpHidden; ++c)
            h_delta[std::size_t(b) * kDmtpHidden + c] = f32_to_bf16_bits(0.5f * (b + 1));

    DeviceBuffer d_embed(device.device(), h_embed.size() * 2);
    DeviceBuffer d_anc(device.device(), B * 4), d_t1(device.device(), B * 4),
        d_delta(device.device(), h_delta.size() * 2),
        d_res(device.device(), std::size_t(B) * kDmtpBlock * 4 * kDmtpHidden * 2);
    d_embed.copy_from_host(h_embed.data(), h_embed.size() * 2);
    d_anc.copy_from_host(h_anchors.data(), B * 4);
    d_t1.copy_from_host(h_t1.data(), B * 4);
    d_delta.copy_from_host(h_delta.data(), h_delta.size() * 2);

    Tensor t_anc   = make_tensor(device.device(), d_anc.data(), DType::I32, {B});
    Tensor t_t1    = make_tensor(device.device(), d_t1.data(), DType::I32, {B});
    Tensor t_delta = make_tensor(device.device(), d_delta.data(), DType::BF16, {kDmtpHidden, B});
    Tensor t_res   = make_tensor(device.device(), d_res.data(), DType::BF16, {kDmtpHidden, 4, kDmtpBlock * B});
    dmtp_embed_block(d_embed.data(), t_anc, t_t1, t_delta, t_res, device.execution_view());
    device.synchronize();

    std::vector<std::uint16_t> h_res(std::size_t(B) * kDmtpBlock * 4 * kDmtpHidden);
    d_res.copy_to_host(h_res.data(), h_res.size() * 2);
    for (int b = 0; b < B; ++b) {
        for (int s = 0; s < kDmtpBlock; ++s) {
            const std::int32_t tok = s == 0 ? h_anchors[b] : (s == 1 ? h_t1[b] : kDmtpMaskBase + s - 1);
            const int m = b * kDmtpBlock + s;
            for (int st = 0; st < 4; ++st) {
                for (int c = 0; c < 16; ++c) {
                    float exp = bf16_bits_to_f32(h_embed[std::size_t(tok) * kDmtpHidden + c]);
                    if (s == 1) exp = bf16_round_host(exp + bf16_bits_to_f32(h_delta[std::size_t(b) * kDmtpHidden + c]));
                    const float got = bf16_bits_to_f32(h_res[(std::size_t(m) * 4 + st) * kDmtpHidden + c]);
                    require(std::abs(got - exp) <= 1e-4f, "dmtp_embed_block mismatch");
                }
            }
        }
    }

    // Pack scored rows (slots 1..6)
    std::vector<std::uint16_t> h_out(std::size_t(B) * kDmtpBlock * kDmtpHidden);
    for (int b = 0; b < B; ++b)
        for (int s = 0; s < kDmtpBlock; ++s)
            for (int c = 0; c < kDmtpHidden; ++c)
                h_out[(std::size_t(b) * kDmtpBlock + s) * kDmtpHidden + c] =
                    f32_to_bf16_bits(float(b * 100 + s));
    DeviceBuffer d_out(device.device(), h_out.size() * 2);
    DeviceBuffer d_scored(device.device(), std::size_t(B) * kDmtpScored * kDmtpHidden * 2);
    d_out.copy_from_host(h_out.data(), h_out.size() * 2);
    Tensor t_out    = make_tensor(device.device(), d_out.data(), DType::BF16, {kDmtpHidden, kDmtpBlock, B});
    Tensor t_scored = make_tensor(device.device(), d_scored.data(), DType::BF16, {kDmtpHidden, kDmtpScored * B});
    dmtp_pack_scored_rows(t_out, t_scored, device.execution_view());
    device.synchronize();
    std::vector<std::uint16_t> h_scored(std::size_t(B) * kDmtpScored * kDmtpHidden);
    d_scored.copy_to_host(h_scored.data(), h_scored.size() * 2);
    for (int b = 0; b < B; ++b)
        for (int s = 0; s < kDmtpScored; ++s)
            require(bf16_bits_to_f32(h_scored[(std::size_t(b) * kDmtpScored + s) * kDmtpHidden]) ==
                        float(b * 100 + s + 1),
                    "dmtp_pack_scored_rows mismatch");

    // T1 uncommitted penalty delta
    std::vector<std::int32_t> h_counts0(256, 0);
    std::vector<std::int32_t> h_counts1(256, 0);
    h_counts1[123] = 2; // already present! So presence_penalty must NOT be applied again!
    DeviceBuffer d_c0(device.device(), 256 * 4), d_c1(device.device(), 256 * 4);
    d_c0.copy_from_host(h_counts0.data(), 256 * 4);
    d_c1.copy_from_host(h_counts1.data(), 256 * 4);
    std::vector<SamplingConfig> h_cfgs(B);
    h_cfgs[0].presence_penalty  = 1.5f;
    h_cfgs[0].frequency_penalty = 0.4f;
    h_cfgs[0].token_counts      = static_cast<std::int32_t*>(d_c0.data());
    h_cfgs[1].presence_penalty  = 1.5f;
    h_cfgs[1].frequency_penalty = 0.4f;
    h_cfgs[1].token_counts      = static_cast<std::int32_t*>(d_c1.data());
    DeviceBuffer d_cfgs(device.device(), sizeof(SamplingConfig) * B);
    d_cfgs.copy_from_host(h_cfgs.data(), sizeof(SamplingConfig) * B);

    std::vector<std::int32_t> h_cids(std::size_t(B) * kDmtpScored * 16, 7);
    std::vector<float> h_scores(std::size_t(B) * kDmtpScored * 16, 10.0f);
    h_cids[0 * 16 + 3]                      = 99;  // row 0 step 0 cand 3 matches t1[0] (count 0 -> -1.9)
    h_cids[(kDmtpScored + 2) * 16 + 5]      = 123; // row 1 step 2 cand 5 matches t1[1] (count 2 -> -0.4)
    DeviceBuffer d_cids(device.device(), h_cids.size() * 4),
        d_scores(device.device(), h_scores.size() * 4);
    d_cids.copy_from_host(h_cids.data(), h_cids.size() * 4);
    d_scores.copy_from_host(h_scores.data(), h_scores.size() * 4);
    Tensor t_cids   = make_tensor(device.device(), d_cids.data(), DType::I32, {16, kDmtpScored, B});
    Tensor t_scores = make_tensor(device.device(), d_scores.data(), DType::FP32, {16, kDmtpScored, B});
    Tensor t_live;
    dmtp_apply_t1_penalty_delta(t_cids, t_scores, t_t1,
                                static_cast<const SamplingConfig*>(d_cfgs.data()), t_live,
                                device.execution_view());
    device.synchronize();
    d_scores.copy_to_host(h_scores.data(), h_scores.size() * 4);
    require(std::abs(h_scores[3] - 8.1f) < 1e-5f, "row 0 T1 presence+frequency delta wrong");
    require(std::abs(h_scores[4] - 10.0f) < 1e-5f, "non-T1 candidate modified");
    require(std::abs(h_scores[(kDmtpScored + 2) * 16 + 5] - 9.6f) < 1e-5f,
            "row 1 T1 frequency-only delta wrong (double-applied presence penalty?)");

    // Merge proposals preserves slot 0 and writes slots 1..6
    std::vector<std::int32_t> h_drafts(B * kDmtpDraftTokens, 777), h_tdrafts(B * kDmtpScored);
    std::vector<std::int32_t> h_fcids(B * kDmtpDraftTokens * 16, 888),
        h_tcids(B * kDmtpScored * 16);
    std::vector<float> h_fq(B * kDmtpDraftTokens * 16, 0.5f), h_tq(B * kDmtpScored * 16);
    std::vector<float> h_fconf(B * kDmtpDraftTokens, 0.9f), h_tconf(B * kDmtpScored);
    for (int i = 0; i < B * kDmtpScored; ++i) {
        h_tdrafts[i] = 1000 + i;
        h_tconf[i]   = 0.1f * float(i + 1);
        for (int c = 0; c < 16; ++c) {
            h_tcids[i * 16 + c] = 2000 + i * 16 + c;
            h_tq[i * 16 + c]    = 0.01f * float(c + 1);
        }
    }
    DeviceBuffer d_dr(device.device(), h_drafts.size() * 4),
        d_tdr(device.device(), h_tdrafts.size() * 4),
        d_fc(device.device(), h_fcids.size() * 4), d_tc(device.device(), h_tcids.size() * 4),
        d_fq(device.device(), h_fq.size() * 4), d_tq(device.device(), h_tq.size() * 4),
        d_fcf(device.device(), h_fconf.size() * 4), d_tcf(device.device(), h_tconf.size() * 4);
    d_dr.copy_from_host(h_drafts.data(), h_drafts.size() * 4);
    d_tdr.copy_from_host(h_tdrafts.data(), h_tdrafts.size() * 4);
    d_fc.copy_from_host(h_fcids.data(), h_fcids.size() * 4);
    d_tc.copy_from_host(h_tcids.data(), h_tcids.size() * 4);
    d_fq.copy_from_host(h_fq.data(), h_fq.size() * 4);
    d_tq.copy_from_host(h_tq.data(), h_tq.size() * 4);
    d_fcf.copy_from_host(h_fconf.data(), h_fconf.size() * 4);
    d_tcf.copy_from_host(h_tconf.data(), h_tconf.size() * 4);

    Tensor t_tdr = make_tensor(device.device(), d_tdr.data(), DType::I32, {kDmtpScored, B});
    Tensor t_tc  = make_tensor(device.device(), d_tc.data(), DType::I32, {16, kDmtpScored, B});
    Tensor t_tq  = make_tensor(device.device(), d_tq.data(), DType::FP32, {16, kDmtpScored, B});
    Tensor t_tcf = make_tensor(device.device(), d_tcf.data(), DType::FP32, {kDmtpScored, B});
    Tensor t_dr  = make_tensor(device.device(), d_dr.data(), DType::I32, {kDmtpDraftTokens, B});
    Tensor t_fc  = make_tensor(device.device(), d_fc.data(), DType::I32, {16, kDmtpDraftTokens, B});
    Tensor t_fq  = make_tensor(device.device(), d_fq.data(), DType::FP32, {16, kDmtpDraftTokens, B});
    Tensor t_fcf = make_tensor(device.device(), d_fcf.data(), DType::FP32, {kDmtpDraftTokens, B});
    dmtp_merge_proposals(t_tdr, t_tc, t_tq, t_tcf, t_dr, t_fc, t_fq, t_fcf, device.execution_view());
    device.synchronize();
    d_dr.copy_to_host(h_drafts.data(), h_drafts.size() * 4);
    d_fc.copy_to_host(h_fcids.data(), h_fcids.size() * 4);
    d_fq.copy_to_host(h_fq.data(), h_fq.size() * 4);
    d_fcf.copy_to_host(h_fconf.data(), h_fconf.size() * 4);
    for (int b = 0; b < B; ++b) {
        require(h_drafts[b * kDmtpDraftTokens] == 777, "slot 0 clobbered");
        require(h_fconf[b * kDmtpDraftTokens] == 0.9f, "slot 0 conf clobbered");
        for (int s = 0; s < kDmtpScored; ++s) {
            require(h_drafts[b * kDmtpDraftTokens + s + 1] == h_tdrafts[b * kDmtpScored + s],
                    "merged draft mismatch");
            require(h_fconf[b * kDmtpDraftTokens + s + 1] == h_tconf[b * kDmtpScored + s],
                    "merged conf mismatch");
        }
    }
    std::cout << "[PASS] test_embed_pack_penalty_merge\n";
}

// ---------------------------------------------------------------------------
// 4. T1 selection (greedy, top_k/min_p/top_p, inactive row, early-exit tau)
std::vector<double> cpu_ref_proposal_q(const std::vector<float>& scores, const SamplingConfig& cfg) {
    constexpr int K = 16;
    std::vector<double> out(K, 0.0);
    if (cfg.temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < K; ++i)
            if (scores[i] > scores[best]) best = i;
        out[best] = 1.0;
        return out;
    }
    double mx = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < K; ++i)
        if (std::isfinite(scores[i])) mx = std::max(mx, double(scores[i]));
    std::vector<int> order(K);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return scores[a] > scores[b]; });
    const int cap = (cfg.top_k > 0 && cfg.top_k < K) ? cfg.top_k : K;
    std::vector<double> w(K, 0.0);
    double top_k_sum = 0.0;
    for (int r = 0; r < cap; ++r) {
        const float sc = scores[order[r]];
        if (!std::isfinite(sc)) continue;
        w[r] = std::exp((double(sc) - mx) / double(cfg.temperature));
        top_k_sum += w[r];
    }
    double cum  = 0.0;
    double ssum = 0.0;
    std::vector<double> kept(K, 0.0);
    for (int r = 0; r < cap; ++r) {
        const bool pass_min_p = (r == 0) || !(cfg.min_p > 0.0f && w[r] < double(cfg.min_p));
        const bool pass_top_p = (r == 0) || !(cfg.top_p < 1.0f && cum >= double(cfg.top_p) * top_k_sum);
        if (pass_min_p && pass_top_p && w[r] > 0.0) {
            kept[r] = w[r];
            ssum += w[r];
        }
        cum += w[r];
    }
    for (int r = 0; r < cap; ++r)
        if (kept[r] > 0.0) out[order[r]] = kept[r] / ssum;
    return out;
}

void test_t1_select_and_conditional_graph(DeviceContext& device) {
    constexpr int B = 4;
    std::vector<float> h_scores(B * 16);
    std::vector<std::int32_t> h_ids(B * 16);
    for (int b = 0; b < B; ++b) {
        for (int c = 0; c < 16; ++c) {
            // Deliberately unsorted so bitonic sort is exercised!
            h_scores[b * 16 + c] = 5.0f + rand_f(b * 37U + c * 13U + 7U, 2.0f);
            h_ids[b * 16 + c]    = 1000 + b * 100 + c;
        }
    }
    // Make row 0 (greedy) have moderate confidence ~0.6 so tau=0.99 triggers early exit
    for (int c = 0; c < 16; ++c) h_scores[c] = (c == 3) ? 4.0f : (c == 7 ? 3.5f : 0.0f);

    std::vector<SamplingConfig> h_cfgs(B);
    h_cfgs[0].temperature = 0.0f;
    h_cfgs[1].temperature = 0.8f;
    h_cfgs[1].top_k       = 5;
    h_cfgs[1].min_p       = 0.15f;
    h_cfgs[1].top_p       = 0.85f;
    h_cfgs[1].seed        = 42;
    h_cfgs[2].temperature = 0.7f;
    h_cfgs[2].top_k       = 0;
    h_cfgs[2].min_p       = 0.0f;
    h_cfgs[2].top_p       = 1.0f;
    h_cfgs[2].seed        = 99;
    h_cfgs[3].temperature = 0.0f;

    std::vector<std::int32_t> h_frontiers = {10, 20, 30, 40};
    std::vector<std::int32_t> h_live      = {1, 1, 1, 0};

    DeviceBuffer d_scores(device.device(), h_scores.size() * 4),
        d_ids(device.device(), h_ids.size() * 4),
        d_cfgs(device.device(), sizeof(SamplingConfig) * B), d_fr(device.device(), B * 4),
        d_live(device.device(), B * 4), d_tau(device.device(), sizeof(float)),
        d_drafts(device.device(), B * kDmtpDraftTokens * 4),
        d_cids(device.device(), B * kDmtpDraftTokens * 16 * 4),
        d_q(device.device(), B * kDmtpDraftTokens * 16 * 4),
        d_conf(device.device(), B * kDmtpDraftTokens * 4), d_t1(device.device(), B * 4),
        d_t1f(device.device(), B * 4), d_tail(device.device(), 4), d_counter(device.device(), 4);

    d_scores.copy_from_host(h_scores.data(), h_scores.size() * 4);
    d_ids.copy_from_host(h_ids.data(), h_ids.size() * 4);
    d_cfgs.copy_from_host(h_cfgs.data(), sizeof(SamplingConfig) * B);
    d_fr.copy_from_host(h_frontiers.data(), B * 4);
    d_live.copy_from_host(h_live.data(), B * 4);

    Tensor t_scores = make_tensor(device.device(), d_scores.data(), DType::FP32, {16, B});
    Tensor t_ids    = make_tensor(device.device(), d_ids.data(), DType::I32, {16, B});
    Tensor t_fr     = make_tensor(device.device(), d_fr.data(), DType::I32, {B});
    Tensor t_live   = make_tensor(device.device(), d_live.data(), DType::I32, {B});
    Tensor t_drafts = make_tensor(device.device(), d_drafts.data(), DType::I32, {kDmtpDraftTokens, B});
    Tensor t_cids   = make_tensor(device.device(), d_cids.data(), DType::I32, {16, kDmtpDraftTokens, B});
    Tensor t_q      = make_tensor(device.device(), d_q.data(), DType::FP32, {16, kDmtpDraftTokens, B});
    Tensor t_conf   = make_tensor(device.device(), d_conf.data(), DType::FP32, {kDmtpDraftTokens, B});
    Tensor t_t1     = make_tensor(device.device(), d_t1.data(), DType::I32, {B});
    Tensor t_t1f    = make_tensor(device.device(), d_t1f.data(), DType::I32, {B});
    Tensor t_tail   = make_tensor(device.device(), d_tail.data(), DType::I32, {1});

    float tau = 0.0f;
    d_tau.copy_from_host(&tau, sizeof(float));
    dmtp_t1_select(t_scores, t_ids, static_cast<const SamplingConfig*>(d_cfgs.data()), t_fr, t_live,
                   static_cast<const float*>(d_tau.data()), t_drafts, t_cids, t_q, t_conf, t_t1,
                   t_t1f, t_tail, device.execution_view());
    device.synchronize();

    std::vector<std::int32_t> got_drafts(B * kDmtpDraftTokens), got_t1(B), got_t1f(B);
    std::vector<float> got_q(B * kDmtpDraftTokens * 16), got_conf(B * kDmtpDraftTokens);
    std::int32_t got_tail = -1;
    d_drafts.copy_to_host(got_drafts.data(), got_drafts.size() * 4);
    d_t1.copy_to_host(got_t1.data(), B * 4);
    d_t1f.copy_to_host(got_t1f.data(), B * 4);
    d_q.copy_to_host(got_q.data(), got_q.size() * 4);
    d_conf.copy_to_host(got_conf.data(), got_conf.size() * 4);
    d_tail.copy_to_host(&got_tail, 4);

    require(got_tail == 1, "tau=0 must set tail_ran=1");
    require(got_drafts[0] == 1003 && got_t1[0] == 1003, "row 0 greedy argmax wrong");
    require(got_t1f[0] == 11 && got_t1f[1] == 21 && got_t1f[2] == 31 && got_t1f[3] == 0,
            "t1_frontiers wrong");
    for (int b = 0; b < 3; ++b) {
        std::vector<float> row_sc(h_scores.begin() + b * 16, h_scores.begin() + (b + 1) * 16);
        const auto ref_q = cpu_ref_proposal_q(row_sc, h_cfgs[b]);
        bool found_chosen = false;
        for (int c = 0; c < 16; ++c) {
            const float gq = got_q[b * kDmtpDraftTokens * 16 + c];
            require(std::abs(double(gq) - ref_q[c]) < 1e-5,
                    "proposal_q mismatch at row " + std::to_string(b) + " cand " + std::to_string(c));
            if (h_ids[b * 16 + c] == got_t1[b]) {
                require(gq > 0.0f, "selected token has zero proposal_q");
                found_chosen = true;
            }
        }
        require(found_chosen, "selected token not in candidates");
    }
    require(got_drafts[3 * kDmtpDraftTokens] == 0 && got_t1[3] == 0, "inactive row not zeroed");
    std::cout << "[PASS] test_t1_select\n";

#if CUDART_VERSION >= 12040
    // Test CUDA 13.4 conditional graph early-exit
    int zero = 0;
    d_counter.copy_from_host(&zero, 4);
    DecodeGraphDefinition tail_def;
    tail_def.capture(device.stream(), [&] {
        increment_counter_kernel<<<1, 1, 0, device.stream()>>>(static_cast<int*>(d_counter.data()));
        CUDA_CHECK(cudaGetLastError());
    });
    DecodeGraphDefinition parent_def;
    parent_def.capture(device.stream(), [&] {
        auto cond_handle = DecodeGraphDefinition::create_conditional_handle(device.stream(), 0);
        dmtp_t1_select(t_scores, t_ids, static_cast<const SamplingConfig*>(d_cfgs.data()), t_fr,
                       t_live, static_cast<const float*>(d_tau.data()), t_drafts, t_cids, t_q,
                       t_conf, t_t1, t_t1f, t_tail, device.execution_view(), cond_handle);
        (void)tail_def.append_conditional_to(device.stream(), cond_handle);
    });
    DecodeGraphExecutable parent_exec;
    parent_exec.instantiate(parent_def);
    parent_exec.upload(device.stream());
    device.synchronize();

    auto run_tau = [&](float t_val, int expected_tail, int expected_counter) {
        d_tau.copy_from_host(&t_val, sizeof(float));
        parent_exec.launch(device.stream());
        device.synchronize();
        int tail = -1, cnt = -1;
        d_tail.copy_to_host(&tail, 4);
        d_counter.copy_to_host(&cnt, 4);
        require(tail == expected_tail,
                "cond graph tail_ran mismatch for tau=" + std::to_string(t_val));
        require(cnt == expected_counter,
                "cond graph counter mismatch for tau=" + std::to_string(t_val) + " got=" +
                    std::to_string(cnt) + " expected=" + std::to_string(expected_counter));
    };
    run_tau(0.999f, 0, 0); // all live rows have ee_prob < 0.999 => tail SKIPPED
    run_tau(0.0f, 1, 1);   // tau=0 => tail EXECUTED
    run_tau(0.999f, 0, 1); // handle resets cleanly => tail SKIPPED again
    run_tau(0.05f, 1, 2);  // low tau => tail EXECUTED
    std::cout << "[PASS] test_conditional_graph_early_exit (CUDA " << CUDART_VERSION << ")\n";
#endif
}

// ---------------------------------------------------------------------------
// 5. KV write (dense + ragged), QK norm+RoPE, and Tensor-Core Attention vs FP32 Reference
void check_attention_mode(DeviceContext& device, bool is_fp8, std::int32_t capacity,
                          std::int32_t splits, const std::vector<std::int32_t>& frontiers,
                          const std::vector<std::int32_t>& live_rows) {
    const int B = static_cast<int>(frontiers.size());
    const std::size_t k_bytes =
        std::size_t(capacity) * kDmtpKvDim * (is_fp8 ? 1 : sizeof(std::uint16_t));
    const std::size_t v_bytes      = k_bytes;
    const std::size_t scales_bytes = is_fp8 ? std::size_t(capacity) * 4 * sizeof(float) : 0;
    const std::size_t img_stride   = ((k_bytes + v_bytes + scales_bytes) + 255) & ~std::size_t(255);

    DeviceBuffer d_pool(device.device(), img_stride * B);
    CUDA_CHECK(cudaMemset(d_pool.data(), 0, img_stride * B));
    std::vector<std::int64_t> h_offsets(B);
    for (int b = 0; b < B; ++b) h_offsets[b] = static_cast<std::int64_t>(b * img_stride);
    DeviceBuffer d_offsets(device.device(), B * sizeof(std::int64_t));
    d_offsets.copy_from_host(h_offsets.data(), B * sizeof(std::int64_t));

    DmtpCacheLayerView cache{};
    cache.base                = static_cast<std::byte*>(d_pool.data());
    cache.state_offsets       = static_cast<const std::int64_t*>(d_offsets.data());
    cache.k_field_offset      = 0;
    cache.v_field_offset      = k_bytes;
    cache.scales_field_offset = k_bytes + v_bytes;
    cache.capacity_mask       = capacity - 1;
    cache.is_fp8              = is_fp8;

    std::vector<std::uint16_t> h_knorm(kDmtpHeadDim), h_qnorm(kDmtpHeadDim);
    for (int i = 0; i < kDmtpHeadDim; ++i) {
        h_knorm[i] = f32_to_bf16_bits(rand_f(i + 11U, 0.25f));
        h_qnorm[i] = f32_to_bf16_bits(rand_f(i + 299U, 0.25f));
    }
    DeviceBuffer d_knorm(device.device(), kDmtpHeadDim * 2),
        d_qnorm(device.device(), kDmtpHeadDim * 2);
    d_knorm.copy_from_host(h_knorm.data(), kDmtpHeadDim * 2);
    d_qnorm.copy_from_host(h_qnorm.data(), kDmtpHeadDim * 2);
    Tensor t_knorm = make_tensor(device.device(), d_knorm.data(), DType::BF16, {kDmtpHeadDim});
    Tensor t_qnorm = make_tensor(device.device(), d_qnorm.data(), DType::BF16, {kDmtpHeadDim});

    // Populate cache via dense dmtp_ctx_kv_write (write the last min(frontier, capacity+64) tokens
    // to exercise ring-overflow prefix skipping too!)
    const int T_max = *std::max_element(frontiers.begin(), frontiers.end());
    const int T     = std::min(T_max, capacity + 64);
    std::vector<std::uint16_t> h_kv(std::size_t(B) * T * 2 * kDmtpKvDim, 0);
    std::vector<std::int32_t> h_pos(std::size_t(B) * T, 0);
    std::vector<std::int32_t> h_valid(B, 0);
    for (int b = 0; b < B; ++b) {
        const int f     = frontiers[b];
        const int start = std::max(0, f - T);
        h_valid[b]      = f - start;
        for (int t = 0; t < h_valid[b]; ++t) {
            const int pos                      = start + t;
            h_pos[std::size_t(b) * T + t]      = pos;
            for (int c = 0; c < 2 * kDmtpKvDim; ++c) {
                h_kv[(std::size_t(b) * T + t) * (2 * kDmtpKvDim) + c] =
                    f32_to_bf16_bits(rand_f(std::uint32_t(b * 1000003 + pos * 131 + c), 1.0f));
            }
        }
    }
    DeviceBuffer d_kv(device.device(), h_kv.size() * 2), d_pos(device.device(), h_pos.size() * 4),
        d_valid(device.device(), B * 4);
    d_kv.copy_from_host(h_kv.data(), h_kv.size() * 2);
    d_pos.copy_from_host(h_pos.data(), h_pos.size() * 4);
    d_valid.copy_from_host(h_valid.data(), B * 4);

    Tensor t_kv    = make_tensor(device.device(), d_kv.data(), DType::BF16, {2 * kDmtpKvDim, T, B});
    Tensor t_pos   = make_tensor(device.device(), d_pos.data(), DType::I32, {T, B});
    Tensor t_valid = make_tensor(device.device(), d_valid.data(), DType::I32, {B});
    dmtp_ctx_kv_write(t_kv, t_knorm, t_pos, t_valid, cache, device.execution_view());
    device.synchronize();

    // Also test ragged write produces identical cache bytes!
    {
        DeviceBuffer d_pool_rag(device.device(), img_stride * B);
        CUDA_CHECK(cudaMemset(d_pool_rag.data(), 0, img_stride * B));
        DmtpCacheLayerView rag_cache = cache;
        rag_cache.base               = static_cast<std::byte*>(d_pool_rag.data());

        std::vector<std::int32_t> cu_seq(B + 1, 0);
        for (int b = 0; b < B; ++b) cu_seq[b + 1] = cu_seq[b] + h_valid[b];
        const int total = cu_seq[B];
        std::vector<std::uint16_t> rag_kv(std::size_t(total) * 2 * kDmtpKvDim);
        std::vector<std::int32_t> rag_pos(total), tok2seq(total);
        int cur = 0;
        for (int b = 0; b < B; ++b) {
            for (int t = 0; t < h_valid[b]; ++t) {
                rag_pos[cur] = h_pos[std::size_t(b) * T + t];
                tok2seq[cur] = b;
                std::memcpy(&rag_kv[std::size_t(cur) * 2 * kDmtpKvDim],
                            &h_kv[(std::size_t(b) * T + t) * 2 * kDmtpKvDim],
                            2 * kDmtpKvDim * sizeof(std::uint16_t));
                ++cur;
            }
        }
        DeviceBuffer d_rkv(device.device(), rag_kv.size() * 2),
            d_rpos(device.device(), total * 4), d_cu(device.device(), (B + 1) * 4),
            d_t2s(device.device(), total * 4);
        d_rkv.copy_from_host(rag_kv.data(), rag_kv.size() * 2);
        d_rpos.copy_from_host(rag_pos.data(), total * 4);
        d_cu.copy_from_host(cu_seq.data(), (B + 1) * 4);
        d_t2s.copy_from_host(tok2seq.data(), total * 4);
        Tensor tr_kv  = make_tensor(device.device(), d_rkv.data(), DType::BF16, {2 * kDmtpKvDim, total});
        Tensor tr_pos = make_tensor(device.device(), d_rpos.data(), DType::I32, {total});
        Tensor tr_cu  = make_tensor(device.device(), d_cu.data(), DType::I32, {B + 1});
        Tensor tr_t2s = make_tensor(device.device(), d_t2s.data(), DType::I32, {total});
        dmtp_ctx_kv_write_ragged(tr_kv, t_knorm, tr_pos, tr_cu, tr_t2s, rag_cache,
                                 device.execution_view());
        device.synchronize();

        std::vector<std::byte> buf_dense(img_stride * B), buf_rag(img_stride * B);
        d_pool.copy_to_host(buf_dense.data(), buf_dense.size());
        d_pool_rag.copy_to_host(buf_rag.data(), buf_rag.size());
        require(std::memcmp(buf_dense.data(), buf_rag.data(), buf_dense.size()) == 0,
                std::string("ragged vs dense kv write mismatch (fp8=") + (is_fp8 ? "1)" : "0)"));
    }

    // QK norm + RoPE + attention MMA vs FP32 Reference
    std::vector<std::uint16_t> h_qkvg(std::size_t(B) * kDmtpBlock * kDmtpQkvgRows);
    for (std::size_t i = 0; i < h_qkvg.size(); ++i)
        h_qkvg[i] = f32_to_bf16_bits(rand_f(static_cast<std::uint32_t>(i + 7777), 1.0f));
    DeviceBuffer d_qkvg(device.device(), h_qkvg.size() * 2),
        d_q(device.device(), std::size_t(B) * kDmtpBlock * kDmtpQDim * 2),
        d_kb(device.device(), std::size_t(B) * kDmtpBlock * kDmtpKvDim * 2),
        d_vb(device.device(), std::size_t(B) * kDmtpBlock * kDmtpKvDim * 2),
        d_fr(device.device(), B * 4), d_live(device.device(), B * 4),
        d_out_mma(device.device(), std::size_t(B) * kDmtpBlock * kDmtpQDim * 2),
        d_out_ref(device.device(), std::size_t(B) * kDmtpBlock * kDmtpQDim * 2),
        d_ws(device.device(),
             std::size_t(B) * kDmtpBlock * kDmtpQHeads * static_cast<std::size_t>(splits) *
                 kDmtpSplitStride * sizeof(float));
    d_qkvg.copy_from_host(h_qkvg.data(), h_qkvg.size() * 2);
    d_fr.copy_from_host(frontiers.data(), B * 4);
    d_live.copy_from_host(live_rows.data(), B * 4);

    Tensor t_qkvg = make_tensor(device.device(), d_qkvg.data(), DType::BF16, {kDmtpQkvgRows, kDmtpBlock, B});
    Tensor t_q    = make_tensor(device.device(), d_q.data(), DType::BF16, {kDmtpQDim, kDmtpBlock, B});
    Tensor t_kb   = make_tensor(device.device(), d_kb.data(), DType::BF16, {kDmtpKvDim, kDmtpBlock, B});
    Tensor t_vb   = make_tensor(device.device(), d_vb.data(), DType::BF16, {kDmtpKvDim, kDmtpBlock, B});
    Tensor t_fr   = make_tensor(device.device(), d_fr.data(), DType::I32, {B});
    Tensor t_live = make_tensor(device.device(), d_live.data(), DType::I32, {B});
    Tensor t_mma  = make_tensor(device.device(), d_out_mma.data(), DType::BF16, {kDmtpQDim, kDmtpBlock, B});
    Tensor t_ref  = make_tensor(device.device(), d_out_ref.data(), DType::BF16, {kDmtpQDim, kDmtpBlock, B});
    Tensor t_ws   = make_tensor(device.device(), d_ws.data(), DType::FP32,
                                {static_cast<std::int32_t>(d_ws.size() / sizeof(float))});

    dmtp_qk_norm_rope(t_qkvg, t_qnorm, t_knorm, t_fr, t_q, t_kb, t_vb, device.execution_view());
    dmtp_attention(t_q, t_kb, t_vb, cache, t_fr, t_live, capacity, splits, t_qkvg, t_mma, t_ws,
                   device.execution_view());
    dmtp_attention_reference(t_q, t_kb, t_vb, cache, t_fr, t_live, capacity, splits, t_qkvg, t_ref,
                             t_ws, device.execution_view());
    device.synchronize();

    std::vector<std::uint16_t> h_mma(std::size_t(B) * kDmtpBlock * kDmtpQDim),
        h_ref(std::size_t(B) * kDmtpBlock * kDmtpQDim);
    d_out_mma.copy_to_host(h_mma.data(), h_mma.size() * 2);
    d_out_ref.copy_to_host(h_ref.data(), h_ref.size() * 2);

    double max_abs = 0.0, dot = 0.0, n_a = 0.0, n_b = 0.0;
    for (int b = 0; b < B; ++b) {
        for (int i = 0; i < kDmtpBlock * kDmtpQDim; ++i) {
            const std::size_t idx = std::size_t(b) * kDmtpBlock * kDmtpQDim + i;
            const double a        = bf16_bits_to_f32(h_mma[idx]);
            const double r        = bf16_bits_to_f32(h_ref[idx]);
            if (live_rows[b] == 0) {
                require(a == 0.0 && r == 0.0, "inactive row attention output not zero");
                continue;
            }
            max_abs = std::max(max_abs, std::abs(a - r));
            dot += a * r;
            n_a += a * a;
            n_b += r * r;
        }
    }
    const double cos_sim = dot / std::sqrt(n_a * n_b);
    std::cout << "[PASS] dmtp_attention (fp8=" << is_fp8 << ", cap=" << capacity
              << ") max_abs=" << max_abs << " cos_sim=" << cos_sim << "\n";
    require(max_abs < 0.02, "dmtp_attention MMA vs ref max_abs too large: " + std::to_string(max_abs));
    require(cos_sim > 0.9999, "dmtp_attention MMA vs ref cosine similarity too low");
}

// ---------------------------------------------------------------------------
// 6. 64K FP8 shortlist gather + Fp8Mapped2048 linear_topk + 512-token supplement merge
void test_shortlist_and_supplement(DeviceContext& device) {
    constexpr std::int32_t kFullN  = 248320;
    constexpr std::int32_t kShortN = kDmtpShortlistSize;
    constexpr std::int32_t kK      = kDmtpHidden;
    constexpr std::int32_t kVocab  = 248077;

    std::vector<std::uint8_t> h_codes(static_cast<std::size_t>(kFullN) * kK);
    std::vector<std::uint16_t> h_scales(kFullN);
    const std::uint8_t zero_fp8 = static_cast<std::uint8_t>(__nv_fp8_e4m3(0.0f).__x);
    const std::uint8_t one_fp8  = static_cast<std::uint8_t>(__nv_fp8_e4m3(1.0f).__x);
    const std::uint8_t half_fp8 = static_cast<std::uint8_t>(__nv_fp8_e4m3(0.5f).__x);
    std::fill(h_codes.begin(), h_codes.end(), zero_fp8);
    for (std::int32_t r = 0; r < kFullN; ++r) {
        h_scales[r] = f32_to_bf16_bits(0.5f + 0.001f * static_cast<float>(r & 255));
        // Put small baseline noise in columns 0..7 so tie-breaking is well-defined.
        const std::uint8_t v =
            static_cast<std::uint8_t>(__nv_fp8_e4m3(0.25f * rand_f(static_cast<std::uint32_t>(r), 1.0f)).__x);
        h_codes[static_cast<std::size_t>(r) * kK + (r & 7)] = v;
    }

    // Build a 65536-entry shortlist (first 32768 + 98304..131071)
    std::vector<std::int32_t> h_id_map(kShortN);
    for (std::int32_t i = 0; i < 32768; ++i) h_id_map[i] = i;
    for (std::int32_t i = 0; i < 32768; ++i) h_id_map[32768 + i] = 98304 + i;

    // Plant strong signals on both shortlist IDs and out-of-shortlist supplement IDs.
    const std::vector<std::int32_t> hot_short{17, 1024, 99000, 120000};
    const std::vector<std::int32_t> hot_supp_b0{40001, 150003, 210007};
    const std::vector<std::int32_t> hot_supp_b1{45009, 180011, 230019};
    auto plant = [&](std::int32_t row, float scale, std::uint8_t code) {
        h_scales[row] = f32_to_bf16_bits(scale);
        std::fill_n(h_codes.data() + static_cast<std::size_t>(row) * kK, 64, code);
    };
    plant(17, 2.0f, one_fp8);
    plant(1024, 1.8f, one_fp8);
    plant(99000, 1.6f, one_fp8);
    plant(120000, 1.4f, half_fp8);
    plant(40001, 2.5f, one_fp8);   // beats everything for b=0 before penalty!
    plant(150003, 1.9f, one_fp8);  // #2 for b=0
    plant(210007, 1.7f, one_fp8);  // #4 for b=0
    plant(45009, 2.4f, one_fp8);   // #1 for b=1
    plant(180011, 1.5f, one_fp8);  // top-16 for b=1
    plant(230019, 1.95f, one_fp8); // #2 for b=1

    const std::size_t full_code_bytes  = static_cast<std::size_t>(kFullN) * kK;
    const std::size_t full_scale_bytes = static_cast<std::size_t>(kFullN) * 2;
    DeviceBuffer d_full_codes(device.device(), full_code_bytes);
    DeviceBuffer d_full_scales(device.device(), full_scale_bytes);
    d_full_codes.copy_from_host(h_codes.data(), full_code_bytes);
    d_full_scales.copy_from_host(h_scales.data(), full_scale_bytes);

    DeviceBuffer d_id_map(device.device(), static_cast<std::size_t>(kShortN) * 4);
    d_id_map.copy_from_host(h_id_map.data(), static_cast<std::size_t>(kShortN) * 4);
    Tensor t_id_map = make_tensor(device.device(), d_id_map.data(), DType::I32, {kShortN});

    const std::size_t short_code_bytes  = static_cast<std::size_t>(kShortN) * kK;
    const std::size_t short_scale_off   = (short_code_bytes + 255) & ~std::size_t(255);
    const std::size_t short_scale_bytes = static_cast<std::size_t>(kShortN) * 2;
    const std::size_t short_total_bytes = short_scale_off + short_scale_bytes;
    DeviceBuffer d_short_buf(device.device(), short_total_bytes);
    void* short_codes_ptr  = d_short_buf.data();
    void* short_scales_ptr = static_cast<std::byte*>(d_short_buf.data()) + short_scale_off;
    dmtp_gather_fp8_rows(d_full_codes.data(), d_full_scales.data(), kK, t_id_map,
                         short_codes_ptr, short_scales_ptr, device.execution_view());
    device.synchronize();

    Weight w_short{};
    w_short.device          = device.device();
    w_short.payload         = short_codes_ptr;
    w_short.payload_bytes   = short_total_bytes;
    w_short.qtype           = QType::FP8_E4M3FN_ROW_BF16;
    w_short.group_size      = kK;
    w_short.shape[0]        = kShortN;
    w_short.shape[1]        = kK;
    w_short.padded_shape[0] = kShortN;
    w_short.padded_shape[1] = kK;
    w_short.ndim            = 2;
    w_short.qdata           = short_codes_ptr;
    w_short.scales          = short_scales_ptr;
    w_short.n               = kShortN;
    w_short.k               = kK;
    w_short.group           = kK;
    w_short.layout          = QuantLayout::RowScale;
    w_short.scale_dtype     = DType::BF16;
    w_short.scale_ne[0]     = kShortN;
    w_short.scale_nb[0]     = 2;
    w_short.scale_nb[1]     = static_cast<std::int64_t>(kShortN) * 2;
    w_short.scale_nb[2]     = w_short.scale_nb[1];
    w_short.scale_nb[3]     = w_short.scale_nb[1];

    // Test both sliced path (B=2, steps=6 -> 12 cols) and MMA path (B=6, steps=6 -> 36 cols)
    for (const int B : {2, 6}) {
        const int steps = 6;
        const int cols  = B * steps;
        std::vector<std::uint16_t> h_x(static_cast<std::size_t>(cols) * kK,
                                       f32_to_bf16_bits(0.0f));
        for (int c = 0; c < cols; ++c) {
            const float amp = 0.05f + 0.01f * static_cast<float>(c % 5);
            for (int j = 0; j < 64; ++j)
                h_x[static_cast<std::size_t>(c) * kK + j] = f32_to_bf16_bits(amp);
        }
        DeviceBuffer d_x(device.device(), h_x.size() * 2);
        d_x.copy_from_host(h_x.data(), h_x.size() * 2);
        Tensor t_x = make_tensor(device.device(), d_x.data(), DType::BF16, {kK, cols});

        // Token counts for penalty test: penalize 40001 heavily on b=0 so 17 overtakes it!
        std::vector<std::int32_t> h_tc(static_cast<std::size_t>(B) * kVocab, 0);
        h_tc[40001] = 4; // b=0: penalty = 1.5 + 4 * 0.5 = 3.5 -> drops below 17!
        DeviceBuffer d_tc(device.device(), h_tc.size() * 4);
        d_tc.copy_from_host(h_tc.data(), h_tc.size() * 4);

        std::vector<SamplingConfig> h_cfg(B);
        for (int b = 0; b < B; ++b) {
            h_cfg[b].presence_penalty  = 1.5f;
            h_cfg[b].frequency_penalty = 0.5f;
            h_cfg[b].token_counts =
                static_cast<const int*>(d_tc.data()) + static_cast<std::size_t>(b) * kVocab;
        }
        DeviceBuffer d_cfg(device.device(), h_cfg.size() * sizeof(SamplingConfig));
        d_cfg.copy_from_host(h_cfg.data(), h_cfg.size() * sizeof(SamplingConfig));

        std::vector<std::int32_t> h_supp_ids(static_cast<std::size_t>(B) * kDmtpMaxSupplement, 0);
        std::vector<std::int32_t> h_supp_cnt(B, 0);
        std::vector<std::int32_t> h_live(B, 1);
        for (int b = 0; b < B; ++b) {
            const auto& src = (b & 1) == 0 ? hot_supp_b0 : hot_supp_b1;
            h_supp_cnt[b]   = static_cast<std::int32_t>(src.size());
            std::copy(src.begin(), src.end(),
                      h_supp_ids.data() + static_cast<std::size_t>(b) * kDmtpMaxSupplement);
        }
        DeviceBuffer d_sids(device.device(), h_supp_ids.size() * 4),
            d_scnt(device.device(), h_supp_cnt.size() * 4),
            d_live(device.device(), h_live.size() * 4);
        d_sids.copy_from_host(h_supp_ids.data(), h_supp_ids.size() * 4);
        d_scnt.copy_from_host(h_supp_cnt.data(), h_supp_cnt.size() * 4);
        d_live.copy_from_host(h_live.data(), h_live.size() * 4);

        const std::size_t ws_bytes =
            linear_topk_workspace_capacity_bytes(QType::FP8_E4M3FN_ROW_BF16, kShortN, kK, cols, cols);
        DeviceBuffer d_ws(device.device(), std::max<std::size_t>(ws_bytes, 4096));
        MemoryArena arena(d_ws.span());

        DeviceBuffer d_ids(device.device(), static_cast<std::size_t>(cols) * 16 * 4);
        DeviceBuffer d_scores(device.device(), static_cast<std::size_t>(cols) * 16 * 4);
        Tensor t_ids    = make_tensor(device.device(), d_ids.data(), DType::I32, {16, cols});
        Tensor t_scores = make_tensor(device.device(), d_scores.data(), DType::FP32, {16, cols});
        Tensor t_sids =
            make_tensor(device.device(), d_sids.data(), DType::I32, {kDmtpMaxSupplement, B});
        Tensor t_scnt = make_tensor(device.device(), d_scnt.data(), DType::I32, {B});
        Tensor t_live = make_tensor(device.device(), d_live.data(), DType::I32, {B});

        const auto* cfg_ptr = static_cast<const SamplingConfig*>(d_cfg.data());
        linear_topk(t_x, w_short, t_id_map, t_ids, t_scores, arena, device.execution_view(),
                    LinearTopKPenalty{cfg_ptr, steps});
        dmtp_merge_supplement_fp8(t_x, d_full_codes.data(), d_full_scales.data(), t_sids, t_scnt,
                                  t_live, cfg_ptr, steps, t_ids, t_scores,
                                  device.execution_view());
        device.synchronize();

        std::vector<std::int32_t> got_ids(static_cast<std::size_t>(cols) * 16);
        std::vector<float> got_scores(static_cast<std::size_t>(cols) * 16);
        d_ids.copy_to_host(got_ids.data(), got_ids.size() * 4);
        d_scores.copy_to_host(got_scores.data(), got_scores.size() * 4);

        // Verify top-4 ordering for b=0 (col=0) and b=1 (col=steps):
        // b=0 amp=0.05: dot(64*0.05)=3.2; 17 -> 6.4, 150003 -> 6.08, 1024 -> 5.76, 210007 -> 5.44,
        // 99000 -> 5.12, 40001 -> 8.0 - 3.5 = 4.5!
        require(got_ids[0] == 17, "shortlist+supp b=0 rank 0 expected 17, got " +
                                      std::to_string(got_ids[0]));
        require(got_ids[1] == 150003, "shortlist+supp b=0 rank 1 expected 150003, got " +
                                          std::to_string(got_ids[1]));
        require(got_ids[2] == 1024, "shortlist+supp b=0 rank 2 expected 1024, got " +
                                        std::to_string(got_ids[2]));
        require(got_ids[3] == 210007, "shortlist+supp b=0 rank 3 expected 210007, got " +
                                          std::to_string(got_ids[3]));
        require(got_ids[4] == 99000, "shortlist+supp b=0 rank 4 expected 99000, got " +
                                         std::to_string(got_ids[4]));
        require(got_ids[5] == 40001, "shortlist+supp b=0 rank 5 expected penalized 40001, got " +
                                         std::to_string(got_ids[5]));
        require(std::abs(got_scores[5] - 4.5f) < 0.05f,
                "shortlist+supp penalized score mismatch: " + std::to_string(got_scores[5]));

        // b=1 (col=steps): 45009 (2.4) > 17 (2.0) > 230019 (1.95) > 1024 (1.8)
        const int off1 = steps * 16;
        require(got_ids[off1 + 0] == 45009, "shortlist+supp b=1 rank 0 expected 45009, got " +
                                                std::to_string(got_ids[off1 + 0]));
        require(got_ids[off1 + 1] == 17, "shortlist+supp b=1 rank 1 expected 17, got " +
                                             std::to_string(got_ids[off1 + 1]));
        require(got_ids[off1 + 2] == 230019, "shortlist+supp b=1 rank 2 expected 230019, got " +
                                                 std::to_string(got_ids[off1 + 2]));
        require(got_ids[off1 + 3] == 1024, "shortlist+supp b=1 rank 3 expected 1024, got " +
                                               std::to_string(got_ids[off1 + 3]));
    }
    std::cout << "[PASS] test_shortlist_and_supplement (64K FP8 + 512 supplement + penalties)\n";
}

} // namespace

int main() {
    try {
        int count        = 0;
        const auto error = cudaGetDeviceCount(&count);
        if (error == cudaErrorNoDevice || error == cudaErrorInsufficientDriver ||
            (error == cudaSuccess && count == 0)) {
            std::cout << "SKIP: no usable CUDA device\n";
            return 77;
        }
        CUDA_CHECK(error);
        DeviceContext device(0);
        test_bf16_to_fp8_row_quantize(device);
        test_bf16_to_q8_g32_fp16_quantize(device);
        test_conv_and_combine(device);
        test_embed_pack_penalty_merge(device);
        test_t1_select_and_conditional_graph(device);
        check_attention_mode(device, /*is_fp8=*/false, kDmtpSwaSlots,
                             dmtp_attention_splits(false, 3), {37, 2055, 2500}, {1, 0, 1});
        check_attention_mode(device, /*is_fp8=*/true, kDmtpSwaSlots,
                             dmtp_attention_splits(false, 3), {37, 2055, 2500}, {1, 0, 1});
        check_attention_mode(device, /*is_fp8=*/true, kDmtpFullSlots,
                             dmtp_attention_splits(true, 2), {129, 16500}, {1, 1});
        test_shortlist_and_supplement(device);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ninfer_dmtp_test failed: " << e.what() << "\n";
        return 1;
    }
}
