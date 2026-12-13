#include "models/qwen4/execution/dmtp_weights.h"

#include "ninfer/ops/dmtp.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ninfer::models::qwen4::execution {
namespace {

using nlohmann::json;

constexpr std::uint64_t kAlign = 256;
constexpr std::uint64_t align_up(std::uint64_t v) noexcept { return (v + kAlign - 1) & ~(kAlign - 1); }

struct SafetensorsEntry {
    std::filesystem::path file;
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::uint64_t file_offset = 0;
    std::uint64_t byte_length = 0;

    [[nodiscard]] std::int64_t numel() const noexcept {
        std::int64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
};

class SafetensorsDir {
public:
    explicit SafetensorsDir(const std::filesystem::path& dir) {
        const auto index_path  = dir / "model.safetensors.index.json";
        const auto single_path = dir / "model.safetensors";
        std::vector<std::filesystem::path> files;
        if (std::filesystem::exists(index_path)) {
            std::ifstream in(index_path);
            if (!in) throw std::runtime_error("dmtp: cannot open " + index_path.string());
            const json idx = json::parse(in);
            std::unordered_map<std::string, bool> seen;
            for (const auto& [name, fname] : idx.at("weight_map").items()) {
                const auto f = fname.get<std::string>();
                if (seen.emplace(f, true).second) files.push_back(dir / f);
            }
        } else if (std::filesystem::exists(single_path)) {
            files.push_back(single_path);
        } else {
            for (const auto& entry : std::filesystem::directory_iterator(dir)) {
                if (entry.is_regular_file() && entry.path().extension() == ".safetensors")
                    files.push_back(entry.path());
            }
            std::ranges::sort(files);
        }
        if (files.empty())
            throw std::runtime_error("dmtp: no .safetensors files found in " + dir.string());
        for (const auto& path : files) parse_file(path);
    }

    void read_bf16_concat(const std::vector<std::string>& names, std::int64_t expected_elems,
                          std::uint16_t* dst) const {
        std::int64_t done = 0;
        for (const auto& name : names) {
            const auto it = entries_.find(name);
            if (it == entries_.end())
                throw std::runtime_error("dmtp: missing tensor " + name);
            const auto& e = it->second;
            if (e.dtype != "BF16")
                throw std::runtime_error("dmtp: expected BF16 tensor for " + name + ", got " +
                                         e.dtype);
            const std::int64_t elems = e.numel();
            if (done + elems > expected_elems ||
                e.byte_length != static_cast<std::uint64_t>(elems) * sizeof(std::uint16_t)) {
                throw std::runtime_error("dmtp: element count mismatch for " + name);
            }
            std::ifstream in(e.file, std::ios::binary);
            if (!in) throw std::runtime_error("dmtp: cannot open " + e.file.string());
            in.seekg(static_cast<std::streamoff>(e.file_offset));
            in.read(reinterpret_cast<char*>(dst + done), static_cast<std::streamsize>(e.byte_length));
            if (!in) throw std::runtime_error("dmtp: short read on " + name);
            done += elems;
        }
        if (done != expected_elems)
            throw std::runtime_error("dmtp: total element count mismatch for " + names.front());
    }

private:
    void parse_file(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("dmtp: cannot open " + path.string());
        std::uint64_t header_len = 0;
        in.read(reinterpret_cast<char*>(&header_len), sizeof(header_len));
        if (!in || header_len == 0 || header_len > (256ULL << 20))
            throw std::runtime_error("dmtp: invalid safetensors header in " + path.string());
        std::string header_str(header_len, '\0');
        in.read(header_str.data(), static_cast<std::streamsize>(header_len));
        if (!in) throw std::runtime_error("dmtp: truncated safetensors header in " + path.string());
        const json hdr = json::parse(header_str);
        const std::uint64_t data_base = 8 + header_len;
        for (const auto& [name, meta] : hdr.items()) {
            if (name == "__metadata__") continue;
            const auto& offsets = meta.at("data_offsets");
            const auto begin    = offsets.at(0).get<std::uint64_t>();
            const auto end      = offsets.at(1).get<std::uint64_t>();
            if (end < begin) throw std::runtime_error("dmtp: invalid data_offsets for " + name);
            entries_.emplace(
                name, SafetensorsEntry{path, meta.at("dtype").get<std::string>(),
                                       meta.at("shape").get<std::vector<std::int64_t>>(),
                                       data_base + begin, end - begin});
        }
    }

    std::unordered_map<std::string, SafetensorsEntry> entries_;
};

void validate_dmtp_config(const std::filesystem::path& dir) {
    const auto path = dir / "config.json";
    std::ifstream in(path);
    if (!in) throw std::runtime_error("dmtp: cannot open " + path.string());
    const json j  = json::parse(in);
    const json& d = j.at("dflash_config");
    const auto expect = [](std::int64_t got, std::int64_t want, const char* field) {
        if (got != want)
            throw std::runtime_error(std::string("dmtp: ") + field + " is " + std::to_string(got) +
                                     ", expected " + std::to_string(want));
    };
    expect(j.at("hidden_size").get<std::int64_t>(), ops::kDmtpHidden, "hidden_size");
    expect(j.at("num_hidden_layers").get<std::int64_t>(), ops::kDmtpLayers, "num_hidden_layers");
    expect(j.at("intermediate_size").get<std::int64_t>(), ops::kDmtpInter, "intermediate_size");
    expect(j.at("num_attention_heads").get<std::int64_t>(), ops::kDmtpQHeads, "num_attention_heads");
    expect(j.at("num_key_value_heads").get<std::int64_t>(), ops::kDmtpKvHeads,
           "num_key_value_heads");
    expect(j.at("head_dim").get<std::int64_t>(), ops::kDmtpHeadDim, "head_dim");
    expect(j.at("sliding_window").get<std::int64_t>(), ops::kDmtpSwaSlots + 1, "sliding_window");
    expect(d.at("block_size").get<std::int64_t>(), ops::kDmtpBlock, "block_size");
    expect(d.at("mask_token_id").get<std::int64_t>(), ops::kDmtpMaskBase, "mask_token_id");
    expect(d.value("hc_count", 0), 4, "hc_count");
    if (!d.value("use_hc", false)) throw std::runtime_error("dmtp: use_hc must be true");
    if (std::abs(j.value("rope_theta", 0.0) - 1e7) > 1.0)
        throw std::runtime_error("dmtp: rope_theta must be 1e7");
    if (std::abs(j.value("rms_norm_eps", 0.0) - 1e-6) > 1e-9)
        throw std::runtime_error("dmtp: rms_norm_eps must be 1e-6");
    if (j.value("is_causal", true)) throw std::runtime_error("dmtp: is_causal must be false");
    const auto tids = d.at("target_layer_ids").get<std::vector<std::int32_t>>();
    if (tids != std::vector<std::int32_t>{0, 10, 20, 30, 39})
        throw std::runtime_error("dmtp: target_layer_ids must be [0, 10, 20, 30, 39]");
    const auto types = j.at("layer_types").get<std::vector<std::string>>();
    if (types.size() != static_cast<std::size_t>(ops::kDmtpLayers))
        throw std::runtime_error("dmtp: layer_types size mismatch");
    for (int l = 0; l < ops::kDmtpLayers; ++l) {
        const char* want = l + 1 < ops::kDmtpLayers ? "sliding_attention" : "full_attention";
        if (types[static_cast<std::size_t>(l)] != want)
            throw std::runtime_error("dmtp: layer_types must be 4 sliding + 1 full");
    }
}

Weight make_fp8_weight(Device dev, void* base, std::uint64_t scale_offset, std::uint64_t total_bytes,
                       std::int32_t n, std::int32_t k) {
    Weight w{};
    w.device          = dev;
    w.payload         = base;
    w.payload_bytes   = total_bytes;
    w.qtype           = QType::FP8_E4M3FN_ROW_BF16;
    w.group_size      = static_cast<std::uint32_t>(k);
    w.shape[0]        = n;
    w.shape[1]        = k;
    w.padded_shape[0] = n;
    w.padded_shape[1] = k;
    w.ndim            = 2;
    w.qdata           = base;
    w.scales          = static_cast<std::byte*>(base) + scale_offset;
    w.n               = n;
    w.k               = k;
    w.group           = k;
    w.layout          = QuantLayout::RowScale;
    w.scale_dtype     = DType::BF16;
    w.scale_ne[0]     = n;
    const std::int64_t scale_stride = static_cast<std::int64_t>(n) * 2;
    w.scale_nb[0]     = 2;
    w.scale_nb[1]     = scale_stride;
    w.scale_nb[2]     = scale_stride;
    w.scale_nb[3]     = scale_stride;
    return w;
}

Weight make_q8_g32_weight(Device dev, void* base, std::uint64_t scale_offset,
                          std::uint64_t total_bytes, std::int32_t n, std::int32_t k) {
    Weight w{};
    w.device          = dev;
    w.payload         = base;
    w.payload_bytes   = total_bytes;
    w.qtype           = QType::Q8_G32_FP16;
    w.group_size      = 32;
    w.shape[0]        = n;
    w.shape[1]        = k;
    w.padded_shape[0] = n;
    w.padded_shape[1] = k;
    w.ndim            = 2;
    w.qdata           = base;
    w.scales          = static_cast<std::byte*>(base) + scale_offset;
    w.n               = n;
    w.k               = k;
    w.group           = 32;
    w.layout          = QuantLayout::RowSplit;
    w.scale_dtype     = DType::FP16;
    w.scale_ne[0]     = k / 32;
    w.scale_ne[1]     = n;
    return w;
}

Weight make_bf16_weight(Device dev, void* data, std::int32_t n, std::int32_t k) {
    Weight w{};
    w.device          = dev;
    w.payload         = data;
    w.payload_bytes   = static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(k) * 2;
    w.qtype           = QType::BF16;
    w.shape[0]        = n;
    w.shape[1]        = k;
    w.padded_shape[0] = n;
    w.padded_shape[1] = k;
    w.ndim            = 2;
    w.qdata           = data;
    w.n               = n;
    w.k               = k;
    w.layout          = QuantLayout::Contiguous;
    return w;
}

enum class ItemKind { Fp8Single, Q8Codebook, Bf16Single, Bf16Weight, Bf16Tensor };

struct PlanItem {
    ItemKind kind;
    std::int32_t n = 0;
    std::int32_t k = 0;
    std::vector<std::int32_t> tensor_shape;
    std::vector<std::string> srcs;
    std::uint64_t off          = 0;
    std::uint64_t scale_rel    = 0;
    std::uint64_t payload_size = 0;
    void* dst                  = nullptr;
};

struct LayoutPlan {
    std::vector<PlanItem> items;
    std::uint64_t fp8_bytes  = 0;
    std::uint64_t bf16_bytes = 0;
};

LayoutPlan build_plan(DmtpWeights* w, std::int32_t vocab_size) {
    LayoutPlan plan;
    auto take = [](std::uint64_t& cur, std::uint64_t bytes) {
        const std::uint64_t off = align_up(cur);
        cur                     = off + bytes;
        return off;
    };
    auto add_fp8 = [&](ops::SingleProjectionWeight* dst, std::int32_t n, std::int32_t k,
                       std::vector<std::string> srcs) {
        const std::uint64_t code_bytes = static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(k);
        const std::uint64_t scale_rel  = align_up(code_bytes);
        const std::uint64_t total      = scale_rel + static_cast<std::uint64_t>(n) * 2;
        PlanItem it{ItemKind::Fp8Single, n, k, {}, std::move(srcs)};
        it.off          = take(plan.fp8_bytes, total);
        it.scale_rel    = scale_rel;
        it.payload_size = total;
        it.dst          = dst;
        plan.items.push_back(std::move(it));
    };
    auto add_q8_codebook = [&](Weight* dst, std::int32_t n, std::int32_t k, std::string src) {
        const std::uint64_t code_bytes = static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(k);
        const std::uint64_t scale_rel  = align_up(code_bytes);
        const std::uint64_t scale_bytes =
            static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(k / 32) * 2;
        const std::uint64_t total = scale_rel + scale_bytes;
        PlanItem it{ItemKind::Q8Codebook, n, k, {}, {std::move(src)}};
        it.off          = take(plan.fp8_bytes, total);
        it.scale_rel    = scale_rel;
        it.payload_size = total;
        it.dst          = dst;
        plan.items.push_back(std::move(it));
    };
    auto add_bf16_single = [&](ops::SingleProjectionWeight* dst, std::int32_t n, std::int32_t k,
                               std::string src) {
        PlanItem it{ItemKind::Bf16Single, n, k, {}, {std::move(src)}};
        it.off = take(plan.bf16_bytes, static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(k) * 2);
        it.dst = dst;
        plan.items.push_back(std::move(it));
    };
    auto add_bf16_weight = [&](Weight* dst, std::int32_t n, std::int32_t k, std::string src) {
        PlanItem it{ItemKind::Bf16Weight, n, k, {}, {std::move(src)}};
        it.off = take(plan.bf16_bytes, static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(k) * 2);
        it.dst = dst;
        plan.items.push_back(std::move(it));
    };
    auto add_bf16_tensor = [&](Tensor* dst, std::vector<std::int32_t> shape, std::string src) {
        std::int64_t elems = 1;
        for (auto d : shape) elems *= d;
        PlanItem it{ItemKind::Bf16Tensor, static_cast<std::int32_t>(elems), 1, std::move(shape),
                    {std::move(src)}};
        it.off = take(plan.bf16_bytes, static_cast<std::uint64_t>(elems) * 2);
        it.dst = dst;
        plan.items.push_back(std::move(it));
    };

    constexpr std::int32_t H = ops::kDmtpHidden;
    constexpr std::int32_t S = 4;
    constexpr std::int32_t R = 256;

    auto add_hc = [&](DmtpHcParameters* hc, const std::string& p) {
        ops::HcFp8MixWeights* fp8 = nullptr;
        if (hc) fp8 = &hc->mix.emplace<ops::HcFp8MixWeights>();
        add_bf16_tensor(hc ? &hc->norm : nullptr, {H, S}, p + ".hc_norm.weight");
        add_fp8(fp8 ? &fp8->down : nullptr, R, S * H, {p + ".input_mix_weight_down.weight"});
        add_fp8(fp8 ? &fp8->up : nullptr, S * H, R, {p + ".input_mix_weight_up.weight"});
        add_bf16_weight(fp8 ? &fp8->injection : nullptr, S, S * H,
                        p + ".block_inject_weight.weight");
    };

    add_fp8(w ? &w->fc : nullptr, H, ops::kDmtpTaps * H, {"fc.weight"});
    add_bf16_tensor(w ? &w->hidden_norm : nullptr, {H}, "hidden_norm.weight");
    {
        ops::HcFp8FinalMixWeights* fp8 = nullptr;
        if (w) fp8 = &w->hc_mixer.mix.emplace<ops::HcFp8FinalMixWeights>();
        add_bf16_tensor(w ? &w->hc_mixer.norm : nullptr, {H, S}, "hc_mixer.hc_norm.weight");
        add_fp8(fp8 ? &fp8->down : nullptr, R, S * H, {"hc_mixer.input_mix_weight_down.weight"});
        add_fp8(fp8 ? &fp8->up : nullptr, S * H, R, {"hc_mixer.input_mix_weight_up.weight"});
    }
    for (int l = 0; l < ops::kDmtpLayers; ++l) {
        DmtpLayerParameters* L = w ? &w->layers[static_cast<std::size_t>(l)] : nullptr;
        const std::string p    = "layers." + std::to_string(l) + ".";
        add_hc(L ? &L->attn_hc : nullptr, p + "attn_hc");
        add_hc(L ? &L->mlp_hc : nullptr, p + "mlp_hc");
        add_bf16_tensor(L ? &L->attention_conv.base_kernel : nullptr, {H, 2, 2},
                        p + "attention_conv.base_kernel");
        add_fp8(L ? &L->attention_conv.proj : nullptr, 512, H,
                {p + "attention_conv.kernel_projection.weight"});
        add_bf16_tensor(L ? &L->mlp_conv.base_kernel : nullptr, {H, 2, 2},
                        p + "mlp_conv.base_kernel");
        add_fp8(L ? &L->mlp_conv.proj : nullptr, 512, H, {p + "mlp_conv.kernel_projection.weight"});
        add_fp8(L ? &L->qkvg : nullptr, ops::kDmtpQkvgRows, H,
                {p + "self_attn.q_proj.weight", p + "self_attn.output_gate_proj.weight",
                 p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"});
        add_bf16_tensor(L ? &L->q_norm : nullptr, {ops::kDmtpHeadDim}, p + "self_attn.q_norm.weight");
        add_bf16_tensor(L ? &L->k_norm : nullptr, {ops::kDmtpHeadDim}, p + "self_attn.k_norm.weight");
        add_fp8(L ? &L->o_proj : nullptr, H, ops::kDmtpQDim, {p + "self_attn.o_proj.weight"});
        add_fp8(L ? &L->gate_up : nullptr, 2 * ops::kDmtpInter, H,
                {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"});
        add_fp8(L ? &L->down_proj : nullptr, H, ops::kDmtpInter, {p + "mlp.down_proj.weight"});
    }
    add_bf16_tensor(w ? &w->conditioner.norm : nullptr, {H}, "mtp_prefix_conditioner.norm.weight");
    add_bf16_single(w ? &w->conditioner.down : nullptr, R, H,
                    "mtp_prefix_conditioner.down_proj.weight");
    add_bf16_single(w ? &w->conditioner.proj : nullptr, H, R,
                    "mtp_prefix_conditioner.proj.weight");
    add_bf16_single(w ? &w->selector.hidden_projection : nullptr, R, H,
                    "candidate_selector.hidden_projection.weight");
    add_q8_codebook(w ? &w->selector.predecessor_codebook : nullptr, vocab_size, R,
                    "candidate_selector.predecessor_codebook");
    add_q8_codebook(w ? &w->selector.successor_codebook : nullptr, vocab_size, R,
                    "candidate_selector.successor_codebook");

    plan.fp8_bytes  = align_up(plan.fp8_bytes);
    plan.bf16_bytes = align_up(plan.bf16_bytes);
    return plan;
}

} // namespace

std::size_t DmtpWeights::estimate_vram_bytes(const std::filesystem::path& dir,
                                             std::int32_t vocab_size,
                                             std::int32_t shortlist_rows) {
    validate_dmtp_config(dir);
    const auto plan = build_plan(nullptr, vocab_size);
    std::uint64_t shortlist_bytes = 0;
    if (shortlist_rows > 0) {
        const std::uint64_t codes =
            align_up(static_cast<std::uint64_t>(shortlist_rows) * ops::kDmtpHidden);
        const std::uint64_t scales =
            align_up(static_cast<std::uint64_t>(shortlist_rows) * sizeof(std::uint16_t));
        const std::uint64_t ids =
            align_up(static_cast<std::uint64_t>(shortlist_rows) * sizeof(std::int32_t));
        shortlist_bytes = codes + scales + ids;
    }
    return static_cast<std::size_t>(plan.fp8_bytes + plan.bf16_bytes + shortlist_bytes);
}

std::shared_ptr<const DmtpWeights>
DmtpWeights::load(const std::filesystem::path& dir, std::int32_t vocab_size,
                  DeviceContext& device, const Weight* full_head,
                  std::span<const std::int32_t> shortlist_ids, std::int32_t public_tokens) {
    validate_dmtp_config(dir);
    SafetensorsDir sf(dir);
    auto weights = std::make_shared<DmtpWeights>();
    auto plan    = build_plan(weights.get(), vocab_size);

    weights->fp8_storage  = DeviceBuffer(device.device(), plan.fp8_bytes);
    weights->bf16_storage = DeviceBuffer(device.device(), plan.bf16_bytes);
    auto* fp8_base        = static_cast<std::byte*>(weights->fp8_storage.data());
    auto* bf16_base       = static_cast<std::byte*>(weights->bf16_storage.data());

    constexpr std::int32_t kCodebookChunkRows = 16384;
    std::size_t max_stage_elems               = 0;
    for (const auto& it : plan.items) {
        const std::size_t elems =
            it.kind == ItemKind::Q8Codebook
                ? static_cast<std::size_t>(std::min(it.n, kCodebookChunkRows)) *
                      static_cast<std::size_t>(it.k)
                : static_cast<std::size_t>(it.n) * static_cast<std::size_t>(it.k);
        max_stage_elems = std::max(max_stage_elems, elems);
    }
    DeviceBuffer d_stage(device.device(), max_stage_elems * sizeof(std::uint16_t));
    std::vector<std::uint16_t> host;

    for (const auto& it : plan.items) {
        const std::int64_t elems = static_cast<std::int64_t>(it.n) * it.k;
        host.resize(static_cast<std::size_t>(elems));
        sf.read_bf16_concat(it.srcs, elems, host.data());
        const std::size_t bytes = static_cast<std::size_t>(elems) * sizeof(std::uint16_t);

        switch (it.kind) {
        case ItemKind::Fp8Single: {
            CUDA_CHECK(cudaMemcpyAsync(d_stage.data(), host.data(), bytes, cudaMemcpyHostToDevice,
                                       device.stream()));
            Tensor src(d_stage.data(), device.device(), DType::BF16, {it.k, it.n});
            void* base   = fp8_base + it.off;
            void* scales = fp8_base + it.off + it.scale_rel;
            ops::bf16_to_fp8_row_quantize(src, base, scales, device.execution_view());
            auto* dst   = static_cast<ops::SingleProjectionWeight*>(it.dst);
            dst->weight = make_fp8_weight(device.device(), base, it.scale_rel, it.payload_size,
                                          it.n, it.k);
            dst->policy = ops::LinearPolicy::AllowA8;
            break;
        }
        case ItemKind::Q8Codebook: {
            auto* codes_base  = fp8_base + it.off;
            auto* scales_base = fp8_base + it.off + it.scale_rel;
            const std::size_t groups = static_cast<std::size_t>(it.k / 32);
            for (std::int32_t row0 = 0; row0 < it.n; row0 += kCodebookChunkRows) {
                const std::int32_t rows = std::min(kCodebookChunkRows, it.n - row0);
                const std::size_t chunk_bytes =
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(it.k) *
                    sizeof(std::uint16_t);
                CUDA_CHECK(cudaMemcpyAsync(d_stage.data(),
                                           host.data() + static_cast<std::size_t>(row0) *
                                                             static_cast<std::size_t>(it.k),
                                           chunk_bytes, cudaMemcpyHostToDevice, device.stream()));
                Tensor src(d_stage.data(), device.device(), DType::BF16, {it.k, rows});
                ops::bf16_to_q8_g32_fp16_quantize(
                    src, codes_base + static_cast<std::size_t>(row0) * static_cast<std::size_t>(it.k),
                    scales_base + static_cast<std::size_t>(row0) * groups * sizeof(std::uint16_t),
                    device.execution_view());
                device.synchronize();
            }
            *static_cast<Weight*>(it.dst) = make_q8_g32_weight(
                device.device(), codes_base, it.scale_rel, it.payload_size, it.n, it.k);
            break;
        }
        case ItemKind::Bf16Single: {
            void* base = bf16_base + it.off;
            CUDA_CHECK(cudaMemcpyAsync(base, host.data(), bytes, cudaMemcpyHostToDevice,
                                       device.stream()));
            auto* dst   = static_cast<ops::SingleProjectionWeight*>(it.dst);
            dst->weight = make_bf16_weight(device.device(), base, it.n, it.k);
            dst->policy = ops::LinearPolicy::A16Only;
            break;
        }
        case ItemKind::Bf16Weight: {
            void* base = bf16_base + it.off;
            CUDA_CHECK(cudaMemcpyAsync(base, host.data(), bytes, cudaMemcpyHostToDevice,
                                       device.stream()));
            *static_cast<Weight*>(it.dst) = make_bf16_weight(device.device(), base, it.n, it.k);
            break;
        }
        case ItemKind::Bf16Tensor: {
            void* base = bf16_base + it.off;
            CUDA_CHECK(cudaMemcpyAsync(base, host.data(), bytes, cudaMemcpyHostToDevice,
                                       device.stream()));
            Tensor t;
            if (it.tensor_shape.size() == 1)
                t = Tensor(base, device.device(), DType::BF16, {it.tensor_shape[0]});
            else if (it.tensor_shape.size() == 2)
                t = Tensor(base, device.device(), DType::BF16,
                           {it.tensor_shape[0], it.tensor_shape[1]});
            else
                t = Tensor(base, device.device(), DType::BF16,
                           {it.tensor_shape[0], it.tensor_shape[1], it.tensor_shape[2]});
            *static_cast<Tensor*>(it.dst) = t;
            break;
        }
        }
        // Synchronize before reusing host/d_stage for the next matrix so async H2D never aliases.
        device.synchronize();
    }
    // Slice ctx_kv directly from the trailing [k_proj | v_proj] rows of qkvg (zero extra VRAM).
    for (int l = 0; l < ops::kDmtpLayers; ++l) {
        auto& L                     = weights->layers[static_cast<std::size_t>(l)];
        const Weight& qkvg          = L.qkvg.weight;
        constexpr std::int32_t row0 = 2 * ops::kDmtpQDim;
        constexpr std::int32_t rows = 2 * ops::kDmtpKvDim;
        constexpr std::int32_t H    = ops::kDmtpHidden;
        Weight kv                   = qkvg;
        kv.n                        = rows;
        kv.shape[0]                 = rows;
        kv.padded_shape[0]          = rows;
        kv.scale_ne[0]              = rows;
        kv.qdata  = static_cast<const std::byte*>(qkvg.qdata) + static_cast<std::size_t>(row0) * H;
        kv.scales = static_cast<const std::byte*>(qkvg.scales) + static_cast<std::size_t>(row0) * 2;
        kv.scale_nb[1]              = static_cast<std::int64_t>(rows) * 2;
        kv.scale_nb[2]              = kv.scale_nb[1];
        kv.scale_nb[3]              = kv.scale_nb[1];
        L.ctx_kv.weight             = kv;
        L.ctx_kv.policy             = ops::LinearPolicy::AllowA8;
    }
    if (full_head && !shortlist_ids.empty() && full_head->qtype == QType::FP8_E4M3FN_ROW_BF16 &&
        full_head->k == ops::kDmtpHidden &&
        (shortlist_ids.size() == 32768 || shortlist_ids.size() == 49152 ||
         shortlist_ids.size() == 65536)) {
        const auto rows = static_cast<std::int32_t>(shortlist_ids.size());
        const std::uint64_t codes_bytes =
            align_up(static_cast<std::uint64_t>(rows) * ops::kDmtpHidden);
        const std::uint64_t scales_bytes =
            align_up(static_cast<std::uint64_t>(rows) * sizeof(std::uint16_t));
        const std::uint64_t ids_bytes =
            align_up(static_cast<std::uint64_t>(rows) * sizeof(std::int32_t));
        weights->shortlist_storage =
            DeviceBuffer(device.device(), codes_bytes + scales_bytes + ids_bytes);
        auto* base        = static_cast<std::byte*>(weights->shortlist_storage.data());
        void* dst_codes   = base;
        void* dst_scales  = base + codes_bytes;
        void* dst_id_map  = base + codes_bytes + scales_bytes;
        CUDA_CHECK(cudaMemcpyAsync(dst_id_map, shortlist_ids.data(),
                                   shortlist_ids.size() * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream()));
        weights->shortlist_id_map = Tensor(dst_id_map, device.device(), DType::I32, {rows});
        ops::dmtp_gather_fp8_rows(full_head->qdata, full_head->scales, full_head->k,
                                  weights->shortlist_id_map, dst_codes, dst_scales,
                                  device.execution_view());
        device.synchronize();
        weights->shortlist_head =
            make_fp8_weight(device.device(), dst_codes, codes_bytes, codes_bytes + scales_bytes,
                            rows, ops::kDmtpHidden);
        const std::int32_t domain = public_tokens > 0 ? public_tokens : vocab_size;
        weights->in_shortlist.assign(static_cast<std::size_t>(domain), 0);
        for (const std::int32_t id : shortlist_ids) {
            if (id >= 0 && id < domain) weights->in_shortlist[static_cast<std::size_t>(id)] = 1;
        }
    }
    return weights;
}

} // namespace ninfer::models::qwen4::execution
