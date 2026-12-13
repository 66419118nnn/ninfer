#include "models/qwen4/startup.h"
#include "models/qwen4/execution/dmtp_weights.h"
#include "core/nf4.h"
#include "core/platform.h"
#include "models/qwen4/ple/placement.h"
#include "models/common/bindings.h"
#include "models/common/frontend/digest.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <nlohmann/json.hpp>

#if NINFER_ENABLE_DISTRIBUTED
#    include "models/qwen4/parallel/startup.h"
#endif

namespace ninfer::models::qwen4 {
namespace {

bool decode_utf8_next(std::string_view s, std::size_t& i, std::uint32_t& cp) noexcept {
    const auto b0 = static_cast<unsigned char>(s[i]);
    if (b0 < 0x80U) {
        cp = b0;
        ++i;
        return true;
    }
    if ((b0 & 0xE0U) == 0xC0U && i + 1 < s.size()) {
        const auto b1 = static_cast<unsigned char>(s[i + 1]);
        if ((b1 & 0xC0U) != 0x80U) {
            ++i;
            return false;
        }
        cp = ((b0 & 0x1FU) << 6) | (b1 & 0x3FU);
        i += 2;
        return true;
    }
    if ((b0 & 0xF0U) == 0xE0U && i + 2 < s.size()) {
        const auto b1 = static_cast<unsigned char>(s[i + 1]);
        const auto b2 = static_cast<unsigned char>(s[i + 2]);
        if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U) {
            ++i;
            return false;
        }
        cp = ((b0 & 0x0FU) << 12) | ((b1 & 0x3FU) << 6) | (b2 & 0x3FU);
        i += 3;
        return true;
    }
    if ((b0 & 0xF8U) == 0xF0U && i + 3 < s.size()) {
        const auto b1 = static_cast<unsigned char>(s[i + 1]);
        const auto b2 = static_cast<unsigned char>(s[i + 2]);
        const auto b3 = static_cast<unsigned char>(s[i + 3]);
        if ((b1 & 0xC0U) != 0x80U || (b2 & 0xC0U) != 0x80U || (b3 & 0xC0U) != 0x80U) {
            ++i;
            return false;
        }
        cp = ((b0 & 0x07U) << 18) | ((b1 & 0x3FU) << 12) | ((b2 & 0x3FU) << 6) | (b3 & 0x3FU);
        i += 4;
        return true;
    }
    ++i;
    return false;
}

std::vector<std::int32_t> build_bilingual_dmtp_shortlist(const ModelDefinition& def,
                                                         std::int32_t public_tokens,
                                                         std::int32_t target_rows) {
    if (target_rows <= 0 || public_tokens < target_rows) return {};
    const auto& res = def.resources().text;
    if (res.tokenizer_json.empty() || res.tokenizer_config_json.empty()) return {};
    const text::Tokenizer tok({res.tokenizer_json, res.tokenizer_config_json});

    std::vector<std::uint8_t> chosen(static_cast<std::size_t>(public_tokens), 0);
    std::vector<std::int32_t> specials, base_ids, cjk_ids;
    specials.reserve(64);
    base_ids.reserve(40000);
    cjk_ids.reserve(60000);

    for (std::int32_t id = 0; id < public_tokens; ++id) {
        if (!tok.is_valid_token(id)) continue;
        if (id >= 248044 || tok.is_special_token(id)) {
            if (static_cast<std::int32_t>(specials.size()) < 64) specials.push_back(id);
            continue;
        }
        const auto view = tok.decoded_token(id);
        bool has_cjk    = false;
        bool has_other  = false;
        for (std::size_t i = 0; i < view.bytes.size();) {
            std::uint32_t cp = 0;
            if (!decode_utf8_next(view.bytes, i, cp)) continue;
            if ((cp >= 0x4E00U && cp <= 0x9FFFU) || (cp >= 0x3400U && cp <= 0x4DBFU) ||
                (cp >= 0x3000U && cp <= 0x303FU) || (cp >= 0xFF00U && cp <= 0xFFEFU)) {
                has_cjk = true;
            } else if ((cp >= 0x0400U && cp <= 0x052FU) || (cp >= 0x0600U && cp <= 0x06FFU) ||
                       (cp >= 0x0900U && cp <= 0x0E7FU) || (cp >= 0x1100U && cp <= 0x11FFU) ||
                       (cp >= 0x3040U && cp <= 0x30FFU) || (cp >= 0xAC00U && cp <= 0xD7AFU)) {
                has_other = true;
            }
        }
        if (has_cjk)
            cjk_ids.push_back(id);
        else if (!has_other)
            base_ids.push_back(id);
    }

    std::vector<std::int32_t> out;
    out.reserve(static_cast<std::size_t>(target_rows));
    const auto add = [&](std::int32_t id) {
        if (id < 0 || id >= public_tokens || chosen[static_cast<std::size_t>(id)]) return;
        chosen[static_cast<std::size_t>(id)] = 1;
        out.push_back(id);
    };
    for (const auto id : specials) add(id);
    const std::int32_t base_budget = std::min<std::int32_t>(32000, target_rows / 2);
    for (std::size_t i = 0; i < base_ids.size() && static_cast<std::int32_t>(i) < base_budget; ++i)
        add(base_ids[i]);
    for (const auto id : cjk_ids) {
        if (static_cast<std::int32_t>(out.size()) >= target_rows) break;
        add(id);
    }
    for (const auto id : base_ids) {
        if (static_cast<std::int32_t>(out.size()) >= target_rows) break;
        add(id);
    }
    for (std::int32_t id = 0;
         id < public_tokens && static_cast<std::int32_t>(out.size()) < target_rows; ++id) {
        add(id);
    }
    std::ranges::sort(out);
    return out;
}

bool supports_dmtp_shortlist(const execution::ModelProfile& profile) noexcept {
    return profile.config.dmtp && profile.mtp &&
           profile.mtp->head.qtype == QType::FP8_E4M3FN_ROW_BF16 &&
           profile.mtp->head.k == ops::kDmtpHidden &&
           profile.mtp->head.n == 248320 &&
           profile.public_tokens >= static_cast<std::uint32_t>(ops::kDmtpShortlistSize);
}

} // namespace

Startup::Startup(const artifact::Reader& definition_source, const artifact::Reader& rank_source,
                 const EngineOptions& options, Device device)
    : reader_(rank_source), definition_(read_definition(definition_source, load_options(options))) {
    if (options.deployment) {
        const auto parallel = plan_parallel(*definition_, *options.deployment);
        if (parallel.ranks.size() != 1)
            throw std::invalid_argument("Qwen4 distributed generation is not implemented");
    }
    batches_      = std::make_shared<const BatchExecutionPlan>(make_batch_execution_spec(
        options.max_concurrency, 1,
        options.use_cuda_graph && options.purpose == EnginePurpose::Generation));
    disk_profile_ = execution::describe_model(*definition_);
    auto resident = resolve_load(reader_, definition_, device);
    if (definition_->config().text.ple) {
        auto with_placement = [&](ple::Placement placement) {
            auto profile           = std::make_shared<execution::ModelProfile>(*disk_profile_);
            profile->ple_placement = placement;
            return profile;
        };
        if constexpr (NINFER_SHARED_PHYSICAL_MEMORY == 0) {
            host_profile_     = with_placement(ple::Placement::Host);
            host_table_bytes_ = ple::host::Table::memory_bytes(definition_->ple_parameters());
        }
        device_profile_  = with_placement(ple::Placement::Device);
        auto device_plan = resolve_load(reader_, definition_, device, {}, ple::Placement::Device);
        device_table_bytes_ = device_plan.materialization().device_capacity_bytes -
                              resident.materialization().device_capacity_bytes +
                              definition_->ple_parameters().shards.size() * sizeof(Nf4Bf16Lut);
    }
    if (definition_->config().dmtp) {
        dmtp_path_         = options.speculative.dmtp_path;
        const std::int32_t shortlist_rows =
            supports_dmtp_shortlist(*disk_profile_) ? ops::kDmtpShortlistSize : 0;
        dmtp_weight_bytes_ = execution::DmtpWeights::estimate_vram_bytes(
            dmtp_path_, dimension(definition_->config().text.vocabulary), shortlist_rows);
    }
    placements_.push_back({WeightPlacement::Resident,
                           resident.materialization().device_capacity_bytes + dmtp_weight_bytes_,
                           resident.materialization().host_capacity_bytes});
    offload_ = describe_moe_plan(*disk_profile_, options.moe);
    if (offload_) {
        const auto host = resolve_load(reader_, definition_, device, Device::cpu());
        placements_.push_back({WeightPlacement::HostExperts,
                               host.materialization().device_capacity_bytes + dmtp_weight_bytes_,
                               host.materialization().host_capacity_bytes});
    }
}

std::optional<Startup::ExecutionPlan>
Startup::plan(DeviceContext& device, const EngineOptions& options, WeightPlacement placement,
              std::size_t available, std::size_t available_host_bytes,
              const ExecutionPreparation* materialized) const {
    if (options.ple_placement == PlePlacement::Host ||
        (materialized && materialized->ple_placement == ple::Placement::Host))
        ple::require_host_placement();
    const auto experts = placement == WeightPlacement::HostExperts ? offload_ : nullptr;
    if (placement == WeightPlacement::HostExperts && !experts) return {};

    const auto try_plan =
        [&](std::optional<ple::Placement> ple_placement) -> std::optional<ExecutionPlan> {
        const bool host      = ple_placement == ple::Placement::Host;
        const bool on_device = ple_placement == ple::Placement::Device;
        const bool on_disk   = ple_placement == ple::Placement::Disk;
        if (on_disk && !disk_table_)
            disk_table_ =
                std::make_shared<const ple::disk::Table>(reader_, definition_->ple_parameters());
        const auto charge = on_device && !materialized ? device_table_bytes_ : 0;
        if (charge > available) return {};
        auto planned =
            plan_execution(on_device ? device_profile_
                           : host    ? host_profile_
                                     : disk_profile_,
                           on_disk ? disk_table_->geometry() : ple::disk::TableGeometry{}, options,
                           batches_, device, available - charge, experts, true,
                           available_host_bytes, host && !materialized ? host_table_bytes_ : 0);
        if (!planned) return {};
        const auto capacity = planned->capacity;
        const auto chunk    = planned->shape.prefill_chunk;
        const auto moe      = planned->moe;
        return ExecutionPlan{std::move(*planned), capacity, placement, chunk, {moe, ple_placement}};
    };

    if (!definition_->config().text.ple) return try_plan(std::nullopt);
    if (materialized) return try_plan(materialized->ple_placement);
    switch (options.ple_placement) {
    case PlePlacement::Host:
        return try_plan(ple::Placement::Host);
    case PlePlacement::Disk:
        return try_plan(ple::Placement::Disk);
    case PlePlacement::Auto:
        if (placement == WeightPlacement::Resident)
            if (auto gpu = try_plan(ple::Placement::Device)) return gpu;
        if constexpr (NINFER_SHARED_PHYSICAL_MEMORY == 0) {
            try {
                if (auto host = try_plan(ple::Placement::Host)) return host;
            } catch (const ple::HostRamBudgetError&) {}
        }
        return try_plan(ple::Placement::Disk);
    }
    throw std::invalid_argument("invalid PLE placement policy");
}

std::unique_ptr<ModelShard> Startup::materialize(DeviceContext& device, const ExecutionPlan& plan,
                                                 const StartupObserver& observer) {
    const auto placement = plan.preparation.ple_placement;
    auto resolved        = resolve_load(
        reader_, definition_, device.device(),
        plan.placement == WeightPlacement::HostExperts ? Device::cpu() : device.device(), placement,
        placement == ple::Placement::Disk ? disk_table_ : nullptr);
    auto model = materialize_model(std::move(resolved), device, &observer);
    if (definition_->config().dmtp) {
        const bool use_shortlist = supports_dmtp_shortlist(*plan.sequence.profile);
        Weight full_head{};
        std::vector<std::int32_t> shortlist_ids;
        if (use_shortlist) {
            full_head     = native_weight(model->weight(definition_->weights().mtp->head).view);
            shortlist_ids = build_bilingual_dmtp_shortlist(
                *definition_, dimension(plan.sequence.profile->public_tokens),
                ops::kDmtpShortlistSize);
        }
        model->set_dmtp(execution::DmtpWeights::load(
            dmtp_path_, dimension(definition_->config().text.vocabulary), device,
            use_shortlist ? &full_head : nullptr, shortlist_ids,
            dimension(plan.sequence.profile->public_tokens)));
    }
    profile = plan.sequence.profile;
    return model;
}

void Startup::check_host_weight_budget(const EngineOptions& options, std::size_t weight_bytes,
                                       std::size_t available) const {
    if (options.ple_placement != PlePlacement::Host) return;
    ple::require_host_placement();
    if (definition_->config().text.ple)
        (void)ple::host_execution_budget(available, weight_bytes, host_table_bytes_);
}

void Startup::describe_load(LoadSummary& summary, const ModelShard& model) const {
    const auto& table = model.ple_table();
    if (const auto* host = std::get_if<ple::host::Table>(&table)) {
        summary.ple = PleLoadSummary{ResolvedPlePlacement::Host, host->memory_bytes()};
        summary.artifact_bytes_read += host->read_bytes();
        summary.host_object_count += model.definition().ple_parameters().shards.size();
    } else if (const auto* disk = std::get_if<std::shared_ptr<const ple::disk::Table>>(&table)) {
        std::uint64_t bytes = 0;
        for (const auto& shard : (*disk)->parameters().shards) bytes += shard.geometry.bytes;
        summary.ple = PleLoadSummary{ResolvedPlePlacement::Disk, bytes};
    } else if (const auto* device = std::get_if<DevicePleTable>(&table)) {
        std::uint64_t bytes = device->decode.size();
        for (const auto& shard : device->shards) bytes += shard.pages.bytes;
        summary.ple = PleLoadSummary{ResolvedPlePlacement::Device, bytes};
    }
}

#if NINFER_ENABLE_DISTRIBUTED
void describe_load(LoadSummary& summary, const ParallelStartup& startup) {
    if (!startup.definition()->config().text.ple) return;
    // All successfully prepared Qwen4 ranks jointly own disjoint Device PLE shards.
    std::uint64_t bytes = 0;
    for (const auto& shard : startup.definition()->ple_parameters().shards)
        bytes += shard.geometry.matrix_scale_offset + sizeof(Nf4Bf16Lut);
    summary.ple = PleLoadSummary{ResolvedPlePlacement::Device, bytes};
}
#endif

qwen::Frontend Startup::frontend(const EngineOptions& o) const {
    return create_frontend(*definition_, o);
}

qwen::Frontend create_frontend(const ModelDefinition& definition, const EngineOptions& o) {
    return qwen::make_frontend(definition.resources(),
                               {.chat_template_path       = o.chat_template_path,
                                .grammar_cache_bytes      = o.grammar_cache_bytes,
                                .vision_enabled           = o.enable_vision,
                                .max_context              = o.max_context,
                                .media_cache_bytes        = o.media_cache_bytes,
                                .media_live_bytes         = o.media_live_bytes,
                                .media_preprocess_threads = o.media_preprocess_threads},
                               qwen::default_sampling_defaults(definition.resources()));
}

std::unique_ptr<RankProgram> create_rank_program(const execution::Parameters& p,
                                                 qwen4::ExecutionPlan&& plan, DeviceContext& device,
                                                 const StartupObserver& observer,
                                                 GraphPreparationMode mode) {
    auto program = std::make_unique<RankProgram>(p, std::move(plan), device, observer);
    program->prepare_execution(mode);
    return program;
}

GraphPreparationPlan Startup::graph_plan(const EngineOptions& options,
                                         const ExecutionPreparation& preparation) const {
    return describe_graph_preparation(options, *batches_, preparation.experts.get(),
                                      preparation.ple_placement);
}

Startup::Calibration Startup::calibrate(const execution::Parameters& parameters,
                                        DeviceContext& device, const EngineOptions& options,
                                        const ExecutionPreparation& preparation) const {
    return calibrate_graphs(parameters, device, options, batches_, preparation.experts);
}

std::string prefill_signature(const ModelDefinition& model, const moe::Plan* moe,
                              std::uint32_t chunk) {
    using Json    = nlohmann::json;
    const auto& c = model.config().text;
    Json facts{
        {"implementation", "qwen4-eager-2"},
        {"chunk", chunk},
        {"hidden", c.hidden},
        {"vocabulary", c.vocabulary},
        {"hc", {c.hc.streams, c.hc.lowrank}},
        {"gdn", {c.gdn.key_heads, c.gdn.value_heads, c.gdn.key_dim, c.gdn.value_dim}},
        {"qsa",
         {c.qsa.query_heads, c.qsa.kv_heads, c.qsa.head_dim, c.qsa.compression,
          c.qsa.block_budget}},
        {"ffn", c.is_moe() ? "moe" : "dense"},
        {"output_gate_type", c.gdn.output_gate_type == GdnOutputGate::Sigmoid ? "sigmoid" : "silu"},
        {"ple", c.ple ? Json{c.ple->layer, c.ple->shards, c.ple->rows_per_shard, c.ple->embedding,
                             c.ple->row_width}
                      : Json(nullptr)}};
    if (const auto& draft = model.config().draft)
        facts["draft_context"] = {draft->num_hidden_layers, draft->sliding_window.value(),
                                  draft->target_layer_ids, draft->is_causal};
    if (model.config().dmtp) facts["dmtp"] = true;
    auto& layers = facts["layers"] = Json::array();
    if (const auto& vision = model.config().vision)
        facts["vision"] = {vision->depth,
                           vision->hidden_size,
                           vision->intermediate_size,
                           vision->num_heads,
                           vision->patch_size,
                           vision->temporal_patch_size,
                           vision->spatial_merge_size,
                           vision->num_position_embeddings};
    for (const auto& layer : c.layers) layers.push_back(static_cast<int>(layer.mixer));
    auto& weights = facts["weights"] = Json::array();
    for (const auto& w : model.weight_data()) {
        Json item{{"role", w.name},
                  {"shape", w.view.shape},
                  {"parts", Json::array()},
                  {"uses", Json::array()}};
        for (const auto& part : w.view.parts)
            item["parts"].push_back(
                {part.parent->geometry.format, part.parent->geometry.layout, part.begin, part.end});
        for (const auto& use : w.uses) item["uses"].push_back({use.input, use.policy});
        weights.push_back(std::move(item));
    }
    if (moe)
        facts["moe"] = {moe->description().cache_bytes, moe->description().fixed_bytes,
                        moe->description().window_count, moe->description().cpu_workers};
    return models::frontend::sha256_hex(models::frontend::sha256(facts.dump()));
}

std::string Startup::prefill_signature(const ExecutionPreparation& preparation,
                                       std::uint32_t chunk) const {
    return qwen4::prefill_signature(*definition_, preparation.experts.get(), chunk);
}

} // namespace ninfer::models::qwen4
