#include "models/qwen4/state/state_image.h"

namespace ninfer::models::qwen4 {
StateLayout plan_state_image(const Config& config, const GdnConfig& gdn,
                             LinearStateDType linear_state_dtype) {
    const auto& c = config.text;
    StateImageBuilder b;
    StateLayout out;
    out.gdn = plan_linear_attention_state(
        b, {c.gdn_layers, dimension(gdn.conv_channels()), dimension(gdn.conv_width - 1),
            dimension(gdn.value_heads), dimension(gdn.value_dim), dimension(gdn.key_dim),
            DType::BF16, to_dtype(linear_state_dtype)});
    const auto qsa = [&](std::uint32_t layers) {
        return QsaTailLayout{
            b.add(DType::BF16,
                  {dimension(c.qsa.index_key_width()), dimension(c.qsa.compression - 1)}, layers,
                  "QSA raw tail"),
            b.add(DType::I32, {3}, layers, "QSA block coordinates")};
    };
    out.main_qsa = qsa(c.qsa_layers);
    if (c.ple)
        out.ple_history =
            b.add(DType::BF16, {dimension(c.residual_width()), dimension(c.ple->history_columns())},
                  1, "PLE history");
    out.sample_hidden = b.add(DType::BF16, {dimension(c.hidden)}, 1, "Main sample hidden");
    if (config.mtp) {
        out.conditioning =
            b.add(DType::BF16, {dimension(c.residual_width())}, 1, "Main MTP conditioning");
        out.mtp_qsa = qsa(1);
    }
    if (config.draft) {
        const auto& d = *config.draft;
        out.draft     = plan_cyclic_kv_cache(b, d.num_hidden_layers, d.sliding_window.value(),
                                             dimension(d.attention.num_key_value_heads),
                                             dimension(d.attention.head_dim));
    }
    if (config.dmtp) {
        const auto swa_k = b.add(DType::U8, {ops::kDmtpKvDim, ops::kDmtpSwaSlots},
                                 ops::kDmtpLayers - 1, "DMTP SWA keys");
        const auto swa_v = b.add(DType::U8, {ops::kDmtpKvDim, ops::kDmtpSwaSlots},
                                 ops::kDmtpLayers - 1, "DMTP SWA values");
        const auto swa_scales = b.add(DType::FP32, {4, ops::kDmtpSwaSlots}, ops::kDmtpLayers - 1,
                                      "DMTP SWA scales");
        const auto full_k =
            b.add(DType::U8, {ops::kDmtpKvDim, ops::kDmtpFullSlots}, 1, "DMTP full keys");
        const auto full_v =
            b.add(DType::U8, {ops::kDmtpKvDim, ops::kDmtpFullSlots}, 1, "DMTP full values");
        const auto full_scales =
            b.add(DType::FP32, {4, ops::kDmtpFullSlots}, 1, "DMTP full scales");
        out.dmtp = DmtpStateLayout{
            .swa_k       = swa_k,
            .swa_v       = swa_v,
            .swa_scales  = swa_scales,
            .full_k      = full_k,
            .full_v      = full_v,
            .full_scales = full_scales,
            .group       = b.group(swa_k, full_scales),
        };
    }
    out.images = b.finish();
    return out;
}

StateViews::StateViews(MemorySpan backing, const StateLayout& layout)
    : layout_(layout), storage_(backing, layout.images), gdn_(storage_, layout.gdn) {
    if (layout.draft) draft_.emplace(storage_, *layout.draft);
}

ops::QsaTailStateView StateViews::main_tail(Tensor offsets) const {
    return {storage_.field(layout_.main_qsa.raw_keys, offsets),
            storage_.field(layout_.main_qsa.first_rope, offsets)};
}

ops::QsaTailStateView StateViews::main_tail(std::uint32_t layer, Tensor offsets) const {
    return {storage_.field(layout_.main_qsa.raw_keys, offsets, layer),
            storage_.field(layout_.main_qsa.first_rope, offsets, layer)};
}

ops::QsaTailStateView StateViews::mtp_tail(Tensor offsets) const {
    const auto& tail = layout_.mtp_qsa.value();
    return {storage_.field(tail.raw_keys, offsets), storage_.field(tail.first_rope, offsets)};
}

ops::PleConvStateView StateViews::ple(Tensor offsets) const {
    return {storage_.field(layout_.ple_history.value(), offsets)};
}

StateFieldView StateViews::sample_hidden(Tensor offsets) const {
    return storage_.field(layout_.sample_hidden, offsets);
}

Tensor StateViews::sample_hidden(std::int64_t offset) const {
    return storage_.tensor(layout_.sample_hidden, offset);
}

StateFieldView StateViews::conditioning(Tensor offsets) const {
    return storage_.field(layout_.conditioning.value(), offsets);
}

Tensor StateViews::conditioning(std::int64_t offset) const {
    return storage_.tensor(layout_.conditioning.value(), offset);
}

const CyclicKVCacheView& StateViews::draft() const { return draft_.value(); }

CyclicKVCacheLayerView StateViews::draft_layer(std::uint32_t layer, const Tensor& offsets) const {
    return draft().layer_view(layer, offsets);
}

ops::DmtpCacheLayerView StateViews::dmtp_layer(std::uint32_t layer, const Tensor& offsets) const {
    const auto& d      = layout_.dmtp.value();
    const auto& fields = layout_.images.fields;
    ops::DmtpCacheLayerView view{};
    view.base          = static_cast<std::byte*>(storage_.backing().data);
    view.state_offsets = static_cast<const std::int64_t*>(offsets.data);
    if (layer + 1 < static_cast<std::uint32_t>(ops::kDmtpLayers)) {
        const auto& kf           = fields.at(d.swa_k.index);
        const auto& vf           = fields.at(d.swa_v.index);
        const auto& sf           = fields.at(d.swa_scales.index);
        view.k_field_offset      = kf.tensor.region.offset + std::size_t(layer) * kf.layer_stride;
        view.v_field_offset      = vf.tensor.region.offset + std::size_t(layer) * vf.layer_stride;
        view.scales_field_offset = sf.tensor.region.offset + std::size_t(layer) * sf.layer_stride;
        view.capacity_mask       = ops::kDmtpSwaSlots - 1;
        view.is_fp8              = true;
    } else if (layer + 1 == static_cast<std::uint32_t>(ops::kDmtpLayers)) {
        view.k_field_offset      = fields.at(d.full_k.index).tensor.region.offset;
        view.v_field_offset      = fields.at(d.full_v.index).tensor.region.offset;
        view.scales_field_offset = fields.at(d.full_scales.index).tensor.region.offset;
        view.capacity_mask       = ops::kDmtpFullSlots - 1;
        view.is_fp8              = true;
    } else {
        throw std::out_of_range("DMTP layer index out of range");
    }
    return view;
}

} // namespace ninfer::models::qwen4
