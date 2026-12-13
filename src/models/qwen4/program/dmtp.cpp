#include "models/qwen4/program/internal.h"

#include "core/nvtx.h"
#include "core/transfer.h"
#include "models/qwen4/execution/dmtp.h"
#include "ninfer/ops/dmtp.h"

#include <algorithm>
#include <ranges>

namespace ninfer::models::qwen4::detail {

execution::DmtpOutputs RankProgramImpl::dmtp_outputs(int batch, int steps) {
    const auto& io = resources.buffers();
    const auto& dm = *io.dmtp;
    const auto row = [&](const TensorRegion& r) { return device_tensor(r).slice(0, 0, batch); };
    return {draft_proposals(batch, steps),
            packed_tensor(dm.candidate_ids, {16, steps, batch}),
            packed_tensor(dm.proposal_q, {16, steps, batch}),
            packed_tensor(*io.draft_confidences, {steps, batch}),
            row(dm.t1_ids),
            row(dm.t1_frontiers),
            device_tensor(dm.tail_ran)};
}

void RankProgramImpl::dmtp_propose_t1(int batch, int steps, std::uint32_t visible,
#if CUDART_VERSION >= 12040
                                      cudaGraphConditionalHandle cond_handle,
#else
                                      std::uint64_t cond_handle,
#endif
                                      const execution::QsaSubmit& submit) {
    const auto& io      = resources.buffers();
    const auto& frame   = *io.mtp;
    const auto& dm      = *io.dmtp;
    const auto channels = dimension(parameters.profile->config.text.residual_width());
    const auto hidden   = dimension(parameters.profile->config.text.hidden);
    auto working        = packed_tensor(frame.hidden, {channels, batch, 2});
    auto next           = working.slice(2, 0, 1).view({channels, batch});
    auto sample         = packed_tensor(frame.sample, {hidden, batch});
    {
        auto run = draft_run(0, batch, visible);
        run.stem();
        run.mixer(submit);
        run.finish({sample, next});
    }
    const auto row = [&](const TensorRegion& r) { return device_tensor(r).slice(0, 0, batch); };
    auto out       = dmtp_outputs(batch, steps);
    execution::dmtp_propose_t1(
        parameters, {resources.workspace, *resources.states},
        {sample, row(io.decode.base_positions), row(io.decode.live_rows),
         static_cast<const ops::SamplingConfig*>(device_tensor(*io.sampling).data),
         static_cast<const float*>(device_tensor(dm.early_exit_tau).data),
         packed_tensor(dm.supp_ids, {ops::kDmtpMaxSupplement, batch}), row(dm.supp_counts)},
        out, cuda, cond_handle);
}

void RankProgramImpl::dmtp_propose_tail(int batch, int steps) {
    const auto& io    = resources.buffers();
    const auto& frame = *io.mtp;
    const auto& dm    = *io.dmtp;
    const auto hidden = dimension(parameters.profile->config.text.hidden);
    auto sample       = packed_tensor(frame.sample, {hidden, batch});
    const auto row    = [&](const TensorRegion& r) { return device_tensor(r).slice(0, 0, batch); };
    auto out          = dmtp_outputs(batch, steps);
    execution::dmtp_propose_tail(
        parameters, {resources.workspace, *resources.states},
        {sample, row(io.anchors), row(io.decode.base_positions), row(io.decode.live_rows),
         row(io.decode.source_offsets),
         static_cast<const ops::SamplingConfig*>(device_tensor(*io.sampling).data),
         packed_tensor(dm.supp_ids, {ops::kDmtpMaxSupplement, batch}), row(dm.supp_counts)},
        out, cuda);
}

void RankProgramImpl::dmtp_forward(int batch, int steps, std::uint32_t visible,
                                   const execution::QsaSubmit& submit) {
    nvtx::ScopedRange range(nvtx::Name::DFlashProposal, nvtx::Category::DFlash);
    dmtp_propose_t1(batch, steps, visible, 0, submit);
    if (steps > 1) dmtp_propose_tail(batch, steps);
}

void RankProgramImpl::prepare_dmtp() {
    auto& f           = *compute;
    const auto& work  = std::get<SpeculativeWork>(f.request.work.operation);
    const auto width  = work.speculative->verify_width;
    const auto steps  = dimension(work.speculative->head_columns);
    const auto batch  = dimension(f.physical.rows);
    const bool narrow = work.narrowing.has_value();
    if (!narrow &&
        !ple_driver.require(f.ple, f.request.ticket, f.rows, width, f.physical.rows, true))
        return;
    f.verify   = VerifyRound{width, work.draft_extents};
    f.tokens   = width;
    f.sequence = false;
    prepare_main_inputs(f.rows, width);

    const auto& io = resources.buffers();
    for (std::size_t b = 0; b < f.rows.size(); ++b) {
        mtp_rows[b] = {f.rows[b].mtp_frontier,
                       work.draft_extents[b] ? std::span<const TokenId>(f.rows[b].ids)
                                             : std::span<const TokenId>{}};
    }
    const auto mtp_call = mtp_inputs(io.mtp->draft_steps[0], f.rows, 1,
                                     {mtp_rows.data(), f.rows.size()}, false);
    const auto bucket   = ops::select_context_bucket(mtp_call.max_visible_tokens);
    f.draft_buckets     = {bucket};

    *static_cast<float*>(host_tensor(io.dmtp->early_exit_tau).data) =
        (narrow && f.graph_route) ? shape.dmtp_early_exit_tau : 0.0f;
    {
        auto* supp_counts = static_cast<std::int32_t*>(host_tensor(io.dmtp->supp_counts).data);
        auto* supp_ids    = static_cast<std::int32_t*>(host_tensor(io.dmtp->supp_ids).data);
        for (int b = 0; b < batch; ++b) supp_counts[b] = 0;
        if (parameters.dmtp && parameters.dmtp->has_shortlist()) {
            for (std::size_t b = 0; b < f.rows.size(); ++b) {
                auto& resident = binding(f.rows[b].member.residency);
                record_dmtp_supplement(resident, f.rows[b].ids);
                const auto count = static_cast<std::int32_t>(resident.dmtp_supp_ids.size());
                supp_counts[b]   = count;
                if (count > 0) {
                    std::copy_n(resident.dmtp_supp_ids.data(), count,
                                supp_ids + b * ops::kDmtpMaxSupplement);
                }
            }
        }
    }

    const auto drafts = draft_proposals(batch, steps);
    if (narrow) {
        if (f.graph_route) {
            graphs->launch_proposal(*f.graph_route, {.buckets = f.draft_buckets});
        } else {
            install_decode(batch);
            gpu_timer.begin_draft();
            dmtp_forward(batch, steps, mtp_call.max_visible_tokens);
            gpu_timer.end_draft();
        }
        const auto tail_dev = device_tensor(io.dmtp->tail_ran);
        copy_bytes_async(dmtp_tail_ran.span().subspan(0, tail_dev.bytes()),
                         {tail_dev.data, tail_dev.bytes(), cuda.device()}, cuda);
        const auto confidences = packed_tensor(*io.draft_confidences, {steps, batch});
        copy_bytes_async(narrow_confidences.span().subspan(0, confidences.bytes()),
                         {confidences.data, confidences.bytes(), cuda.device()}, cuda);
        if (ple_driver.requires_handoff())
            copy_bytes_async(draft_output.span().subspan(0, drafts.bytes()),
                             {drafts.data, drafts.bytes(), cuda.device()}, cuda);
        draft_copied.record(cuda.stream());
        f.phase = ComputePhase::AwaitProposal;
        return;
    }
    if (f.graph_route) {
        if (ple_driver.requires_handoff()) {
            if (shape.narrow_dflash_targets) {
                graphs->launch_proposal(*f.graph_route, {.buckets = f.draft_buckets});
                ple_driver.append_block(f.ple, drafts, work.draft_extents);
            } else {
                graphs->launch_proposal(*f.graph_route,
                                        {.buckets = f.draft_buckets, .slot = f.ple->slot});
                ple_driver.proposal_block_submitted(*f.ple, work.draft_extents, steps);
            }
            ple_driver.seal(f.ple, work.draft_extents);
        }
        prepare_main();
        return;
    }
    install_decode(batch);
    gpu_timer.begin_draft();
    dmtp_forward(batch, steps, mtp_call.max_visible_tokens);
    gpu_timer.end_draft();
    ple_driver.append_block(f.ple, drafts, work.draft_extents);
    prepare_verify_ids(f.batch, steps);
    if (!ple_driver.requires_handoff() && std::ranges::any_of(f.rows, &WorkRow::constrained))
        read_drafts(f.batch);
    ple_driver.lookup(f.batch, nullptr);
    ple_driver.seal(f.ple, work.draft_extents);
    prepare_main();
}

void RankProgramImpl::narrow_dmtp_target() {
    auto& f           = *compute;
    const auto& work  = std::get<SpeculativeWork>(f.request.work.operation);
    const auto& input = *work.narrowing;
    const auto steps  = work.speculative->head_columns;
    const bool tail_ran =
        (*static_cast<const std::int32_t*>(dmtp_tail_ran.data()) != 0);

    if (!tail_ran) {
        // Conditional graph skipped tail drafts T2..T7: verify T1 only (width = 2), 100% lossless.
        std::vector<speculative::RoundMember> members;
        std::vector<std::uint32_t> extents;
        members.reserve(input.rows.size());
        extents.reserve(input.rows.size());
        for (std::size_t i = 0; i < input.rows.size(); ++i) {
            members.push_back(input.rows[i].member);
            const auto limit =
                std::min(input.rows[i].member.granted_limit, input.initial_plan->verify_drafts()[i]);
            extents.push_back(std::min<std::uint32_t>(1U, limit));
        }
        const auto plan = speculative::DecodeRoundPlan::select(
            shape.speculative, shape.draft_tokens, 1, input.initial_plan->route().shape, input.path,
            resources.plan.decode_routes.get(), members, extents);
        f.narrowed = speculative::NarrowedTargetPlan{plan.route(), std::move(extents)};
    } else {
        std::vector<speculative::AdaptiveRowInput> rows;
        rows.reserve(input.rows.size());
        for (const auto& row : input.rows) rows.push_back({row.member, row.frontier, &row.state});
        const auto* confidences = static_cast<const float*>(narrow_confidences.data());
        f.narrowed              = speculative::narrow_after_proposal(
            shape.speculative, shape.draft_tokens, 1, input.path,
            resources.plan.decode_routes.get(), input.cost, *input.initial_plan, rows,
            {confidences, f.rows.size() * steps}, steps, input.max_context);
    }

    if (f.graph_route) f.graph_route = f.narrowed->target_route;
    f.tokens = f.narrowed->target_route.width;
    if (f.tokens > 1) {
        f.verify               = VerifyRound{f.tokens, f.narrowed->verify_drafts};
        f.bypassed_speculative = false;
    } else {
        f.verify.reset();
        f.bypassed_speculative = true;
    }
    if (ple_driver.requires_handoff()) {
        const auto* drafts = static_cast<const TokenId*>(draft_output.data());
        f.narrowed_ple_rows.clear();
        f.narrowed_ple_rows.reserve(f.rows.size());
        for (std::size_t b = 0; b < f.rows.size(); ++b) {
            auto row          = f.rows[b];
            const auto extent = f.narrowed->verify_drafts[b];
            row.ids.reserve(1 + extent);
            for (std::uint32_t j = 0; j < extent; ++j) row.ids.push_back(drafts[b * steps + j]);
            f.narrowed_ple_rows.push_back(std::move(row));
        }
    }
}

void RankProgramImpl::resume_narrowed_dmtp() {
    auto& f = *compute;
    if (!draft_copied.ready()) return;
    if (!f.narrowed) narrow_dmtp_target();
    if (ple_driver.requires_handoff() &&
        !ple_driver.require(f.ple, f.request.ticket, f.narrowed_ple_rows, f.tokens, f.physical.rows,
                            false))
        return;
    const auto batch = dimension(f.physical.rows);
    const auto steps =
        dimension(std::get<SpeculativeWork>(f.request.work.operation).speculative->head_columns);
    prepare_main_inputs(f.rows, f.tokens);
    if (f.graph_route) {
        if (f.tokens > 1) {
            // Only upload main ingress (don't overwrite MTP working state already updated by step 0!)
            const auto& io = resources.buffers();
            copy_bytes_async(io.ingress.bind(resources.persistent()),
                             resources.ingress().subspan(0, io.ingress.bytes), cuda);
        }
    } else {
        const auto& io = resources.buffers();
        copy_bytes_async(io.ingress.bind(resources.persistent()),
                         resources.ingress().subspan(0, io.ingress.bytes), cuda);
        if (f.verify) {
            prepare_verify_ids(f.batch, steps);
            if (!ple_driver.requires_handoff() &&
                std::ranges::any_of(f.rows, &WorkRow::constrained))
                read_drafts(f.batch);
        }
        ple_driver.lookup(f.batch, parallel ? &*parallel : nullptr);
    }
    prepare_main();
}

void RankProgramImpl::record_dmtp_supplement(ResidentBinding& resident,
                                             std::span<const TokenId> tokens) {
    if (!parameters.dmtp || !parameters.dmtp->has_shortlist()) return;
    const auto& in_short = parameters.dmtp->in_shortlist;
    const auto domain    = in_short.size();
    for (const TokenId tok : tokens) {
        if (tok < 0 || static_cast<std::size_t>(tok) >= domain) continue;
        if (in_short[static_cast<std::size_t>(tok)]) continue;
        if (!resident.dmtp_supp_set.insert(tok).second) continue;
        if (static_cast<std::int32_t>(resident.dmtp_supp_ids.size()) < ops::kDmtpMaxSupplement) {
            resident.dmtp_supp_ids.push_back(tok);
        } else {
            const TokenId evicted = resident.dmtp_supp_ids[resident.dmtp_supp_cursor];
            resident.dmtp_supp_set.erase(evicted);
            resident.dmtp_supp_ids[resident.dmtp_supp_cursor] = tok;
            resident.dmtp_supp_cursor =
                (resident.dmtp_supp_cursor + 1U) % static_cast<std::uint32_t>(ops::kDmtpMaxSupplement);
        }
    }
}

void RankProgramImpl::append_dmtp_context(const execution::BatchView& call, const Tensor& counts) {
    auto features = compute && compute->sequence && compute->features.data
                        ? compute->features.view({compute->features.ne[0], call.tokens, call.batch})
                        : draft_features(call);
    execution::dmtp_append_context(parameters, {resources.workspace, *resources.states}, features,
                                   call.positions, counts, call.destination_offsets, cuda);
}

void RankProgramImpl::append_packed_dmtp_context(const PackedPrefill& packed) {
    const auto& batch = compute->batch;
    auto features     = compute->features.view({compute->features.ne[0], batch.tokens});
    execution::dmtp_append_context(parameters, {resources.workspace, *resources.states}, features,
                                   batch.positions, packed.ragged, batch.destination_offsets, cuda);
}

} // namespace ninfer::models::qwen4::detail
