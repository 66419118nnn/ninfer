#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "models/qwen4/execution/parameters.h"
#include "models/qwen4/execution_shape.h"
#include "models/qwen4/state/state_image.h"
#include "ninfer/ops/dmtp.h"
#include "ninfer/ops/ragged.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::models::qwen4::execution {

struct DmtpExecution {
    MemoryArena& workspace;
    const StateViews& states;
};

struct DmtpT1Inputs {
    Tensor h_mtp;       // BF16 [2048, B]
    Tensor frontiers;   // I32 [B]
    Tensor live_rows;   // I32 [B]
    const ops::SamplingConfig* sampling = nullptr;
    const float* early_exit_tau_dev     = nullptr;
    Tensor supp_ids;    // Optional I32 [512, B]
    Tensor supp_counts; // Optional I32 [B]
};

struct DmtpOutputs {
    Tensor drafts;        // I32 [steps, B]
    Tensor candidate_ids; // I32 [16, steps, B]
    Tensor proposal_q;    // FP32 [16, steps, B]
    Tensor confidences;   // FP32 [steps, B]
    Tensor t1_ids;        // I32 [B]
    Tensor t1_frontiers;  // I32 [B]
    Tensor tail_ran;      // I32 [1]
};

struct DmtpTailInputs {
    Tensor h_mtp;         // BF16 [2048, B]
    Tensor anchors;       // I32 [B]
    Tensor frontiers;     // I32 [B]
    Tensor live_rows;     // I32 [B]
    Tensor state_offsets; // I64 [B]
    const ops::SamplingConfig* sampling = nullptr;
    Tensor supp_ids;    // Optional I32 [512, B]
    Tensor supp_counts; // Optional I32 [B]
};

void dmtp_propose_t1(const Parameters&, DmtpExecution, const DmtpT1Inputs&, DmtpOutputs&,
                     CudaExecutionView,
#if CUDART_VERSION >= 12040
                     cudaGraphConditionalHandle cond_handle = 0
#else
                     std::uint64_t cond_handle = 0
#endif
);

void dmtp_propose_tail(const Parameters&, DmtpExecution, const DmtpTailInputs&, DmtpOutputs&,
                       CudaExecutionView);

// Append committed target features [10240, T, B] into DMTP's 5-layer StateImage rings.
void dmtp_append_context(const Parameters&, DmtpExecution, const Tensor& features,
                         const Tensor& positions, const Tensor& valid_columns,
                         const Tensor& state_offsets, CudaExecutionView);

// Ragged packed-prefill overload: features [10240, total], positions [total].
void dmtp_append_context(const Parameters&, DmtpExecution, const Tensor& features,
                         const Tensor& positions, const ops::RaggedSequenceView& ragged,
                         const Tensor& state_offsets, CudaExecutionView);

[[nodiscard]] std::size_t dmtp_workspace_capacity(const ModelProfile&, std::int32_t max_batch);
[[nodiscard]] std::size_t dmtp_context_workspace_bytes(std::int32_t max_cols);
[[nodiscard]] std::size_t dmtp_context_workspace_capacity(const ModelProfile&,
                                                          const ExecutionShape&);

} // namespace ninfer::models::qwen4::execution
