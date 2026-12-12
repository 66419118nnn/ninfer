#include "ops/linear/kernels/bf16/bf16_instances.cuh"
#include "ops/linear/projection/bf16/bf16_shapes.h"
#include "ops/linear/projection/bf16/bf16_launch.cuh"

namespace ninfer::ops::detail {
namespace {
template <class Schedule>
using StaticK = Bf16ScheduleInstance<Schedule, 256>;
} // namespace

Bf16Launch select_bf16_n2048_k256(std::int32_t tokens) {
    if (tokens <= 64)
        return launch_bf16_sliced_k_mma<StaticK<Bf16A16SlicedKMmaSchedule<16, 8, 4>>>;
    if (tokens <= 160)
        return launch_bf16_sliced_k_mma<StaticK<Bf16A16SlicedKMmaSchedule<16, 16, 4>>>;
    return launch_bf16_mma<StaticK<Bf16A16MmaR32T32K128S3>>;
}
} // namespace ninfer::ops::detail
