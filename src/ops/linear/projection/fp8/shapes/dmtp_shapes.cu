#include "ops/linear/projection/fp8/fp8_shapes.h"
#include "ops/linear/kernels/fp8/rowwise_routes.cuh"
#include "ops/linear/kernels/fp8/split_k_gemv.cuh"

namespace ninfer::ops::detail {
namespace {

template <int kRows, int kInput, int kGemvKWarps>
struct DmtpFp8ShapeImpl {
    using Output = LinearBf16Output;
    template <class S>
    using Schedule = Fp8Rtx5090Schedule<S, kRows, kInput>;
    using Route    = Fp8A8Route<kRows, kInput, Output>;
    static constexpr int kFirstA8 = 25;

    using Tma32x32  = Fp8A8TmaMmaSchedule<32, 32, 128, 1, 2, 3, 3>;
    using Tma64x64  = Fp8A8TmaMmaSchedule<64, 64, 128, 2, 2, 3, 2>;
    using Tma64x128 = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
    using Tma128x128 = Fp8A8TmaMmaSchedule<128, 128, 128, 4, 2, 2, 1>;
    static constexpr Route kA8Routes[]{
        Route::template tma<Tma32x32>(64),
        Route::template tma<Tma64x64>(320),
        Route::template tma<Tma64x128>(640),
        Route::template tma<Tma128x128>(Route::kLastToken),
    };
    using Dispatch = Fp8RowwiseDispatch<kFirstA8, kA8Routes>;

    static void launch_a16(const Fp8A16Operands& p, Output out, cudaStream_t stream) {
        const auto sliced = [&]<class S>() {
            launch_fp8_a16_sliced_k_mma<Schedule<S>>(p, out, LinearIdentityEpilogue{}, stream);
        };
        const auto mma = [&]<class S>() {
            launch_fp8_a16_mma<Schedule<S>>(p, out, LinearIdentityEpilogue{}, stream);
        };
        if (p.tokens == 1)
            return launch_fp8_a16_split_k_gemv<kInput, 4, kGemvKWarps, 8>(p, out, stream);
        if (p.tokens <= 8) return sliced.template operator()<Fp8SlicedInstance<8, 8, 2>>();
        if (p.tokens <= 16) return sliced.template operator()<Fp8SlicedInstance<16, 8, 2>>();
        if (p.tokens <= 32) return sliced.template operator()<Fp8SlicedInstance<32, 4, 2>>();
        if (p.tokens <= 64) return sliced.template operator()<Fp8SlicedInstance<32, 4, 2>>();
        if (p.tokens <= 192)
            return mma.template operator()<Fp8A16MmaSchedule<32, 32, 128, 16, 16, 2, 3>>();
        if (p.tokens <= 320)
            return mma.template operator()<Fp8A16MmaSchedule<64, 32, 128, 16, 16, 2, 2>>();
        mma.template operator()<Fp8A16MmaSchedule<64, 128, 128, 32, 32, 2, 1>>();
    }

    static void a16(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
        launch_a16(fp8_a16_operands(x, w), {static_cast<__nv_bfloat16*>(out.data), kRows}, stream);
    }

    static void a8(const Tensor& x, const Weight& w, Tensor& out, Fp8A8Workspace scratch,
                   cudaStream_t stream) {
        Dispatch::launch_a8(x, w, {static_cast<__nv_bfloat16*>(out.data), kRows}, scratch, stream);
    }

    static constexpr Fp8LinearShape shape() {
        return {kRows, kInput, a16, a8, Dispatch::uses_a8, Dispatch::partial_capacity};
    }
};

} // namespace

const Fp8LinearShape kFp8N2048K10240 = DmtpFp8ShapeImpl<2048, 10240, 4>::shape();
const Fp8LinearShape kFp8N1024K2048  = DmtpFp8ShapeImpl<1024, 2048, 4>::shape();
const Fp8LinearShape kFp8N512K2048   = DmtpFp8ShapeImpl<512, 2048, 4>::shape();
const Fp8LinearShape kFp8N9216K2048  = DmtpFp8ShapeImpl<9216, 2048, 4>::shape();
const Fp8LinearShape kFp8N2048K512   = DmtpFp8ShapeImpl<2048, 512, 2>::shape();

} // namespace ninfer::ops::detail
