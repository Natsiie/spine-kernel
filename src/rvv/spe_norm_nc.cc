// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "common/spe_norm.h"
#include "spe_kernel_cxx.h"
#include "spe_normalization_rvv_utils.h"
#include <cassert>
#include <type_traits>

namespace mlir::speir::spekernel::rvv {
namespace {
using namespace norm_detail;
using namespace normalization_detail;

template <NormKind kind, typename InT, typename OutT> struct NormRows {
    using Policy = NormPolicy<kind, InT>;

    template <bool input_contiguous, bool output_contiguous> static void RunRows(const NormArgs & args) {
        const size_t max_vl = __riscv_vsetvlmax_e32m4();
        for (int64_t row = 0; row < args.n; ++row) {
            const auto * input  = args.input.Row(row);
            auto *       output = args.output.Row(row);
            const auto   value  = [&](int64_t index, size_t vl) {
                auto v = LoadChannels<InT, input_contiguous>(input, index, args.input.channel_stride, vl);
                if constexpr (Policy::skip_input) {
                    if (args.skip) {
                        v = __riscv_vfadd_vv_f32m4(
                            v,
                            LoadChannels<InT, true>(static_cast<const int8_t *>(args.skip) + row * args.c * sizeof(InT),
                                                       index, sizeof(InT), vl),
                            vl);
                    }
                    if (args.pre_bias) {
                        v = __riscv_vfadd_vv_f32m4(
                            v,
                            LoadChannels<InT, true>(static_cast<const int8_t *>(args.pre_bias), index, sizeof(InT), vl),
                            vl);
                    }
                }
                return v;
            };
            // LayerNorm has its own paired-row specialization below.
            auto square = __riscv_vfmv_v_f_f32m4(0.f, max_vl);
            for (int64_t i = 0; i < args.c;) {
                const size_t vl      = __riscv_vsetvl_e32m4(args.c - i);
                const auto   v       = value(i, vl);
                const auto   product = __riscv_vfmul_vv_f32m4(v, v, vl);
                square               = __riscv_vfadd_vv_f32m4_tu(square, square, product, vl);
                i += vl;
            }
            const auto statistics = Policy::Statistics(0.f, ReduceSum(square), args.c, args.epsilon);
            if constexpr (kind == NormKind::kSimplified || kind == NormKind::kSkipSimplified) {
                if (args.inverse) {
                    args.inverse[row] = statistics.normalizer;
                }
            }
            if constexpr (Policy::skip_input) {
                if (args.mean) {
                    args.mean[row] = 0.f;
                }
            }
            const auto v_norm = __riscv_vfmv_v_f_f32m4(statistics.normalizer, max_vl);
            for (int64_t i = 0; i < args.c;) {
                const size_t vl = __riscv_vsetvl_e32m4(args.c - i);
                auto         v  = value(i, vl);
                if constexpr (Policy::skip_input) {
                    if (args.residual) {
                        StoreChannels<InT, true>(static_cast<int8_t *>(args.residual) + row * args.c * sizeof(InT), i,
                                                 sizeof(InT), v, vl);
                    }
                }
                const auto gamma =
                    LoadChannels<OutT, true>(static_cast<const int8_t *>(args.gamma), i, sizeof(OutT), vl);
                v = __riscv_vfmul_vv_f32m4(v, v_norm, vl);
                if constexpr (Policy::round_normalized) {
                    v = RoundChannels<InT>(v, vl);
                }
                v = __riscv_vfmul_vv_f32m4(v, gamma, vl);
                StoreChannels<OutT, output_contiguous>(output, i, args.output.channel_stride, v, vl);
                i += vl;
            }
        }
    }

    static void Run(const NormArgs & args) {
        if (args.n <= 0 || args.c <= 0) {
            return;
        }
        const bool in_c  = args.input.channel_stride == int64_t(sizeof(InT));
        const bool out_c = args.output.channel_stride == int64_t(sizeof(OutT));
        if (in_c && out_c) {
            RunRows<true, true>(args);
        } else if (in_c) {
            RunRows<true, false>(args);
        } else if (out_c) {
            RunRows<false, true>(args);
        } else {
            RunRows<false, false>(args);
        }
    }
};

// Retain upstream LayerNorm's paired rows, shared affine loads and FMA moments.
// Upstream: 5ce9685179bc325595fd58266c26eee0b32dae00,
// src/rvv/asm/spe_layernorm_nc_inner_kernel.h (f32/f16 1row and 2row).
template <typename T, bool input_contiguous, bool output_contiguous, bool pair>
void LayerRows(const NormArgs & args, int64_t row) {
    using Policy         = NormPolicy<NormKind::kLayer, T>;
    const auto * input   = args.input.Row(row);
    auto *       output  = args.output.Row(row);
    const size_t max_vl  = __riscv_vsetvlmax_e32m4();
    auto         sum0    = __riscv_vfmv_v_f_f32m4(0.0f, max_vl);
    auto         square0 = sum0;
    auto         sum1    = sum0;
    auto         square1 = sum0;
    for (int64_t ci = 0; ci < args.c;) {
        const size_t vl = __riscv_vsetvl_e32m4(args.c - ci);
        const auto   x0 = LoadChannels<T, input_contiguous>(input, ci, args.input.channel_stride, vl);
        sum0            = __riscv_vfadd_vv_f32m4_tu(sum0, sum0, x0, vl);
        square0         = __riscv_vfmacc_vv_f32m4_tu(square0, x0, x0, vl);
        if constexpr (pair) {
            const auto x1 =
                LoadChannels<T, input_contiguous>(input + args.input.row_stride, ci, args.input.channel_stride, vl);
            sum1    = __riscv_vfadd_vv_f32m4_tu(sum1, sum1, x1, vl);
            square1 = __riscv_vfmacc_vv_f32m4_tu(square1, x1, x1, vl);
        }
        ci += vl;
    }
    const auto statistics0 =
        Policy::Statistics(Policy::Mean(ReduceSum(sum0), args.c), ReduceSum(square0), args.c, args.epsilon);
    NormStatistics statistics1{};
    if constexpr (pair) {
        statistics1 =
            Policy::Statistics(Policy::Mean(ReduceSum(sum1), args.c), ReduceSum(square1), args.c, args.epsilon);
    }
    for (int64_t ci = 0; ci < args.c;) {
        const size_t vl    = __riscv_vsetvl_e32m4(args.c - ci);
        const auto   scale = LoadChannels<T, true>(static_cast<const int8_t *>(args.gamma), ci, sizeof(T), vl);
        auto         y0    = LoadChannels<T, input_contiguous>(input, ci, args.input.channel_stride, vl);
        y0                 = __riscv_vfsub_vf_f32m4(y0, statistics0.mean, vl);
        y0                 = __riscv_vfmul_vf_f32m4(y0, statistics0.normalizer, vl);
        y0                 = __riscv_vfmul_vv_f32m4(y0, scale, vl);
        auto y1            = y0;
        if constexpr (pair) {
            y1 = LoadChannels<T, input_contiguous>(input + args.input.row_stride, ci, args.input.channel_stride, vl);
            y1 = __riscv_vfsub_vf_f32m4(y1, statistics1.mean, vl);
            y1 = __riscv_vfmul_vf_f32m4(y1, statistics1.normalizer, vl);
            y1 = __riscv_vfmul_vv_f32m4(y1, scale, vl);
        }
        if (args.beta) {
            const auto bias = LoadChannels<T, true>(static_cast<const int8_t *>(args.beta), ci, sizeof(T), vl);
            y0              = __riscv_vfadd_vv_f32m4(y0, bias, vl);
            if constexpr (pair) {
                y1 = __riscv_vfadd_vv_f32m4(y1, bias, vl);
            }
        }
        StoreChannels<T, output_contiguous>(output, ci, args.output.channel_stride, y0, vl);
        if constexpr (pair) {
            StoreChannels<T, output_contiguous>(output + args.output.row_stride, ci, args.output.channel_stride, y1,
                                                vl);
        }
        ci += vl;
    }
}

static inline double FastSqrtD(double x) {
    double r;
    __asm__("fsqrt.d %0, %1" : "=f"(r) : "f"(x));
    return r;
}

struct LayerMomentsF32 {
    float sum;
    float sq;
};

template <typename OrderedReduceFn>
static inline NormStatistics LayerMomentStatsF32(
    float sum, float sq, float inv_c, float epsilon, OrderedReduceFn && ordered_reduce) {
    float  mean        = sum * inv_c;
    float  square_mean = sq * inv_c;
    double var         = static_cast<double>(square_mean) - static_cast<double>(mean) * mean + epsilon;
    if (__builtin_expect(!(var > 0.0), 0)) {
        const LayerMomentsF32 ordered = ordered_reduce();
        mean                          = ordered.sum * inv_c;
        square_mean                   = ordered.sq * inv_c;
        var = static_cast<double>(square_mean) - static_cast<double>(mean) * mean + epsilon;
    }
    return { mean, static_cast<float>(1.0 / FastSqrtD(var)) };
}

// Strict VLA Tier 1 (c <= VLMAX(e32m1)): 4-row single-pass register-resident
// Register budget: vg(1) + vb(1) + vzero(1) + x0..x3(4) + sq0..sq3(4) = 11 / 32 regs (0 spills).
template <bool HasBeta>
static void LayerNormF32Tier1M1(const NormArgs & args, size_t vl) {
    const float        inv_c  = 1.0f / static_cast<float>(args.c);
    const vfloat32m1_t vgamma = __riscv_vle32_v_f32m1(static_cast<const float *>(args.gamma), vl);
    vfloat32m1_t       vbeta{};
    if constexpr (HasBeta) {
        vbeta = __riscv_vle32_v_f32m1(static_cast<const float *>(args.beta), vl);
    }
    const vfloat32m1_t vzero = __riscv_vfmv_s_f_f32m1(0.0f, 1);

    int64_t row = 0;
    for (; row + 3 < args.n; row += 4) {
        const auto * in0 = reinterpret_cast<const float *>(args.input.Row(row));
        const auto * in1 = reinterpret_cast<const float *>(args.input.Row(row + 1));
        const auto * in2 = reinterpret_cast<const float *>(args.input.Row(row + 2));
        const auto * in3 = reinterpret_cast<const float *>(args.input.Row(row + 3));

        vfloat32m1_t x0 = __riscv_vle32_v_f32m1(in0, vl);
        vfloat32m1_t x1 = __riscv_vle32_v_f32m1(in1, vl);
        vfloat32m1_t x2 = __riscv_vle32_v_f32m1(in2, vl);
        vfloat32m1_t x3 = __riscv_vle32_v_f32m1(in3, vl);

        vfloat32m1_t sq0 = __riscv_vfmul_vv_f32m1(x0, x0, vl);
        vfloat32m1_t sq1 = __riscv_vfmul_vv_f32m1(x1, x1, vl);
        vfloat32m1_t sq2 = __riscv_vfmul_vv_f32m1(x2, x2, vl);
        vfloat32m1_t sq3 = __riscv_vfmul_vv_f32m1(x3, x3, vl);

        const float s0 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(x0, vzero, vl));
        const float s1 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(x1, vzero, vl));
        const float s2 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(x2, vzero, vl));
        const float s3 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(x3, vzero, vl));

        const float q0 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(sq0, vzero, vl));
        const float q1 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(sq1, vzero, vl));
        const float q2 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(sq2, vzero, vl));
        const float q3 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(sq3, vzero, vl));

        const auto st0 = LayerMomentStatsF32(s0, q0, inv_c, args.epsilon, [&]() -> LayerMomentsF32 {
            return {
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m1_f32m1(x0, vzero, vl)),
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m1_f32m1(sq0, vzero, vl)),
            };
        });
        const auto st1 = LayerMomentStatsF32(s1, q1, inv_c, args.epsilon, [&]() -> LayerMomentsF32 {
            return {
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m1_f32m1(x1, vzero, vl)),
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m1_f32m1(sq1, vzero, vl)),
            };
        });
        const auto st2 = LayerMomentStatsF32(s2, q2, inv_c, args.epsilon, [&]() -> LayerMomentsF32 {
            return {
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m1_f32m1(x2, vzero, vl)),
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m1_f32m1(sq2, vzero, vl)),
            };
        });
        const auto st3 = LayerMomentStatsF32(s3, q3, inv_c, args.epsilon, [&]() -> LayerMomentsF32 {
            return {
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m1_f32m1(x3, vzero, vl)),
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m1_f32m1(sq3, vzero, vl)),
            };
        });

        x0 = __riscv_vfmul_vf_f32m1(__riscv_vfsub_vf_f32m1(x0, st0.mean, vl), st0.normalizer, vl);
        x1 = __riscv_vfmul_vf_f32m1(__riscv_vfsub_vf_f32m1(x1, st1.mean, vl), st1.normalizer, vl);
        x2 = __riscv_vfmul_vf_f32m1(__riscv_vfsub_vf_f32m1(x2, st2.mean, vl), st2.normalizer, vl);
        x3 = __riscv_vfmul_vf_f32m1(__riscv_vfsub_vf_f32m1(x3, st3.mean, vl), st3.normalizer, vl);

        if constexpr (HasBeta) {
            x0 = __riscv_vfmadd_vv_f32m1(x0, vgamma, vbeta, vl);
            x1 = __riscv_vfmadd_vv_f32m1(x1, vgamma, vbeta, vl);
            x2 = __riscv_vfmadd_vv_f32m1(x2, vgamma, vbeta, vl);
            x3 = __riscv_vfmadd_vv_f32m1(x3, vgamma, vbeta, vl);
        } else {
            x0 = __riscv_vfmul_vv_f32m1(x0, vgamma, vl);
            x1 = __riscv_vfmul_vv_f32m1(x1, vgamma, vl);
            x2 = __riscv_vfmul_vv_f32m1(x2, vgamma, vl);
            x3 = __riscv_vfmul_vv_f32m1(x3, vgamma, vl);
        }

        __riscv_vse32_v_f32m1(reinterpret_cast<float *>(args.output.Row(row)), x0, vl);
        __riscv_vse32_v_f32m1(reinterpret_cast<float *>(args.output.Row(row + 1)), x1, vl);
        __riscv_vse32_v_f32m1(reinterpret_cast<float *>(args.output.Row(row + 2)), x2, vl);
        __riscv_vse32_v_f32m1(reinterpret_cast<float *>(args.output.Row(row + 3)), x3, vl);
    }
    for (; row < args.n; ++row) {
        vfloat32m1_t x  = __riscv_vle32_v_f32m1(reinterpret_cast<const float *>(args.input.Row(row)), vl);
        vfloat32m1_t sq = __riscv_vfmul_vv_f32m1(x, x, vl);
        const float  s  = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(x, vzero, vl));
        const float  q  = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(sq, vzero, vl));
        const auto st = LayerMomentStatsF32(s, q, inv_c, args.epsilon, [&]() -> LayerMomentsF32 {
            return {
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m1_f32m1(x, vzero, vl)),
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m1_f32m1(sq, vzero, vl)),
            };
        });
        x             = __riscv_vfmul_vf_f32m1(__riscv_vfsub_vf_f32m1(x, st.mean, vl), st.normalizer, vl);
        if constexpr (HasBeta) {
            x = __riscv_vfmadd_vv_f32m1(x, vgamma, vbeta, vl);
        } else {
            x = __riscv_vfmul_vv_f32m1(x, vgamma, vl);
        }
        __riscv_vse32_v_f32m1(reinterpret_cast<float *>(args.output.Row(row)), x, vl);
    }
}

// Strict VLA Tier 2 (c <= VLMAX(e32m2)): 4-row single-pass register-resident
// Register budget: vg(2) + vb(2) + vzero(1) + x0..x3(8) + sq0..sq3(8) = 21 / 32 regs (0 spills).
template <bool HasBeta>
static void LayerNormF32Tier2M2(const NormArgs & args, size_t vl) {
    const float        inv_c  = 1.0f / static_cast<float>(args.c);
    const vfloat32m2_t vgamma = __riscv_vle32_v_f32m2(static_cast<const float *>(args.gamma), vl);
    vfloat32m2_t       vbeta{};
    if constexpr (HasBeta) {
        vbeta = __riscv_vle32_v_f32m2(static_cast<const float *>(args.beta), vl);
    }
    const vfloat32m1_t vzero = __riscv_vfmv_s_f_f32m1(0.0f, 1);

    int64_t row = 0;
    for (; row + 3 < args.n; row += 4) {
        vfloat32m2_t x0 = __riscv_vle32_v_f32m2(reinterpret_cast<const float *>(args.input.Row(row)), vl);
        vfloat32m2_t x1 = __riscv_vle32_v_f32m2(reinterpret_cast<const float *>(args.input.Row(row + 1)), vl);
        vfloat32m2_t x2 = __riscv_vle32_v_f32m2(reinterpret_cast<const float *>(args.input.Row(row + 2)), vl);
        vfloat32m2_t x3 = __riscv_vle32_v_f32m2(reinterpret_cast<const float *>(args.input.Row(row + 3)), vl);

        vfloat32m2_t sq0 = __riscv_vfmul_vv_f32m2(x0, x0, vl);
        vfloat32m2_t sq1 = __riscv_vfmul_vv_f32m2(x1, x1, vl);
        vfloat32m2_t sq2 = __riscv_vfmul_vv_f32m2(x2, x2, vl);
        vfloat32m2_t sq3 = __riscv_vfmul_vv_f32m2(x3, x3, vl);

        const float s0 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(x0, vzero, vl));
        const float s1 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(x1, vzero, vl));
        const float s2 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(x2, vzero, vl));
        const float s3 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(x3, vzero, vl));

        const float q0 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(sq0, vzero, vl));
        const float q1 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(sq1, vzero, vl));
        const float q2 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(sq2, vzero, vl));
        const float q3 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(sq3, vzero, vl));

        const auto st0 = LayerMomentStatsF32(s0, q0, inv_c, args.epsilon, [&]() -> LayerMomentsF32 {
            return {
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m2_f32m1(x0, vzero, vl)),
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m2_f32m1(sq0, vzero, vl)),
            };
        });
        const auto st1 = LayerMomentStatsF32(s1, q1, inv_c, args.epsilon, [&]() -> LayerMomentsF32 {
            return {
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m2_f32m1(x1, vzero, vl)),
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m2_f32m1(sq1, vzero, vl)),
            };
        });
        const auto st2 = LayerMomentStatsF32(s2, q2, inv_c, args.epsilon, [&]() -> LayerMomentsF32 {
            return {
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m2_f32m1(x2, vzero, vl)),
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m2_f32m1(sq2, vzero, vl)),
            };
        });
        const auto st3 = LayerMomentStatsF32(s3, q3, inv_c, args.epsilon, [&]() -> LayerMomentsF32 {
            return {
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m2_f32m1(x3, vzero, vl)),
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m2_f32m1(sq3, vzero, vl)),
            };
        });

        x0 = __riscv_vfmul_vf_f32m2(__riscv_vfsub_vf_f32m2(x0, st0.mean, vl), st0.normalizer, vl);
        x1 = __riscv_vfmul_vf_f32m2(__riscv_vfsub_vf_f32m2(x1, st1.mean, vl), st1.normalizer, vl);
        x2 = __riscv_vfmul_vf_f32m2(__riscv_vfsub_vf_f32m2(x2, st2.mean, vl), st2.normalizer, vl);
        x3 = __riscv_vfmul_vf_f32m2(__riscv_vfsub_vf_f32m2(x3, st3.mean, vl), st3.normalizer, vl);

        if constexpr (HasBeta) {
            x0 = __riscv_vfmadd_vv_f32m2(x0, vgamma, vbeta, vl);
            x1 = __riscv_vfmadd_vv_f32m2(x1, vgamma, vbeta, vl);
            x2 = __riscv_vfmadd_vv_f32m2(x2, vgamma, vbeta, vl);
            x3 = __riscv_vfmadd_vv_f32m2(x3, vgamma, vbeta, vl);
        } else {
            x0 = __riscv_vfmul_vv_f32m2(x0, vgamma, vl);
            x1 = __riscv_vfmul_vv_f32m2(x1, vgamma, vl);
            x2 = __riscv_vfmul_vv_f32m2(x2, vgamma, vl);
            x3 = __riscv_vfmul_vv_f32m2(x3, vgamma, vl);
        }

        __riscv_vse32_v_f32m2(reinterpret_cast<float *>(args.output.Row(row)), x0, vl);
        __riscv_vse32_v_f32m2(reinterpret_cast<float *>(args.output.Row(row + 1)), x1, vl);
        __riscv_vse32_v_f32m2(reinterpret_cast<float *>(args.output.Row(row + 2)), x2, vl);
        __riscv_vse32_v_f32m2(reinterpret_cast<float *>(args.output.Row(row + 3)), x3, vl);
    }
    for (; row < args.n; ++row) {
        vfloat32m2_t x  = __riscv_vle32_v_f32m2(reinterpret_cast<const float *>(args.input.Row(row)), vl);
        vfloat32m2_t sq = __riscv_vfmul_vv_f32m2(x, x, vl);
        const float  s  = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(x, vzero, vl));
        const float  q  = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m2_f32m1(sq, vzero, vl));
        const auto st = LayerMomentStatsF32(s, q, inv_c, args.epsilon, [&]() -> LayerMomentsF32 {
            return {
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m2_f32m1(x, vzero, vl)),
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m2_f32m1(sq, vzero, vl)),
            };
        });
        x             = __riscv_vfmul_vf_f32m2(__riscv_vfsub_vf_f32m2(x, st.mean, vl), st.normalizer, vl);
        if constexpr (HasBeta) {
            x = __riscv_vfmadd_vv_f32m2(x, vgamma, vbeta, vl);
        } else {
            x = __riscv_vfmul_vv_f32m2(x, vgamma, vl);
        }
        __riscv_vse32_v_f32m2(reinterpret_cast<float *>(args.output.Row(row)), x, vl);
    }
}

// Strict VLA Tier 3 (c <= VLMAX(e32m4)): 2-row single-pass register-resident
// Register budget: vg(4) + vb(4) + vzero(1) + x0..x1(8) + sq0..sq1(8) = 25 / 32 regs (0 spills).
template <bool HasBeta>
static void LayerNormF32Tier3M4(const NormArgs & args, size_t vl) {
    const float        inv_c  = 1.0f / static_cast<float>(args.c);
    const vfloat32m4_t vgamma = __riscv_vle32_v_f32m4(static_cast<const float *>(args.gamma), vl);
    vfloat32m4_t       vbeta{};
    if constexpr (HasBeta) {
        vbeta = __riscv_vle32_v_f32m4(static_cast<const float *>(args.beta), vl);
    }
    const vfloat32m1_t vzero = __riscv_vfmv_s_f_f32m1(0.0f, 1);

    int64_t row = 0;
    for (; row + 1 < args.n; row += 2) {
        vfloat32m4_t x0  = __riscv_vle32_v_f32m4(reinterpret_cast<const float *>(args.input.Row(row)), vl);
        vfloat32m4_t x1  = __riscv_vle32_v_f32m4(reinterpret_cast<const float *>(args.input.Row(row + 1)), vl);
        vfloat32m4_t sq0 = __riscv_vfmul_vv_f32m4(x0, x0, vl);
        vfloat32m4_t sq1 = __riscv_vfmul_vv_f32m4(x1, x1, vl);

        const float s0 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(x0, vzero, vl));
        const float s1 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(x1, vzero, vl));
        const float q0 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sq0, vzero, vl));
        const float q1 = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sq1, vzero, vl));

        const auto st0 = LayerMomentStatsF32(s0, q0, inv_c, args.epsilon, [&]() -> LayerMomentsF32 {
            return {
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m4_f32m1(x0, vzero, vl)),
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m4_f32m1(sq0, vzero, vl)),
            };
        });
        const auto st1 = LayerMomentStatsF32(s1, q1, inv_c, args.epsilon, [&]() -> LayerMomentsF32 {
            return {
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m4_f32m1(x1, vzero, vl)),
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m4_f32m1(sq1, vzero, vl)),
            };
        });

        x0 = __riscv_vfmul_vf_f32m4(__riscv_vfsub_vf_f32m4(x0, st0.mean, vl), st0.normalizer, vl);
        x1 = __riscv_vfmul_vf_f32m4(__riscv_vfsub_vf_f32m4(x1, st1.mean, vl), st1.normalizer, vl);

        if constexpr (HasBeta) {
            x0 = __riscv_vfmadd_vv_f32m4(x0, vgamma, vbeta, vl);
            x1 = __riscv_vfmadd_vv_f32m4(x1, vgamma, vbeta, vl);
        } else {
            x0 = __riscv_vfmul_vv_f32m4(x0, vgamma, vl);
            x1 = __riscv_vfmul_vv_f32m4(x1, vgamma, vl);
        }

        __riscv_vse32_v_f32m4(reinterpret_cast<float *>(args.output.Row(row)), x0, vl);
        __riscv_vse32_v_f32m4(reinterpret_cast<float *>(args.output.Row(row + 1)), x1, vl);
    }
    if (row < args.n) {
        vfloat32m4_t x  = __riscv_vle32_v_f32m4(reinterpret_cast<const float *>(args.input.Row(row)), vl);
        vfloat32m4_t sq = __riscv_vfmul_vv_f32m4(x, x, vl);
        const float  s  = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(x, vzero, vl));
        const float  q  = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sq, vzero, vl));
        const auto st = LayerMomentStatsF32(s, q, inv_c, args.epsilon, [&]() -> LayerMomentsF32 {
            return {
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m4_f32m1(x, vzero, vl)),
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m4_f32m1(sq, vzero, vl)),
            };
        });
        x             = __riscv_vfmul_vf_f32m4(__riscv_vfsub_vf_f32m4(x, st.mean, vl), st.normalizer, vl);
        if constexpr (HasBeta) {
            x = __riscv_vfmadd_vv_f32m4(x, vgamma, vbeta, vl);
        } else {
            x = __riscv_vfmul_vv_f32m4(x, vgamma, vl);
        }
        __riscv_vse32_v_f32m4(reinterpret_cast<float *>(args.output.Row(row)), x, vl);
    }
}

// Strict VLA Tier 4 (c > VLMAX(e32m4)): 2-row tiled fallback using vfredusum + vfmadd + fsqrt.d
template <bool HasBeta>
static void LayerNormF32Tier4Wide(const NormArgs & args) {
    const float        inv_c  = 1.0f / static_cast<float>(args.c);
    const size_t       max_vl = __riscv_vsetvlmax_e32m4();
    const vfloat32m1_t vzero  = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    const auto *       gamma  = static_cast<const float *>(args.gamma);
    const auto *       beta   = static_cast<const float *>(args.beta);

    int64_t row = 0;
    for (; row + 1 < args.n; row += 2) {
        const auto * in0  = reinterpret_cast<const float *>(args.input.Row(row));
        const auto * in1  = reinterpret_cast<const float *>(args.input.Row(row + 1));
        auto *       out0 = reinterpret_cast<float *>(args.output.Row(row));
        auto *       out1 = reinterpret_cast<float *>(args.output.Row(row + 1));

        vfloat32m4_t sum0 = __riscv_vfmv_v_f_f32m4(0.0f, max_vl);
        vfloat32m4_t sq0  = sum0;
        vfloat32m4_t sum1 = sum0;
        vfloat32m4_t sq1  = sum0;
        for (int64_t ci = 0; ci < args.c;) {
            const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(args.c - ci));
            vfloat32m4_t x0 = __riscv_vle32_v_f32m4(in0 + ci, vl);
            vfloat32m4_t x1 = __riscv_vle32_v_f32m4(in1 + ci, vl);
            sum0            = __riscv_vfadd_vv_f32m4_tu(sum0, sum0, x0, vl);
            sq0             = __riscv_vfmacc_vv_f32m4_tu(sq0, x0, x0, vl);
            sum1            = __riscv_vfadd_vv_f32m4_tu(sum1, sum1, x1, vl);
            sq1             = __riscv_vfmacc_vv_f32m4_tu(sq1, x1, x1, vl);
            ci += static_cast<int64_t>(vl);
        }
        const float s0  = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sum0, vzero, max_vl));
        const float q0  = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sq0, vzero, max_vl));
        const float s1  = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sum1, vzero, max_vl));
        const float q1  = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sq1, vzero, max_vl));
        const auto  st0 = LayerMomentStatsF32(s0, q0, inv_c, args.epsilon, [&]() -> LayerMomentsF32 {
            return {
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m4_f32m1(sum0, vzero, max_vl)),
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m4_f32m1(sq0, vzero, max_vl)),
            };
        });
        const auto  st1 = LayerMomentStatsF32(s1, q1, inv_c, args.epsilon, [&]() -> LayerMomentsF32 {
            return {
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m4_f32m1(sum1, vzero, max_vl)),
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m4_f32m1(sq1, vzero, max_vl)),
            };
        });

        for (int64_t ci = 0; ci < args.c;) {
            const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(args.c - ci));
            vfloat32m4_t vg = __riscv_vle32_v_f32m4(gamma + ci, vl);
            vfloat32m4_t y0 = __riscv_vfmul_vf_f32m4(__riscv_vfsub_vf_f32m4(__riscv_vle32_v_f32m4(in0 + ci, vl), st0.mean, vl), st0.normalizer, vl);
            vfloat32m4_t y1 = __riscv_vfmul_vf_f32m4(__riscv_vfsub_vf_f32m4(__riscv_vle32_v_f32m4(in1 + ci, vl), st1.mean, vl), st1.normalizer, vl);
            if constexpr (HasBeta) {
                vfloat32m4_t vb = __riscv_vle32_v_f32m4(beta + ci, vl);
                y0              = __riscv_vfmadd_vv_f32m4(y0, vg, vb, vl);
                y1              = __riscv_vfmadd_vv_f32m4(y1, vg, vb, vl);
            } else {
                y0 = __riscv_vfmul_vv_f32m4(y0, vg, vl);
                y1 = __riscv_vfmul_vv_f32m4(y1, vg, vl);
            }
            __riscv_vse32_v_f32m4(out0 + ci, y0, vl);
            __riscv_vse32_v_f32m4(out1 + ci, y1, vl);
            ci += static_cast<int64_t>(vl);
        }
    }
    if (row < args.n) {
        const auto * in0  = reinterpret_cast<const float *>(args.input.Row(row));
        auto *       out0 = reinterpret_cast<float *>(args.output.Row(row));
        vfloat32m4_t sum0 = __riscv_vfmv_v_f_f32m4(0.0f, max_vl);
        vfloat32m4_t sq0  = sum0;
        for (int64_t ci = 0; ci < args.c;) {
            const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(args.c - ci));
            vfloat32m4_t x0 = __riscv_vle32_v_f32m4(in0 + ci, vl);
            sum0            = __riscv_vfadd_vv_f32m4_tu(sum0, sum0, x0, vl);
            sq0             = __riscv_vfmacc_vv_f32m4_tu(sq0, x0, x0, vl);
            ci += static_cast<int64_t>(vl);
        }
        const float s0  = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sum0, vzero, max_vl));
        const float q0  = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(sq0, vzero, max_vl));
        const auto  st0 = LayerMomentStatsF32(s0, q0, inv_c, args.epsilon, [&]() -> LayerMomentsF32 {
            return {
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m4_f32m1(sum0, vzero, max_vl)),
                __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredosum_vs_f32m4_f32m1(sq0, vzero, max_vl)),
            };
        });
        for (int64_t ci = 0; ci < args.c;) {
            const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(args.c - ci));
            vfloat32m4_t vg = __riscv_vle32_v_f32m4(gamma + ci, vl);
            vfloat32m4_t y0 = __riscv_vfmul_vf_f32m4(__riscv_vfsub_vf_f32m4(__riscv_vle32_v_f32m4(in0 + ci, vl), st0.mean, vl), st0.normalizer, vl);
            if constexpr (HasBeta) {
                vfloat32m4_t vb = __riscv_vle32_v_f32m4(beta + ci, vl);
                y0              = __riscv_vfmadd_vv_f32m4(y0, vg, vb, vl);
            } else {
                y0 = __riscv_vfmul_vv_f32m4(y0, vg, vl);
            }
            __riscv_vse32_v_f32m4(out0 + ci, y0, vl);
            ci += static_cast<int64_t>(vl);
        }
    }
}

static void RunLayerNormF32Contiguous(const NormArgs & args) {
    if (args.n <= 0 || args.c <= 0) {
        return;
    }
    const size_t c        = static_cast<size_t>(args.c);
    const size_t vlmax_m1 = __riscv_vsetvlmax_e32m1();
    const size_t vlmax_m2 = __riscv_vsetvlmax_e32m2();
    const size_t vlmax_m4 = __riscv_vsetvlmax_e32m4();
    const bool   has_beta = (args.beta != nullptr);

    if (c <= vlmax_m1) {
        const size_t vl = __riscv_vsetvl_e32m1(c);
        if (has_beta) LayerNormF32Tier1M1<true>(args, vl);
        else          LayerNormF32Tier1M1<false>(args, vl);
    } else if (c <= vlmax_m2) {
        const size_t vl = __riscv_vsetvl_e32m2(c);
        if (has_beta) LayerNormF32Tier2M2<true>(args, vl);
        else          LayerNormF32Tier2M2<false>(args, vl);
    } else if (c <= vlmax_m4) {
        const size_t vl = __riscv_vsetvl_e32m4(c);
        if (has_beta) LayerNormF32Tier3M4<true>(args, vl);
        else          LayerNormF32Tier3M4<false>(args, vl);
    } else {
        if (has_beta) LayerNormF32Tier4Wide<true>(args);
        else          LayerNormF32Tier4Wide<false>(args);
    }
}

template <typename T> struct NormRows<NormKind::kLayer, T, T> {
    template <bool input_contiguous, bool output_contiguous> static void RunRows(const NormArgs & args) {
        if constexpr (std::is_same_v<T, float> && input_contiguous && output_contiguous) {
            RunLayerNormF32Contiguous(args);
            return;
        }
        int64_t row = 0;
        for (; row + 1 < args.n; row += 2) {
            LayerRows<T, input_contiguous, output_contiguous, true>(args, row);
        }
        if (row < args.n) {
            LayerRows<T, input_contiguous, output_contiguous, false>(args, row);
        }
    }

    static void Run(const NormArgs & args) {
        // C=1 retains upstream scalar arithmetic, including epsilon=0 -> NaN.
        if (args.c == 1) {
            scalar::spe_layernorm_nc<T>(args.input.data, args.input.offset, args.input.row_stride,
                                        args.input.channel_stride, const_cast<void *>(args.gamma), 0,
                                        const_cast<void *>(args.beta), 0, args.output.data, args.output.offset,
                                        args.output.row_stride, args.output.channel_stride, args.n, args.c,
                                        args.epsilon, nullptr);
            return;
        }
        if (args.input.channel_stride == sizeof(T)) {
            if (args.output.channel_stride == sizeof(T)) {
                RunRows<true, true>(args);
            } else {
                RunRows<true, false>(args);
            }
        } else {
            if (args.output.channel_stride == sizeof(T)) {
                RunRows<false, true>(args);
            } else {
                RunRows<false, false>(args);
            }
        }
    }
};
}  // namespace

template <typename in_type>
void spe_layernorm_nc(void *  in,
                      int64_t in_offset,
                      int64_t in_row_stride,
                      int64_t in_chan_stride,
                      void *  gamma,
                      int64_t gamma_offset,
                      void *  beta,
                      int64_t beta_offset,
                      void *  out,
                      int64_t out_offset,
                      int64_t out_row_stride,
                      int64_t out_chan_stride,
                      int64_t n,
                      int64_t c,
                      float   epsilon,
                      void *  workspace) {
    (void) workspace;
    static_assert(std::is_same_v<in_type, float> || std::is_same_v<in_type, _spe_fp16_>);
    assert(n > 0 && c > 0);
    assert(epsilon >= 0.f);
    assert(in_chan_stride > 0 && out_chan_stride > 0);
    NormArgs args{
        { in,  in_offset,  in_row_stride,  in_chan_stride  },
        { out, out_offset, out_row_stride, out_chan_stride },
        gamma,
        n,
        c,
        epsilon
    };
    args.gamma = static_cast<const int8_t *>(gamma) + gamma_offset;
    args.beta  = beta ? static_cast<const int8_t *>(beta) + beta_offset : nullptr;
    NormRows<NormKind::kLayer, in_type, in_type>::Run(args);
}

template <typename InT, typename OutT>
void spe_rms_norm_nc(void *  in,
                     int64_t in_offset,
                     int64_t in_row_stride,
                     int64_t in_chan_stride,
                     void *  gamma,
                     void *  out,
                     int64_t out_offset,
                     int64_t out_row_stride,
                     int64_t out_chan_stride,
                     int64_t n,
                     int64_t c,
                     float   epsilon) {
    NormArgs args{
        { in,  in_offset,  in_row_stride,  in_chan_stride  },
        { out, out_offset, out_row_stride, out_chan_stride },
        gamma,
        n,
        c,
        epsilon
    };
    NormRows<NormKind::kRms, InT, OutT>::Run(args);
}

template <typename InT, typename OutT>
void spe_simplified_layer_norm_nc(void *  in,
                                  int64_t in_offset,
                                  int64_t in_row_stride,
                                  int64_t in_chan_stride,
                                  void *  gamma,
                                  void *  out,
                                  int64_t out_offset,
                                  int64_t out_row_stride,
                                  int64_t out_chan_stride,
                                  float * inverse,
                                  int64_t n,
                                  int64_t c,
                                  float   epsilon) {
    NormArgs args{
        { in,  in_offset,  in_row_stride,  in_chan_stride  },
        { out, out_offset, out_row_stride, out_chan_stride },
        gamma,
        n,
        c,
        epsilon
    };
    args.inverse = inverse;
    NormRows<NormKind::kSimplified, InT, OutT>::Run(args);
}

template <typename InT, typename OutT>
void spe_skip_simplified_layer_norm_nc(void *  in,
                                       int64_t in_offset,
                                       int64_t in_row_stride,
                                       int64_t in_chan_stride,
                                       void *  gamma,
                                       void *  skip,
                                       void *  pre_bias,
                                       void *  out,
                                       int64_t out_offset,
                                       int64_t out_row_stride,
                                       int64_t out_chan_stride,
                                       void *  residual,
                                       float * mean,
                                       float * inverse,
                                       int64_t n,
                                       int64_t c,
                                       float   epsilon) {
    NormArgs args{
        { in,  in_offset,  in_row_stride,  in_chan_stride  },
        { out, out_offset, out_row_stride, out_chan_stride },
        gamma,
        n,
        c,
        epsilon
    };
    args.inverse  = inverse;
    args.skip     = skip;
    args.pre_bias = pre_bias;
    args.residual = residual;
    args.mean     = mean;
    NormRows<NormKind::kSkipSimplified, InT, OutT>::Run(args);
}

#define INSTANTIATE_NORM_PAIR(InT, OutT)                                                                              \
    template void spe_rms_norm_nc<InT, OutT>(void *, int64_t, int64_t, int64_t, void *, void *, int64_t, int64_t,     \
                                             int64_t, int64_t, int64_t, float);                                       \
    template void spe_simplified_layer_norm_nc<InT, OutT>(void *, int64_t, int64_t, int64_t, void *, void *, int64_t, \
                                                          int64_t, int64_t, float *, int64_t, int64_t, float);        \
    template void spe_skip_simplified_layer_norm_nc<InT, OutT>(void *, int64_t, int64_t, int64_t, void *, void *,     \
                                                               void *, void *, int64_t, int64_t, int64_t, void *,     \
                                                               float *, float *, int64_t, int64_t, float);

INSTANTIATE_NORM_PAIR(float, float)
INSTANTIATE_NORM_PAIR(float, _spe_fp16_)
INSTANTIATE_NORM_PAIR(_spe_fp16_, float)
INSTANTIATE_NORM_PAIR(_spe_fp16_, _spe_fp16_)

#undef INSTANTIATE_NORM_PAIR

#define INSTANTIATE_NORM_TYPE(T)                                                                                   \
    template void spe_layernorm_nc<T>(void *, int64_t, int64_t, int64_t, void *, int64_t, void *, int64_t, void *, \
                                      int64_t, int64_t, int64_t, int64_t, int64_t, float, void *);

INSTANTIATE_NORM_TYPE(float)
INSTANTIATE_NORM_TYPE(_spe_fp16_)

#undef INSTANTIATE_NORM_TYPE

}  // namespace mlir::speir::spekernel::rvv
