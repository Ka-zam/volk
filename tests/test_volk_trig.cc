/* -*- c++ -*- */
/*
 * This file is part of VOLK.
 *
 * SPDX-License-Identifier: LGPL-3.0-or-later
 */

#include "volk_test.h"

#include <gtest/gtest.h>
#include <volk/volk.h>

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <string>

namespace {

struct TrigKernel {
    decltype(&volk_32f_sin_32f_manual) run;
    volk_func_desc_t descriptor;
    float (*reference)(float);
};

TEST(VolkTrig, FmaRangeReductionAndFallback)
{
    constexpr float cutoff = 0x1p20f;
    constexpr float infinity = std::numeric_limits<float>::infinity();
    constexpr float pi = std::numbers::pi_v<float>;
    const std::array fast_angles{ 0.0f,          -0.0f,  pi,      -pi / 2,
                                  0x1.921f8p+0f, cutoff, -cutoff, -0.75f };
    const std::array fallback_angles{
        std::nextafter(cutoff, infinity),
        std::nextafter(-cutoff, -infinity),
        std::numeric_limits<float>::max(),
        -std::numeric_limits<float>::max(),
        infinity,
        -infinity,
        std::numeric_limits<float>::quiet_NaN(),
        1.0f,
    };
    const std::array kernels{
        TrigKernel{ volk_32f_sin_32f_manual, volk_32f_sin_32f_get_func_desc(), std::sin },
        TrigKernel{ volk_32f_cos_32f_manual, volk_32f_cos_32f_get_func_desc(), std::cos },
    };

    bool tested = false;
    for (const auto& kernel : kernels) {
        for (const auto& impl : get_kernel_implementation_name_list(kernel.descriptor)) {
            if (!impl.ends_with("_avx2_fma") && !impl.ends_with("_avx512f")) {
                continue;
            }
            tested = true;
            const unsigned int width = impl.ends_with("_avx512f") ? 16 : 8;
            const unsigned int offset = is_aligned_implementation_name(impl) ? 0 : 1;
            const unsigned int count = 2 * width + 3;
            alignas(64) std::array<float, 36> input{};
            alignas(64) std::array<float, 36> output{};
            for (unsigned int i = 0; i < count; ++i) {
                input[offset + i] = i < width
                                        ? fast_angles[i % fast_angles.size()]
                                        : fallback_angles[i % fallback_angles.size()];
            }

            kernel.run(
                output.data() + offset, input.data() + offset, count, impl.c_str());
            for (unsigned int i = 0; i < count; ++i) {
                const float angle = input[offset + i];
                const float expected = kernel.reference(angle);
                SCOPED_TRACE(testing::Message() << impl << " angle " << angle);
                if (std::isnan(expected)) {
                    EXPECT_TRUE(std::isnan(output[offset + i]));
                } else {
                    EXPECT_NEAR(output[offset + i], expected, 2.4e-7f);
                    EXPECT_LE(std::abs(output[offset + i]), 1.0f);
                }
            }
        }
    }
    if (!tested) {
        GTEST_SKIP() << "No AVX2/FMA or AVX-512 implementations";
    }
}

} // namespace
