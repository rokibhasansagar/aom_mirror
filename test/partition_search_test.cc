/*
 * Copyright (c) 2026, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"
#include "config/av1_rtcd.h"

#include "aom_ports/aom_timer.h"
#include "test/acm_random.h"
#include "test/register_state_check.h"

namespace {

using SubBlock4x4VarLbdFunc = void (*)(const uint8_t *src, int src_stride,
                                       int bw, int bh, int *vars,
                                       int var_stride, int *min_var,
                                       int *max_var);

class SubBlock4x4VarLbdTest
    : public ::testing::TestWithParam<SubBlock4x4VarLbdFunc> {
 public:
  SubBlock4x4VarLbdTest()
      : target_func_(GetParam()),
        rnd_(libaom_test::ACMRandom::DeterministicSeed()) {}

 protected:
  void CheckBlock(const uint8_t *src, int stride, int bw, int bh) {
    const int bw_mi = (bw + 3) >> 2;
    const int bh_mi = (bh + 3) >> 2;
    const int var_stride = bw_mi + 3;
    const int kCanary = -0x1234567;
    const int kLead = 4;
    const int kTrail = var_stride;
    const size_t body = (bh_mi > 0 && var_stride > 0)
                            ? static_cast<size_t>(bh_mi * var_stride)
                            : 1;
    std::vector<int> ref_vars(static_cast<size_t>(kLead) + body + kTrail,
                              kCanary);
    std::vector<int> mod_vars(static_cast<size_t>(kLead) + body + kTrail,
                              kCanary);
    int ref_min = -1, ref_max = -1;
    int mod_min = -1, mod_max = -1;

    av1_sub_block_4x4_var_lbd_c(src, stride, bw, bh, ref_vars.data() + kLead,
                                var_stride, &ref_min, &ref_max);
    API_REGISTER_STATE_CHECK(target_func_(src, stride, bw, bh,
                                          mod_vars.data() + kLead, var_stride,
                                          &mod_min, &mod_max));

    EXPECT_EQ(mod_min, ref_min) << "bw=" << bw << " bh=" << bh;
    EXPECT_EQ(mod_max, ref_max) << "bw=" << bw << " bh=" << bh;
    // Verify leading, right-margin, and trailing canaries remain untouched.
    for (int i = 0; i < kLead; ++i) {
      EXPECT_EQ(mod_vars[i], kCanary) << "lead canary i=" << i;
    }
    for (int r = 0; r < bh_mi; ++r) {
      for (int c = 0; c < bw_mi; ++c) {
        EXPECT_EQ(mod_vars[kLead + r * var_stride + c],
                  ref_vars[kLead + r * var_stride + c])
            << "bw=" << bw << " bh=" << bh << " r=" << r << " c=" << c;
      }
      for (int c = bw_mi; c < var_stride; ++c) {
        EXPECT_EQ(mod_vars[kLead + r * var_stride + c], kCanary)
            << "right-margin canary r=" << r << " c=" << c;
      }
    }
    for (int i = 0; i < kTrail; ++i) {
      EXPECT_EQ(mod_vars[kLead + body + i], kCanary) << "trail canary i=" << i;
    }

    // Cross-check C reference against aom_variance4x4_c on zero reference.
    static const uint8_t kZeros[16] = { 0 };
    for (int i = 0; i < bh; i += 4) {
      for (int j = 0; j < bw; j += 4) {
        unsigned int sse = 0;
        const int expected = static_cast<int>(
            aom_variance4x4_c(src + static_cast<ptrdiff_t>(i) * stride + j,
                              stride, kZeros, 0, &sse));
        EXPECT_EQ(ref_vars[kLead + (i >> 2) * var_stride + (j >> 2)], expected)
            << "bw=" << bw << " bh=" << bh << " i=" << i << " j=" << j;
      }
    }
  }

  SubBlock4x4VarLbdFunc target_func_;
  libaom_test::ACMRandom rnd_;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SubBlock4x4VarLbdTest);

TEST_P(SubBlock4x4VarLbdTest, RandomAndEdgeCases) {
  static const int kDims[] = { 4, 8, 12, 16, 20, 28, 32, 60, 64, 124, 128 };
  for (int bw : kDims) {
    for (int bh : { 4, 8, 12, 16, 60, 64, 124, 128 }) {
      const int stride = bw + 13;  // Unaligned stride.
      // Extra 8 bytes allow testing misaligned src base pointers (+1/+3/+7).
      std::vector<uint8_t> buf(static_cast<size_t>(stride * bh) + 8);

      // Random input with base alignment offset.
      for (auto &px : buf) px = rnd_.Rand8();
      for (int align : { 0, 1, 3, 7 }) {
        CheckBlock(buf.data() + align, stride, bw, bh);
      }

      // Extreme contrast checkerboard (max possible variance).
      for (int r = 0; r < bh; ++r) {
        for (int c = 0; c < bw; ++c) {
          buf[r * stride + c] = ((r + c) & 1) ? 255 : 0;
        }
      }
      CheckBlock(buf.data(), stride, bw, bh);

      // Flat 255 (zero variance, maximum sum).
      std::fill(buf.begin(), buf.end(), static_cast<uint8_t>(255));
      CheckBlock(buf.data(), stride, bw, bh);
    }
  }
}

TEST_P(SubBlock4x4VarLbdTest, DISABLED_Speed) {
  const int kRuns = 20000;
  static const uint8_t kZeros[16] = { 0 };
  const std::pair<int, int> kSpeedDims[] = {
    { 60, 60 }, { 64, 64 }, { 124, 124 }, { 128, 128 }
  };
  for (const auto &dims : kSpeedDims) {
    const int bw = dims.first;
    const int bh = dims.second;
    const int stride = bw + 16;
    const int bw_mi = bw >> 2;
    const int bh_mi = bh >> 2;
    std::vector<uint8_t> src(static_cast<size_t>(stride * bh));
    for (auto &px : src) px = rnd_.Rand8();
    std::vector<int> vars(static_cast<size_t>(bw_mi * bh_mi));
    int vmin = 0, vmax = 0;

    aom_usec_timer timer;
    aom_usec_timer_start(&timer);
    for (int i = 0; i < kRuns; ++i) {
      int r_min = INT_MAX, r_max = 0;
      for (int r = 0; r < bh; r += 4) {
        for (int c = 0; c < bw; c += 4) {
          unsigned int sse = 0;
          const int var = static_cast<int>(aom_variance4x4(
              src.data() + static_cast<ptrdiff_t>(r) * stride + c, stride,
              kZeros, 0, &sse));
          vars[(r >> 2) * bw_mi + (c >> 2)] = var;
          r_min = std::min(r_min, var);
          r_max = std::max(r_max, var);
        }
      }
      vmin = r_min;
      vmax = r_max;
    }
    aom_usec_timer_mark(&timer);
    const double var4x4_time =
        static_cast<double>(aom_usec_timer_elapsed(&timer));
    const int sink_var4x4 = vmin ^ vmax ^ vars[0];

    aom_usec_timer_start(&timer);
    for (int i = 0; i < kRuns; ++i) {
      av1_sub_block_4x4_var_lbd_c(src.data(), stride, bw, bh, vars.data(),
                                  bw_mi, &vmin, &vmax);
    }
    aom_usec_timer_mark(&timer);
    const double c_time = static_cast<double>(aom_usec_timer_elapsed(&timer));
    const int sink_c = vmin ^ vmax ^ vars[0];

    aom_usec_timer_start(&timer);
    for (int i = 0; i < kRuns; ++i) {
      target_func_(src.data(), stride, bw, bh, vars.data(), bw_mi, &vmin,
                   &vmax);
    }
    aom_usec_timer_mark(&timer);
    const double opt_time = static_cast<double>(aom_usec_timer_elapsed(&timer));
    const int sink_opt = vmin ^ vmax ^ vars[0];
    EXPECT_EQ(sink_opt, sink_c);
    EXPECT_EQ(sink_opt, sink_var4x4);
    printf(
        "SubBlock4x4VarLbd %dx%d: var4x4=%.1f us  C=%.1f us  opt=%.1f us  "
        "vs_C=%.2fx  vs_var4x4=%.2fx\n",
        bw, bh, var4x4_time, c_time, opt_time, c_time / opt_time,
        var4x4_time / opt_time);
  }
}

INSTANTIATE_TEST_SUITE_P(C, SubBlock4x4VarLbdTest,
                         ::testing::Values(av1_sub_block_4x4_var_lbd_c));

#if HAVE_SSE2
INSTANTIATE_TEST_SUITE_P(SSE2, SubBlock4x4VarLbdTest,
                         ::testing::Values(av1_sub_block_4x4_var_lbd_sse2));
#endif

}  // namespace
