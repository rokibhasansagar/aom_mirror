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

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <set>
#include <utility>
#include <vector>

#include "config/av1_rtcd.h"
#include "aom_ports/mem.h"
#include "av1/common/common_data.h"
#include "av1/common/convolve.h"
#include "gtest/gtest.h"
#include "test/acm_random.h"

namespace {

#if CONFIG_AV1_HIGHBITDEPTH
struct FacadeParam {
  int width;
  int height;
  int bit_depth;
};

std::ostream &operator<<(std::ostream &os, const FacadeParam &param) {
  return os << param.width << "x" << param.height << " bd=" << param.bit_depth;
}

std::vector<FacadeParam> GetFacadeParams() {
  std::set<std::pair<int, int>> sizes;
  for (int b = BLOCK_4X4; b < BLOCK_SIZES_ALL; ++b) {
    const int w = block_size_wide[b];
    const int h = block_size_high[b];
    sizes.insert({ w, h });
    if (w == 4 || h == 4) sizes.insert({ w / 2, h / 2 });
  }
  std::vector<FacadeParam> params;
  for (const auto &size : sizes) {
    for (int bd : { 8, 10, 12 }) {
      params.push_back({ size.first, size.second, bd });
    }
  }
  return params;
}

class AV1HighbdIntraBCFacadeTest
    : public ::testing::TestWithParam<FacadeParam> {};

TEST_P(AV1HighbdIntraBCFacadeTest, PhasesAndOutputBounds) {
  const auto &param = GetParam();
  const int width = param.width;
  const int height = param.height;
  const int bd = param.bit_depth;
  const int src_stride = width + 17;
  const int dst_stride = width + 3;
  constexpr size_t kOffset = 33;
  constexpr int kGuard = 32;
  constexpr uint16_t kReferenceGuard = 0xa5a5;
  constexpr uint16_t kTestGuard = 0x5a5a;
  std::vector<uint16_t> src(kOffset + src_stride * (height + 4) + kGuard);
  std::vector<uint16_t> reference(kOffset + dst_stride * height + kGuard);
  std::vector<uint16_t> test(reference.size());
  libaom_test::ACMRandom random(libaom_test::ACMRandom::DeterministicSeed());
  const InterpFilterParams *filters[2] = { &av1_intrabc_filter_params,
                                           &av1_intrabc_filter_params };
  for (int pattern = 0; pattern < 2; ++pattern) {
    const int max_value = (1 << bd) - 1;
    for (auto &pixel : src) {
      pixel = pattern == 0 ? max_value : random.Rand16() & max_value;
    }
    const std::vector<uint16_t> saved_src = src;
    const uint16_t *input = src.data() + kOffset;
    for (int phase = 0; phase < 4; ++phase) {
      const int sub_x = (phase & 1) ? 8 : 0;
      const int sub_y = (phase & 2) ? 8 : 0;
      SCOPED_TRACE(::testing::Message() << "pattern=" << pattern << " sub_x="
                                        << sub_x << " sub_y=" << sub_y);
      auto expected_pixel = [&](size_t x, size_t y) {
        const uint16_t *p = input + y * src_stride + x;
        unsigned sum = p[0];
        if (sub_x) sum += p[1];
        if (sub_y) sum += p[src_stride];
        if (sub_x && sub_y) sum += p[src_stride + 1];
        const int shift = (sub_x != 0) + (sub_y != 0);
        return static_cast<uint16_t>(shift ? (sum + (1 << (shift - 1))) >> shift
                                           : sum);
      };
      for (size_t i = 0; i < reference.size(); ++i) {
        reference[i] = kReferenceGuard;
        test[i] = kTestGuard;
      }
      for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
          const uint16_t poison = static_cast<uint16_t>(~expected_pixel(x, y));
          reference[kOffset + y * dst_stride + x] = poison;
          test[kOffset + y * dst_stride + x] = poison;
        }
      }
      uint16_t *ref = reference.data() + kOffset;
      ConvolveParams ref_params = get_conv_params(0, 0, bd);
      if (sub_x && sub_y) {
        av1_highbd_convolve_2d_sr_intrabc_c(
            input, src_stride, ref, dst_stride, width, height, filters[0],
            filters[1], sub_x, sub_y, &ref_params, bd);
      } else if (sub_x) {
        av1_highbd_convolve_x_sr_intrabc_c(input, src_stride, ref, dst_stride,
                                           width, height, filters[0], sub_x,
                                           &ref_params, bd);
      } else if (sub_y) {
        av1_highbd_convolve_y_sr_intrabc_c(input, src_stride, ref, dst_stride,
                                           width, height, filters[1], sub_y,
                                           bd);
      } else {
        for (int y = 0; y < height; ++y) {
          for (int x = 0; x < width; ++x) {
            ref[y * dst_stride + x] = input[y * src_stride + x];
          }
        }
      }
      ASSERT_TRUE(src == saved_src);
      ConvolveParams test_params = get_conv_params(0, 0, bd);
      av1_highbd_convolve_2d_facade(
          CONVERT_TO_BYTEPTR(src.data() + kOffset), src_stride,
          CONVERT_TO_BYTEPTR(test.data() + kOffset), dst_stride, width, height,
          filters, sub_x, 16, sub_y, 16, 0, &test_params, bd);
      ASSERT_TRUE(src == saved_src);
      for (size_t i = 0; i < test.size(); ++i) {
        const size_t relative = i >= kOffset ? i - kOffset : test.size();
        const size_t x = relative % dst_stride;
        const size_t y = relative / dst_stride;
        const bool active = i >= kOffset && y < static_cast<size_t>(height) &&
                            x < static_cast<size_t>(width);
        ASSERT_EQ(active ? expected_pixel(x, y) : kReferenceGuard, reference[i])
            << "reference index=" << i;
        ASSERT_EQ(active ? expected_pixel(x, y) : kTestGuard, test[i])
            << "facade index=" << i;
      }
    }
  }
}

// Use the architecture prefix for the implementation selected by RTCD.
#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(NEON, AV1HighbdIntraBCFacadeTest,
                         ::testing::ValuesIn(GetFacadeParams()));
#elif HAVE_RVV
INSTANTIATE_TEST_SUITE_P(RVV, AV1HighbdIntraBCFacadeTest,
                         ::testing::ValuesIn(GetFacadeParams()));
#else
INSTANTIATE_TEST_SUITE_P(C, AV1HighbdIntraBCFacadeTest,
                         ::testing::ValuesIn(GetFacadeParams()));
#endif
#endif  // CONFIG_AV1_HIGHBITDEPTH

}  // namespace
