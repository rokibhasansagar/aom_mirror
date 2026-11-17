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
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <ostream>
#include <set>
#include <utility>
#include <vector>

#include "config/av1_rtcd.h"
#include "av1/common/common_data.h"
#include "av1/common/convolve.h"
#include "gtest/gtest.h"
#include "test/acm_random.h"

namespace {

struct LowbdFunctions {
  decltype(&av1_convolve_x_sr_intrabc_c) x;
  decltype(&av1_convolve_y_sr_intrabc_c) y;
  decltype(&av1_convolve_2d_sr_intrabc_c) xy;
};

#if CONFIG_AV1_HIGHBITDEPTH
struct HighbdFunctions {
  decltype(&av1_highbd_convolve_x_sr_intrabc_c) x;
  decltype(&av1_highbd_convolve_y_sr_intrabc_c) y;
  decltype(&av1_highbd_convolve_2d_sr_intrabc_c) xy;
};
#endif

template <typename Functions>
struct TestParam {
  int width;
  int height;
  int bit_depth;
  Functions functions;
};

template <typename Functions>
std::ostream &operator<<(std::ostream &os, const TestParam<Functions> &param) {
  return os << param.width << "x" << param.height << " bd=" << param.bit_depth;
}

template <typename Functions>
std::vector<TestParam<Functions>> GetParams(
    Functions functions, std::initializer_list<int> bit_depths) {
  std::set<std::pair<int, int>> sizes;
  for (int b = BLOCK_4X4; b < BLOCK_SIZES_ALL; ++b) {
    const int w = block_size_wide[b];
    const int h = block_size_high[b];
    sizes.insert({ w, h });
    if (w == 4 || h == 4) sizes.insert({ w / 2, h / 2 });
  }
  std::vector<TestParam<Functions>> params;
  for (const auto &size : sizes) {
    for (int bd : bit_depths) {
      params.push_back({ size.first, size.second, bd, functions });
    }
  }
  return params;
}

enum Operation { kHorizontal, kVertical, kTwoDimensional };

template <typename Pixel>
void FillInput(Pixel *src, int stride, int input_height, int width, int height,
               int bit_depth, int pattern, libaom_test::ACMRandom *random) {
  const int max_value = (1 << bit_depth) - 1;
  for (int y = 0; y < input_height; ++y) {
    for (int x = 0; x < stride; ++x) {
      int value;
      switch (pattern) {
        case 0: value = 0; break;
        case 1: value = max_value; break;
        case 2: value = ((x + y) & 1) ? max_value : 0; break;
        case 3: value = (17 * x + 29 * y) & max_value; break;
        case 4:
          value = (x == width / 2 && y == height / 2) ? max_value : 0;
          break;
        // Each 2x2 sum has the indicated residue modulo four.
        case 5:
        case 6:
        case 7: value = ((x & 1) && (y & 1)) ? pattern - 4 : 0; break;
        case 8: value = max_value - ((x & 1) && (y & 1)); break;
        case 9: value = x & 1; break;
        default: value = random->Rand16() & max_value; break;
      }
      src[y * stride + x] = static_cast<Pixel>(value);
    }
  }
}

template <typename Pixel>
Pixel ExpectedPixel(const Pixel *src, int stride, Operation operation) {
  unsigned sum = src[0];
  if (operation == kHorizontal) return (sum + src[1] + 1) >> 1;
  if (operation == kVertical) return (sum + src[stride] + 1) >> 1;
  return (sum + src[1] + src[stride] + src[stride + 1] + 2) >> 2;
}

// Compare every sample, including the prefix, row padding and suffix.
template <typename Pixel>
void CheckOutput(const std::vector<Pixel> &output, Pixel sentinel,
                 const Pixel *src, int src_stride, size_t offset,
                 int dst_stride, int width, int height, Operation operation) {
  for (size_t i = 0; i < output.size(); ++i) {
    const size_t relative = i >= offset ? i - offset : output.size();
    const size_t y = relative / dst_stride;
    const size_t x = relative % dst_stride;
    const bool active = i >= offset && y < static_cast<size_t>(height) &&
                        x < static_cast<size_t>(width);
    const Pixel expected =
        active ? ExpectedPixel(src + y * src_stride + x, src_stride, operation)
               : sentinel;
    ASSERT_EQ(expected, output[i]) << "index=" << i << " active=" << active;
  }
}

template <typename Pixel, typename Functions, typename Call>
void RunChecks(const TestParam<Functions> &param, Call call) {
  constexpr int kGuard = 32;
  // Padding permits the vector loads used by all current implementations.
  const struct {
    int src_padding;
    int dst_padding;
    int offset;
  } layouts[] = { { 16, 0, 0 }, { 17, 3, 1 }, { 31, 17, 7 } };
  libaom_test::ACMRandom random(libaom_test::ACMRandom::DeterministicSeed());
  for (const auto &layout : layouts) {
    const int src_stride = param.width + layout.src_padding;
    const int dst_stride = param.width + layout.dst_padding;
    const size_t offset = kGuard + layout.offset;
    const int input_height = param.height + 4;
    std::vector<Pixel> input(offset + src_stride * input_height + kGuard);
    std::vector<Pixel> reference(offset + dst_stride * param.height + kGuard);
    std::vector<Pixel> test(reference.size());
    SCOPED_TRACE(::testing::Message()
                 << "src_stride=" << src_stride << " dst_stride=" << dst_stride
                 << " offset=" << offset);
    // Ten directed patterns and four deterministic random buffers.
    for (int pattern = 0; pattern < 14; ++pattern) {
      SCOPED_TRACE(::testing::Message() << "pattern=" << pattern);
      FillInput(input.data() + offset, src_stride, input_height, param.width,
                param.height, param.bit_depth, pattern, &random);
      const std::vector<Pixel> saved_input = input;
      for (int op = kHorizontal; op <= kTwoDimensional; ++op) {
        const Operation operation = static_cast<Operation>(op);
        SCOPED_TRACE(::testing::Message() << "operation=" << op);
        std::fill(reference.begin(), reference.end(), static_cast<Pixel>(0xa5));
        std::fill(test.begin(), test.end(), static_cast<Pixel>(0x5a));
        // An unwritten output pixel must differ from its expected value.
        for (int y = 0; y < param.height; ++y) {
          for (int x = 0; x < param.width; ++x) {
            const Pixel poison = static_cast<Pixel>(
                ~ExpectedPixel(input.data() + offset + y * src_stride + x,
                               src_stride, operation));
            reference[offset + y * dst_stride + x] = poison;
            test[offset + y * dst_stride + x] = poison;
          }
        }
        call(true, input.data() + offset, src_stride, reference.data() + offset,
             dst_stride, operation);
        ASSERT_TRUE(input == saved_input) << "C reference changed the source";
        ASSERT_NO_FATAL_FAILURE(CheckOutput(reference, static_cast<Pixel>(0xa5),
                                            input.data() + offset, src_stride,
                                            offset, dst_stride, param.width,
                                            param.height, operation));
        call(false, input.data() + offset, src_stride, test.data() + offset,
             dst_stride, operation);
        ASSERT_TRUE(input == saved_input) << "Test function changed the source";
        ASSERT_NO_FATAL_FAILURE(CheckOutput(
            test, static_cast<Pixel>(0x5a), input.data() + offset, src_stride,
            offset, dst_stride, param.width, param.height, operation));
      }
    }
  }
}

class IntraBCConvolveTest
    : public ::testing::TestWithParam<TestParam<LowbdFunctions>> {};

TEST_P(IntraBCConvolveTest, PixelAndBufferChecks) {
  const auto &p = GetParam();
  const LowbdFunctions reference = { av1_convolve_x_sr_intrabc_c,
                                     av1_convolve_y_sr_intrabc_c,
                                     av1_convolve_2d_sr_intrabc_c };
  RunChecks<uint8_t>(p, [&](bool use_reference, const uint8_t *src,
                            int src_stride, uint8_t *dst, int dst_stride,
                            Operation operation) {
    const auto &f = use_reference ? reference : p.functions;
    const auto *filter = &av1_intrabc_filter_params;
    ConvolveParams params = get_conv_params_no_round(0, 0, nullptr, 0, 0, 8);
    if (operation == kHorizontal) {
      f.x(src, src_stride, dst, dst_stride, p.width, p.height, filter, 8,
          &params);
    } else if (operation == kVertical) {
      f.y(src, src_stride, dst, dst_stride, p.width, p.height, filter, 8);
    } else {
      f.xy(src, src_stride, dst, dst_stride, p.width, p.height, filter, filter,
           8, 8, &params);
    }
  });
}

INSTANTIATE_TEST_SUITE_P(C, IntraBCConvolveTest,
                         ::testing::ValuesIn(GetParams(
                             LowbdFunctions{ av1_convolve_x_sr_intrabc_c,
                                             av1_convolve_y_sr_intrabc_c,
                                             av1_convolve_2d_sr_intrabc_c },
                             { 8 })));
#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(NEON, IntraBCConvolveTest,
                         ::testing::ValuesIn(GetParams(
                             LowbdFunctions{ av1_convolve_x_sr_intrabc_neon,
                                             av1_convolve_y_sr_intrabc_neon,
                                             av1_convolve_2d_sr_intrabc_neon },
                             { 8 })));
#endif
#if HAVE_RVV
INSTANTIATE_TEST_SUITE_P(RVV, IntraBCConvolveTest,
                         ::testing::ValuesIn(GetParams(
                             LowbdFunctions{ av1_convolve_x_sr_intrabc_rvv,
                                             av1_convolve_y_sr_intrabc_rvv,
                                             av1_convolve_2d_sr_intrabc_rvv },
                             { 8 })));
#endif

#if CONFIG_AV1_HIGHBITDEPTH
class IntraBCConvolveHighbdTest
    : public ::testing::TestWithParam<TestParam<HighbdFunctions>> {};

TEST_P(IntraBCConvolveHighbdTest, PixelAndBufferChecks) {
  const auto &p = GetParam();
  const HighbdFunctions reference = { av1_highbd_convolve_x_sr_intrabc_c,
                                      av1_highbd_convolve_y_sr_intrabc_c,
                                      av1_highbd_convolve_2d_sr_intrabc_c };
  RunChecks<uint16_t>(
      p, [&](bool use_reference, const uint16_t *src, int src_stride,
             uint16_t *dst, int dst_stride, Operation operation) {
        const auto &f = use_reference ? reference : p.functions;
        const auto *filter = &av1_intrabc_filter_params;
        ConvolveParams params =
            get_conv_params_no_round(0, 0, nullptr, 0, 0, p.bit_depth);
        if (operation == kHorizontal) {
          f.x(src, src_stride, dst, dst_stride, p.width, p.height, filter, 8,
              &params, p.bit_depth);
        } else if (operation == kVertical) {
          f.y(src, src_stride, dst, dst_stride, p.width, p.height, filter, 8,
              p.bit_depth);
        } else {
          f.xy(src, src_stride, dst, dst_stride, p.width, p.height, filter,
               filter, 8, 8, &params, p.bit_depth);
        }
      });
}

INSTANTIATE_TEST_SUITE_P(C, IntraBCConvolveHighbdTest,
                         ::testing::ValuesIn(GetParams(
                             HighbdFunctions{
                                 av1_highbd_convolve_x_sr_intrabc_c,
                                 av1_highbd_convolve_y_sr_intrabc_c,
                                 av1_highbd_convolve_2d_sr_intrabc_c },
                             { 8, 10, 12 })));
#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(NEON, IntraBCConvolveHighbdTest,
                         ::testing::ValuesIn(GetParams(
                             HighbdFunctions{
                                 av1_highbd_convolve_x_sr_intrabc_neon,
                                 av1_highbd_convolve_y_sr_intrabc_neon,
                                 av1_highbd_convolve_2d_sr_intrabc_neon },
                             { 8, 10, 12 })));
#endif
#if HAVE_RVV
INSTANTIATE_TEST_SUITE_P(RVV, IntraBCConvolveHighbdTest,
                         ::testing::ValuesIn(GetParams(
                             HighbdFunctions{
                                 av1_highbd_convolve_x_sr_intrabc_rvv,
                                 av1_highbd_convolve_y_sr_intrabc_rvv,
                                 av1_highbd_convolve_2d_sr_intrabc_rvv },
                             { 8, 10, 12 })));
#endif
#endif  // CONFIG_AV1_HIGHBITDEPTH

}  // namespace
