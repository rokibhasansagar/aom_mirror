/*
 * Copyright (c) 2025, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */
#include <algorithm>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"

#include "av1/encoder/encoder.h"
#include "test/acm_random.h"

namespace {

/* clang-format off */
// Test the example taken from av1_dilate_block()
constexpr uint8_t kSource[] =   {   0,   0,   1,   2, 255,   3,   4,   0,   0,
                                    0,   5,   6, 255, 255, 255,   7,   8,   0,
                                    0, 255, 255, 255, 255, 255, 255, 255,   0,
                                    0, 255, 255, 255, 255, 255, 255, 255,   0,
                                    0,   9,  10, 255, 255, 255,  11,  12,   0,
                                    0,   0,  13,  14, 255,  15,  16,   0,   0};

constexpr uint8_t kExpected[] = {   0,   0, 255, 255, 255, 255, 255,   0,   0,
                                  255, 255, 255, 255, 255, 255, 255, 255, 255,
                                  255, 255, 255, 255, 255, 255, 255, 255, 255,
                                  255, 255, 255, 255, 255, 255, 255, 255, 255,
                                  255, 255, 255, 255, 255, 255, 255, 255, 255,
                                    0,   0, 255, 255, 255, 255, 255,   0,   0};
/* clang-format on */

constexpr int kWidth = 9;
constexpr int kHeight = 6;

TEST(ScreenContentDetectionMode2, FindDominantValue) {
  // Find the dominant value of kSource[], which should be 255,
  // as it appears 22 times. This is in contrast to 0 (16 times).
  EXPECT_EQ(av1_find_dominant_value(kSource, kWidth, /*rows=*/kHeight,
                                    /*cols=*/kWidth),
            255);
}

TEST(ScreenContentDetectionMode2, DilateBlock) {
  uint8_t dilated[kWidth * kHeight] = { 0 };

  av1_dilate_block(kSource, kWidth, dilated, kWidth, /*rows=*/kHeight,
                   /*cols=*/kWidth);

  // Compare values coming from av1_dilate_block() against the expected values
  for (int r = 0; r < kHeight; ++r) {
    for (int c = 0; c < kWidth; ++c) {
      EXPECT_EQ(kExpected[r * kHeight + c], dilated[r * kHeight + c]);
    }
  }
}

TEST(ScreenContentDetectionMode2, DilateBlock16x16FastPath) {
  libaom_test::ACMRandom rnd(libaom_test::ACMRandom::DeterministicSeed());
  constexpr int kDim = 16;
  constexpr int kSrcStride = 23;
  constexpr int kDstStride = 19;
  std::vector<uint8_t> src(kDim * kSrcStride, 0x55);
  std::vector<uint8_t> got(kDim * kDstStride, 0xaa);
  std::vector<uint8_t> ref(kDim * kDstStride, 0xaa);

  auto verify = [&]() {
    const uint8_t dom =
        av1_find_dominant_value(src.data(), kSrcStride, kDim, kDim);
    for (int r = 0; r < kDim; ++r) {
      for (int c = 0; c < kDim; ++c) {
        bool has_dom = false;
        for (int dr = -1; dr <= 1 && !has_dom; ++dr) {
          for (int dc = -1; dc <= 1; ++dc) {
            const int nr = r + dr;
            const int nc = c + dc;
            if (nr >= 0 && nr < kDim && nc >= 0 && nc < kDim &&
                src[nr * kSrcStride + nc] == dom) {
              has_dom = true;
              break;
            }
          }
        }
        ref[r * kDstStride + c] = has_dom ? dom : src[r * kSrcStride + c];
      }
    }
    std::fill(got.begin(), got.end(), 0xaa);
    av1_dilate_block(src.data(), kSrcStride, got.data(), kDstStride, kDim,
                     kDim);
    for (int r = 0; r < kDim; ++r) {
      for (int c = 0; c < kDim; ++c) {
        EXPECT_EQ(got[r * kDstStride + c], ref[r * kDstStride + c])
            << "r=" << r << " c=" << c;
      }
      for (int c = kDim; c < kDstStride; ++c) {
        EXPECT_EQ(got[r * kDstStride + c], 0xaa);
      }
    }
  };

  // Case 1: Random 4-color block (< 128 dominant pixels).
  for (int r = 0; r < kDim; ++r) {
    for (int c = 0; c < kDim; ++c) {
      src[r * kSrcStride + c] = static_cast<uint8_t>((rnd.Rand8() & 3) * 60);
    }
  }
  verify();

  // Case 2: Dominant color > 128 pixels (triggers early break in 16x16 path).
  for (int r = 0; r < kDim; ++r) {
    for (int c = 0; c < kDim; ++c) {
      src[r * kSrcStride + c] = (r < 9 || (r == 15 && c == 15))
                                    ? 200
                                    : static_cast<uint8_t>(rnd.Rand8() & 31);
    }
  }
  verify();

  // Case 3: Exact 128/128 tie between two colors (tie-breaking match).
  for (int r = 0; r < kDim; ++r) {
    for (int c = 0; c < kDim; ++c) {
      src[r * kSrcStride + c] = ((r + c) & 1) ? 42 : 99;
    }
  }
  verify();

  // Case 4: Solid 256 identical pixels (exercises uint8_t count ceiling).
  for (int r = 0; r < kDim; ++r) {
    for (int c = 0; c < kDim; ++c) {
      src[r * kSrcStride + c] = 255;
    }
  }
  verify();
}

}  // namespace
