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
#include <cstring>

#include "gtest/gtest.h"

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "av1/common/entropymode.h"
#include "test/acm_random.h"
#include "test/function_equivalence_test.h"

// Verify C and AVX2 frame CDF symbol averaging equivalence.
namespace {

constexpr size_t kCdfDataBytes = offsetof(FRAME_CONTEXT, initialized);

void FillRandomCdf(libaom_test::ACMRandom *rnd, FRAME_CONTEXT *fc,
                   int max_val) {
  std::memset(fc, 0, sizeof(*fc));
  aom_cdf_prob *p = reinterpret_cast<aom_cdf_prob *>(fc);
  const size_t count = kCdfDataBytes / sizeof(*p);
  for (size_t i = 0; i < count; ++i) {
    p[i] = static_cast<aom_cdf_prob>(rnd->Rand16() % max_val);
  }
}

using AvgCdfSymbolsFunc = void (*)(FRAME_CONTEXT *ctx_left,
                                   FRAME_CONTEXT *ctx_tr, int wt_left,
                                   int wt_tr, int is_intra_only,
                                   int allow_intrabc);
using AvgCdfSymbolsTestFuncs = libaom_test::FuncParam<AvgCdfSymbolsFunc>;

class AvgCdfSymbolsTest
    : public ::testing::TestWithParam<AvgCdfSymbolsTestFuncs> {
 protected:
  void SetUp() override { params_ = GetParam(); }

  void VerifyEquivalence(int wt_left, int wt_tr, int max_val) {
    libaom_test::ACMRandom rnd(libaom_test::ACMRandom::DeterministicSeed());
    FRAME_CONTEXT ref_left, test_left, tr_ctx;
    for (int is_intra_only = 0; is_intra_only <= 1; ++is_intra_only) {
      for (int allow_intrabc = 0; allow_intrabc <= 1; ++allow_intrabc) {
        for (int iter = 0; iter < 8; ++iter) {
          FillRandomCdf(&rnd, &ref_left, max_val);
          FillRandomCdf(&rnd, &tr_ctx, max_val);
          test_left = ref_left;
          FRAME_CONTEXT tr_copy = tr_ctx;

          params_.ref_func(&ref_left, &tr_ctx, wt_left, wt_tr, is_intra_only,
                           allow_intrabc);
          params_.tst_func(&test_left, &tr_copy, wt_left, wt_tr, is_intra_only,
                           allow_intrabc);

          EXPECT_EQ(std::memcmp(&ref_left, &test_left, kCdfDataBytes), 0)
              << "Mismatch for is_intra_only=" << is_intra_only
              << " allow_intrabc=" << allow_intrabc << " wt_left=" << wt_left
              << " wt_tr=" << wt_tr << " iter=" << iter;
        }
      }
    }
  }

  AvgCdfSymbolsTestFuncs params_;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(AvgCdfSymbolsTest);

TEST_P(AvgCdfSymbolsTest, EquivalenceDefaultWeights) {
  VerifyEquivalence(3, 1, CDF_PROB_TOP);
}

TEST_P(AvgCdfSymbolsTest, EquivalenceNonDefaultWeights) {
  VerifyEquivalence(1, 3, CDF_PROB_TOP);
  VerifyEquivalence(5, 2, CDF_PROB_TOP);
}

#if HAVE_AVX2 && !CONFIG_EXCLUDE_SIMD_MISMATCH
INSTANTIATE_TEST_SUITE_P(
    AVX2, AvgCdfSymbolsTest,
    ::testing::Values(AvgCdfSymbolsTestFuncs(&av1_avg_cdf_symbols_frame_c,
                                             &av1_avg_cdf_symbols_frame_avx2)));
#endif  // HAVE_AVX2 && !CONFIG_EXCLUDE_SIMD_MISMATCH

TEST(AvgCdfSymbolsTest, IntraOnlyPreservesSkippedTables) {
  libaom_test::ACMRandom rnd(libaom_test::ACMRandom::DeterministicSeed());
  FRAME_CONTEXT left_ctx, tr_ctx;
  FillRandomCdf(&rnd, &left_ctx, CDF_PROB_TOP);
  FillRandomCdf(&rnd, &tr_ctx, CDF_PROB_TOP);
  const FRAME_CONTEXT orig_left = left_ctx;

  av1_avg_cdf_symbols_frame(&left_ctx, &tr_ctx, 3, 1, 1, 0);

  EXPECT_EQ(std::memcmp(&left_ctx.newmv_cdf, &orig_left.newmv_cdf,
                        sizeof(left_ctx.newmv_cdf)),
            0);
  EXPECT_EQ(
      std::memcmp(&left_ctx.txfm_partition_cdf, &orig_left.txfm_partition_cdf,
                  sizeof(left_ctx.txfm_partition_cdf)),
      0);
  EXPECT_EQ(std::memcmp(&left_ctx.ndvc, &orig_left.ndvc, sizeof(left_ctx.ndvc)),
            0);
  EXPECT_EQ(
      std::memcmp(&left_ctx.inter_ext_tx_cdf[1], &orig_left.inter_ext_tx_cdf[1],
                  sizeof(left_ctx.inter_ext_tx_cdf[1])),
      0);
}

}  // namespace
