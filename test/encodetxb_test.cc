/*
 * Copyright (c) 2017, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tuple>

#include "gtest/gtest.h"

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_ports/aom_timer.h"
#include "aom_ports/bitops.h"
#include "aom_ports/mem.h"
#include "av1/common/av1_common_int.h"
#include "av1/common/idct.h"
#include "av1/common/scan.h"
#include "av1/common/txb_common.h"
#include "av1/encoder/block.h"
#include "av1/encoder/cost.h"
#include "test/acm_random.h"
#include "test/register_state_check.h"
#include "test/util.h"

namespace {
using libaom_test::ACMRandom;

using GetNzMapContextsFunc = void (*)(const uint8_t *const levels,
                                      const int16_t *const scan, const int eob,
                                      const TX_SIZE tx_size,
                                      const TX_CLASS tx_class,
                                      int8_t *const coeff_contexts);

class EncodeTxbTest : public ::testing::TestWithParam<GetNzMapContextsFunc> {
 public:
  EncodeTxbTest() : get_nz_map_contexts_func_(GetParam()) {}

  ~EncodeTxbTest() override = default;

  void SetUp() override {
    coeff_contexts_ref_ = reinterpret_cast<int8_t *>(
        aom_memalign(16, sizeof(*coeff_contexts_ref_) * MAX_TX_SQUARE));
    ASSERT_NE(coeff_contexts_ref_, nullptr);
    coeff_contexts_ = reinterpret_cast<int8_t *>(
        aom_memalign(16, sizeof(*coeff_contexts_) * MAX_TX_SQUARE));
    ASSERT_NE(coeff_contexts_, nullptr);
  }

  void TearDown() override {
    aom_free(coeff_contexts_ref_);
    aom_free(coeff_contexts_);
  }

  void GetNzMapContextsRun(bool sparse = false) {
    const int kNumTests = sparse ? 4 : 10;
    int result = 0;

    static constexpr TX_TYPE kSparseTxTypes[] = { DCT_DCT, V_DCT, H_DCT };
    const int num_inter = sparse ? 1 : 2;
    const int num_tx_types = sparse
                                 ? static_cast<int>(sizeof(kSparseTxTypes) /
                                                    sizeof(kSparseTxTypes[0]))
                                 : static_cast<int>(TX_TYPES);

    for (int is_inter = 0; is_inter < num_inter; ++is_inter) {
      for (int tx_type_idx = 0; tx_type_idx < num_tx_types; ++tx_type_idx) {
        const int tx_type = sparse
                                ? static_cast<int>(kSparseTxTypes[tx_type_idx])
                                : tx_type_idx;
        const TX_CLASS tx_class = tx_type_to_class[tx_type];
        for (int tx_size = TX_4X4; tx_size < TX_SIZES_ALL; ++tx_size) {
          const int bhl = get_txb_bhl((TX_SIZE)tx_size);
          const int width = get_txb_wide((TX_SIZE)tx_size);
          const int height = get_txb_high((TX_SIZE)tx_size);
          const int real_width = tx_size_wide[tx_size];
          const int real_height = tx_size_high[tx_size];
          const int16_t *const scan = av1_scan_orders[tx_size][tx_type].scan;

          levels_ = set_levels(levels_buf_, height);
          for (int i = 0; i < kNumTests && !result; ++i) {
            for (int eob = 1; eob <= width * height && !result; ++eob) {
              InitDataWithEob(scan, bhl, eob, sparse);

              av1_get_nz_map_contexts_c(levels_, scan, eob, (TX_SIZE)tx_size,
                                        tx_class, coeff_contexts_ref_);
              if (is_inter == 0 && i == 0 &&
                  (eob <= 4 || eob == width * height || (eob & 63) == 0)) {
                API_REGISTER_STATE_CHECK(get_nz_map_contexts_func_(
                    levels_, scan, eob, (TX_SIZE)tx_size, tx_class,
                    coeff_contexts_));
              } else {
                get_nz_map_contexts_func_(levels_, scan, eob, (TX_SIZE)tx_size,
                                          tx_class, coeff_contexts_);
              }

              result = Compare(scan, eob);

              EXPECT_EQ(result, 0)
                  << " tx_class " << (int)tx_class << " width " << real_width
                  << " height " << real_height << " eob " << eob;
            }
          }
        }
      }
    }
  }

  void SpeedTestGetNzMapContextsRun() {
    const int kNumTests = 2000000000;
    aom_usec_timer timer;
    aom_usec_timer timer_ref;

    printf("Note: Only test the largest possible eob case!\n");
    for (int tx_size = TX_4X4; tx_size < TX_SIZES_ALL; ++tx_size) {
      const int bhl = get_txb_bhl((TX_SIZE)tx_size);
      const int width = get_txb_wide((TX_SIZE)tx_size);
      const int height = get_txb_high((TX_SIZE)tx_size);
      const int real_width = tx_size_wide[tx_size];
      const int real_height = tx_size_high[tx_size];
      const TX_TYPE tx_type = DCT_DCT;
      const TX_CLASS tx_class = tx_type_to_class[tx_type];
      const int16_t *const scan = av1_scan_orders[tx_size][tx_type].scan;
      const int eob = width * height;
      const int numTests = kNumTests / (width * height);

      levels_ = set_levels(levels_buf_, height);
      InitDataWithEob(scan, bhl, eob);

      aom_usec_timer_start(&timer_ref);
      for (int i = 0; i < numTests; ++i) {
        av1_get_nz_map_contexts_c(levels_, scan, eob, (TX_SIZE)tx_size,
                                  tx_class, coeff_contexts_ref_);
      }
      aom_usec_timer_mark(&timer_ref);

      levels_ = set_levels(levels_buf_, height);
      InitDataWithEob(scan, bhl, eob);

      aom_usec_timer_start(&timer);
      for (int i = 0; i < numTests; ++i) {
        get_nz_map_contexts_func_(levels_, scan, eob, (TX_SIZE)tx_size,
                                  tx_class, coeff_contexts_);
      }
      aom_usec_timer_mark(&timer);

      const int elapsed_time_ref =
          static_cast<int>(aom_usec_timer_elapsed(&timer_ref));
      const int elapsed_time = static_cast<int>(aom_usec_timer_elapsed(&timer));

      printf("get_nz_map_contexts_%2dx%2d: %7.1f ms ref %7.1f ms gain %4.2f\n",
             real_width, real_height, elapsed_time / 1000.0,
             elapsed_time_ref / 1000.0,
             (elapsed_time_ref * 1.0) / (elapsed_time * 1.0));
    }
  }

 private:
  void InitDataWithEob(const int16_t *const scan, const int bhl, const int eob,
                       bool sparse = false) {
    memset(levels_buf_, 0, sizeof(levels_buf_));
    memset(coeff_contexts_, 0, sizeof(*coeff_contexts_) * MAX_TX_SQUARE);

    for (int c = 0; c < eob; ++c) {
      levels_[get_padded_idx(scan[c], bhl)] =
          sparse ? static_cast<uint8_t>(rnd_.Rand8() & 3)
                 : static_cast<uint8_t>(clamp(rnd_.Rand8(), 0, INT8_MAX));
      coeff_contexts_[scan[c]] = static_cast<int8_t>(rnd_.Rand16() >> 1);
    }

    memcpy(coeff_contexts_ref_, coeff_contexts_,
           sizeof(*coeff_contexts_) * MAX_TX_SQUARE);
  }

  bool Compare(const int16_t *const scan, const int eob) const {
    bool result = false;
    if (memcmp(coeff_contexts_, coeff_contexts_ref_,
               sizeof(*coeff_contexts_ref_) * MAX_TX_SQUARE)) {
      for (int i = 0; i < eob; i++) {
        const int pos = scan[i];
        if (coeff_contexts_ref_[pos] != coeff_contexts_[pos]) {
          printf("coeff_contexts_[%d] diff:%6d (ref),%6d (opt)\n", pos,
                 coeff_contexts_ref_[pos], coeff_contexts_[pos]);
          result = true;
          break;
        }
      }
    }
    return result;
  }

  GetNzMapContextsFunc get_nz_map_contexts_func_;
  ACMRandom rnd_;
  uint8_t levels_buf_[TX_PAD_2D];
  uint8_t *levels_;
  int8_t *coeff_contexts_ref_;
  int8_t *coeff_contexts_;
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(EncodeTxbTest);

TEST_P(EncodeTxbTest, GetNzMapContexts) { GetNzMapContextsRun(); }

TEST_P(EncodeTxbTest, GetNzMapContextsSparse) { GetNzMapContextsRun(true); }

TEST_P(EncodeTxbTest, DISABLED_SpeedTestGetNzMapContexts) {
  SpeedTestGetNzMapContextsRun();
}

#if HAVE_SSE2
INSTANTIATE_TEST_SUITE_P(SSE2, EncodeTxbTest,
                         ::testing::Values(av1_get_nz_map_contexts_sse2));
#endif

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(NEON, EncodeTxbTest,
                         ::testing::Values(av1_get_nz_map_contexts_neon));
#endif

using av1_txb_init_levels_func = void (*)(const tran_low_t *const coeff,
                                          const int width, const int height,
                                          uint8_t *const levels);

using TxbInitLevelParam = std::tuple<av1_txb_init_levels_func, int>;

class EncodeTxbInitLevelTest
    : public ::testing::TestWithParam<TxbInitLevelParam> {
 public:
  ~EncodeTxbInitLevelTest() override = default;
  void RunTest(av1_txb_init_levels_func test_func, int tx_size, int is_speed);
  void RunHighBdTest(av1_txb_init_levels_func test_func, int tx_size);
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(EncodeTxbInitLevelTest);

void EncodeTxbInitLevelTest::RunTest(av1_txb_init_levels_func test_func,
                                     int tx_size, int is_speed) {
  const int width = get_txb_wide((TX_SIZE)tx_size);
  const int height = get_txb_high((TX_SIZE)tx_size);
  tran_low_t coeff[MAX_TX_SQUARE];

  uint8_t levels_buf[2][TX_PAD_2D];
  alignas(4) uint8_t levels_unaligned_buf[TX_PAD_2D + 1];
  uint8_t *const levels0 = set_levels(levels_buf[0], height);
  uint8_t *const levels1 = set_levels(levels_buf[1], height);
  uint8_t *const levels_unaligned =
      set_levels(levels_unaligned_buf + 1, height);

  ACMRandom rnd(ACMRandom::DeterministicSeed());
  for (int i = 0; i < width * height; i++) {
    coeff[i] = rnd.Rand16Signed();
  }
  const uint8_t canary = rnd.Rand8();
  levels_unaligned_buf[0] = canary;
  for (int i = 0; i < TX_PAD_2D; i++) {
    const uint8_t init_byte = rnd.Rand8();
    levels_buf[0][i] = init_byte;
    levels_buf[1][i] = init_byte;
    levels_unaligned_buf[i + 1] = init_byte;
  }
  const int run_times = is_speed ? (width * height) * 10000 : 1;
  aom_usec_timer timer;
  aom_usec_timer_start(&timer);
  for (int i = 0; i < run_times; ++i) {
    av1_txb_init_levels_c(coeff, width, height, levels0);
  }
  const double t1 = get_time_mark(&timer);
  aom_usec_timer_start(&timer);
  for (int i = 0; i < run_times; ++i) {
    test_func(coeff, width, height, levels1);
  }
  const double t2 = get_time_mark(&timer);
  if (is_speed) {
    printf("init %3dx%-3d:%7.2f/%7.2fns", width, height, t1, t2);
    printf("(%3.2f)\n", t1 / t2);
  } else {
    API_REGISTER_STATE_CHECK(test_func(coeff, width, height, levels_unaligned));
    ASSERT_EQ(canary, levels_unaligned_buf[0]);
  }
  const int stride = width + TX_PAD_HOR;
  for (int r = 0; r < height + TX_PAD_VER; ++r) {
    for (int c = 0; c < stride; ++c) {
      ASSERT_EQ(levels_buf[0][c + r * stride], levels_buf[1][c + r * stride])
          << "[" << r << "," << c << "] " << run_times << width << "x"
          << height;
      if (!is_speed) {
        ASSERT_EQ(levels_buf[0][c + r * stride],
                  levels_unaligned_buf[1 + c + r * stride])
            << "unaligned [" << r << "," << c << "] " << width << "x" << height;
      }
    }
  }
}

void EncodeTxbInitLevelTest::RunHighBdTest(av1_txb_init_levels_func test_func,
                                           int tx_size) {
  const int width = get_txb_wide((TX_SIZE)tx_size);
  const int height = get_txb_high((TX_SIZE)tx_size);
  tran_low_t coeff[MAX_TX_SQUARE];

  uint8_t levels_buf[2][TX_PAD_2D];
  alignas(4) uint8_t levels_unaligned_buf[TX_PAD_2D + 2];
  uint8_t *const levels0 = set_levels(levels_buf[0], height);
  uint8_t *const levels1 = set_levels(levels_buf[1], height);
  uint8_t *const levels_unaligned =
      set_levels(levels_unaligned_buf + 1, height);

  constexpr int kMaxHighBdCoeff = (1 << 18) - 1;
  constexpr tran_low_t kExtremeCoeffs[16] = { 0,
                                              127,
                                              -127,
                                              128,
                                              -128,
                                              INT16_MAX,
                                              -INT16_MAX,
                                              32768,
                                              65535,
                                              65536,
                                              kMaxHighBdCoeff,
                                              INT32_MAX,
                                              -1,
                                              -255,
                                              -16384,
                                              -32767 };
#if HAVE_NEON
  // Modes 2-3 exercise negative coeffs <= INT16_MIN. Gate on NEON because x86
  // av1_txb_init_levels_{sse4_1,avx2} pass _mm_abs_epi16(INT16_MIN) into signed
  // _mm_packs_epi16, saturating to -128 instead of 127.
  constexpr tran_low_t kNegExtremeCoeffs[16] = {
    -1,     -127,   -128,      -255,           -INT16_MAX,       INT16_MIN,
    -32769, -65535, -65536,    -131072,        -kMaxHighBdCoeff, -INT32_MAX,
    32768,  65536,  INT32_MAX, kMaxHighBdCoeff
  };
  const int num_modes = (test_func == &av1_txb_init_levels_neon) ? 4 : 2;
#else
  const int num_modes = 2;
#endif

  ACMRandom rnd(ACMRandom::DeterministicSeed());
  for (int mode = 0; mode < num_modes; ++mode) {
    for (int i = 0; i < width * height; ++i) {
      if (mode == 0) {
        coeff[i] = kExtremeCoeffs[i % 16];
      } else if (mode == 1) {
        const uint32_t hi = rnd.Rand16() & 7;
        const uint32_t lo = rnd.Rand16();
        const uint32_t mag = (hi << 16) | lo;
        const uint32_t span =
            static_cast<uint32_t>(kMaxHighBdCoeff) + INT16_MAX + 1u;
        coeff[i] = static_cast<tran_low_t>(mag % span) - INT16_MAX;
#if HAVE_NEON
      } else if (mode == 2) {
        coeff[i] = kNegExtremeCoeffs[i % 16];
      } else {
        const uint32_t hi = rnd.Rand16() & 7;
        const uint32_t lo = rnd.Rand16();
        const uint32_t mag = (hi << 16) | lo;
        coeff[i] = static_cast<tran_low_t>(mag) - kMaxHighBdCoeff;
#endif
      }
    }
    const uint8_t canary = rnd.Rand8();
    levels_unaligned_buf[0] = canary;
    levels_unaligned_buf[TX_PAD_2D + 1] = canary;
    for (int i = 0; i < TX_PAD_2D; ++i) {
      const uint8_t init_byte = rnd.Rand8();
      levels_buf[0][i] = init_byte;
      levels_buf[1][i] = init_byte;
      levels_unaligned_buf[i + 1] = init_byte;
    }
    av1_txb_init_levels_c(coeff, width, height, levels0);
    API_REGISTER_STATE_CHECK(test_func(coeff, width, height, levels1));
    API_REGISTER_STATE_CHECK(test_func(coeff, width, height, levels_unaligned));
    ASSERT_EQ(canary, levels_unaligned_buf[0]);
    ASSERT_EQ(canary, levels_unaligned_buf[TX_PAD_2D + 1]);
    const int stride = height + TX_PAD_HOR;
    for (int c = 0; c < width + TX_PAD_VER; ++c) {
      for (int r = 0; r < stride; ++r) {
        ASSERT_EQ(levels_buf[0][c * stride + r], levels_buf[1][c * stride + r])
            << "mode " << mode << " [" << c << "," << r << "] " << width << "x"
            << height;
        ASSERT_EQ(levels_buf[0][c * stride + r],
                  levels_unaligned_buf[1 + c * stride + r])
            << "unaligned mode " << mode << " [" << c << "," << r << "] "
            << width << "x" << height;
      }
    }
    int tail_start = (width + TX_PAD_VER) * stride + TX_PAD_END;
#if HAVE_NEON
    if (test_func == &av1_txb_init_levels_neon) tail_start -= TX_PAD_END;
#endif
    for (int i = tail_start; i < TX_PAD_2D; ++i) {
      ASSERT_EQ(levels_buf[0][i], levels_buf[1][i]) << "tail " << i;
      ASSERT_EQ(levels_buf[0][i], levels_unaligned_buf[1 + i]) << "tail " << i;
    }
  }
}

TEST_P(EncodeTxbInitLevelTest, match) {
  RunTest(GET_PARAM(0), GET_PARAM(1), 0);
}

TEST_P(EncodeTxbInitLevelTest, MatchHighBitdepth) {
  RunHighBdTest(GET_PARAM(0), GET_PARAM(1));
}

TEST_P(EncodeTxbInitLevelTest, DISABLED_Speed) {
  RunTest(GET_PARAM(0), GET_PARAM(1), 1);
}

#if HAVE_SSE4_1
INSTANTIATE_TEST_SUITE_P(
    SSE4_1, EncodeTxbInitLevelTest,
    ::testing::Combine(::testing::Values(&av1_txb_init_levels_sse4_1),
                       ::testing::Range(0, static_cast<int>(TX_SIZES_ALL), 1)));
#endif
#if HAVE_AVX2
INSTANTIATE_TEST_SUITE_P(
    AVX2, EncodeTxbInitLevelTest,
    ::testing::Combine(::testing::Values(&av1_txb_init_levels_avx2),
                       ::testing::Range(0, static_cast<int>(TX_SIZES_ALL), 1)));
#endif
#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(
    NEON, EncodeTxbInitLevelTest,
    ::testing::Combine(::testing::Values(&av1_txb_init_levels_neon),
                       ::testing::Range(0, static_cast<int>(TX_SIZES_ALL), 1)));
#endif

using CostCoeffsTxbFunc = int (*)(
    const tran_low_t *const qcoeff, const TX_SIZE tx_size,
    const TX_TYPE tx_type, const int dc_sign_ctx,
    const struct lv_map_coeff_cost *const coeff_costs, const int eob, int cost);

int RefGetBrCost(tran_low_t level, const int *coeff_lps) {
  if (level < 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE) {
    return coeff_lps[level - 1 - NUM_BASE_LEVELS];
  }
  const int r = level - COEFF_BASE_RANGE - NUM_BASE_LEVELS;
  return coeff_lps[COEFF_BASE_RANGE] + av1_cost_literal((get_msb(r) << 1) + 1);
}

// Independent spec-level reference oracle for av1_cost_coeffs_txb_coeffs.
int RefCostCoeffsTxbCoeffs(const tran_low_t *qcoeff, TX_SIZE tx_size,
                           TX_TYPE tx_type, int dc_sign_ctx,
                           const LV_MAP_COEFF_COST *coeff_costs, int eob,
                           int cost) {
  const TX_CLASS tx_class = tx_type_to_class[tx_type];
  const int bhl = get_txb_bhl(tx_size);
  const int width = get_txb_wide(tx_size);
  const int height = get_txb_high(tx_size);
  const int16_t *const scan = get_scan(tx_size, tx_type)->scan;
  uint8_t levels_buf[TX_PAD_2D];
  uint8_t *const levels = set_levels(levels_buf, height);
  av1_txb_init_levels_c(qcoeff, width, height, levels);

  {
    const int c = eob - 1;
    const int pos = scan[c];
    const tran_low_t v = qcoeff[pos];
    if (v != 0) {
      const int level = abs(v);
      const int coeff_ctx = get_lower_levels_ctx_eob(bhl, width, c);
      cost += coeff_costs->base_eob_cost[coeff_ctx][AOMMIN(level, 3) - 1];
      if (level > NUM_BASE_LEVELS) {
        const int ctx = get_br_ctx_eob(pos, bhl, tx_class);
        cost += RefGetBrCost(level, coeff_costs->lps_cost[ctx]);
      }
      if (c == 0) {
        cost += coeff_costs->dc_sign_cost[dc_sign_ctx][v < 0 ? 1 : 0];
      } else {
        cost += av1_cost_literal(1);
      }
    }
    if (eob == 1) return cost;
  }

  DECLARE_ALIGNED(16, int8_t, coeff_contexts[MAX_TX_SQUARE]);
  av1_get_nz_map_contexts_c(levels, scan, eob, tx_size, tx_class,
                            coeff_contexts);
  for (int c = eob - 2; c >= 1; --c) {
    const int pos = scan[c];
    const int coeff_ctx = static_cast<uint8_t>(coeff_contexts[pos]);
    const tran_low_t v = qcoeff[pos];
    if (v == 0) {
      cost += coeff_costs->base_cost[coeff_ctx][0];
    } else {
      const int level = abs(v);
      cost += coeff_costs->base_cost[coeff_ctx][AOMMIN(level, 3)] +
              av1_cost_literal(1);
      if (level > NUM_BASE_LEVELS) {
        const int ctx = get_br_ctx_simple(levels, pos, bhl, tx_class);
        cost += RefGetBrCost(level, coeff_costs->lps_cost[ctx]);
      }
    }
  }

  {
    const tran_low_t v = qcoeff[0];
    const int coeff_ctx =
        (tx_class == TX_CLASS_2D) ? 0 : static_cast<uint8_t>(coeff_contexts[0]);
    if (v == 0) {
      cost += coeff_costs->base_cost[coeff_ctx][0];
    } else {
      const int level = abs(v);
      cost += coeff_costs->base_cost[coeff_ctx][AOMMIN(level, 3)];
      cost += coeff_costs->dc_sign_cost[dc_sign_ctx][v < 0 ? 1 : 0];
      if (level > NUM_BASE_LEVELS) {
        const int ctx = get_br_ctx(levels, 0, bhl, tx_class);
        cost += RefGetBrCost(level, coeff_costs->lps_cost[ctx]);
      }
    }
  }
  return cost;
}

class EncodeTxbCostCoeffsTest
    : public ::testing::TestWithParam<CostCoeffsTxbFunc> {
 protected:
  void InitCoeffCosts(LV_MAP_COEFF_COST *costs, int max_base = 16000) {
    memset(costs, 0, sizeof(*costs));
    for (int i = 0; i < TXB_SKIP_CONTEXTS; ++i) {
      for (int j = 0; j < 2; ++j) {
        costs->txb_skip_cost[i][j] = rnd_.Rand16() & 0x3FFF;
      }
    }
    for (int i = 0; i < SIG_COEF_CONTEXTS_EOB; ++i) {
      for (int j = 0; j < 3; ++j) {
        costs->base_eob_cost[i][j] = rnd_.Rand16() & 0x3FFF;
      }
    }
    for (int i = 0; i < SIG_COEF_CONTEXTS; ++i) {
      for (int j = 0; j < 4; ++j) {
        costs->base_cost[i][j] = rnd_.Rand16() % max_base;
      }
    }
    for (int i = 0; i < DC_SIGN_CONTEXTS; ++i) {
      for (int j = 0; j < 2; ++j) {
        costs->dc_sign_cost[i][j] = rnd_.Rand16() & 0x3FFF;
      }
    }
    for (int i = 0; i < LEVEL_CONTEXTS; ++i) {
      for (int j = 0; j <= COEFF_BASE_RANGE; ++j) {
        costs->lps_cost[i][j] = rnd_.Rand16() & 0x3FFF;
      }
    }
  }

  void VerifyCase(const tran_low_t *qcoeff, TX_SIZE tx_size, TX_TYPE tx_type,
                  int dc_sign_ctx, const LV_MAP_COEFF_COST *costs, int eob,
                  int init_cost, const char *tag) {
    CostCoeffsTxbFunc test_func = GetParam();
    const int ref_oracle = RefCostCoeffsTxbCoeffs(
        qcoeff, tx_size, tx_type, dc_sign_ctx, costs, eob, init_cost);
    const int ref_c = av1_cost_coeffs_txb_coeffs_c(
        qcoeff, tx_size, tx_type, dc_sign_ctx, costs, eob, init_cost);
    int actual = 0;
    API_REGISTER_STATE_CHECK(actual =
                                 test_func(qcoeff, tx_size, tx_type,
                                           dc_sign_ctx, costs, eob, init_cost));
    ASSERT_EQ(ref_c, ref_oracle)
        << tag << " C vs oracle mismatch: tx_size=" << tx_size
        << " tx_type=" << tx_type << " eob=" << eob
        << " init_cost=" << init_cost;
    ASSERT_EQ(actual, ref_c)
        << tag << " SIMD vs C mismatch: tx_size=" << tx_size
        << " tx_type=" << tx_type << " eob=" << eob
        << " init_cost=" << init_cost;
  }

  ACMRandom rnd_{ ACMRandom::DeterministicSeed() };
};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(EncodeTxbCostCoeffsTest);

TEST_P(EncodeTxbCostCoeffsTest, MatchAllTxSizesClassesAndEobs) {
  static constexpr TX_TYPE kTxTypes[] = { DCT_DCT, V_DCT, H_DCT, IDTX };
  static constexpr int kTestEobs[] = {
    1,  2,  3,  4,  5,  9,  10, 15,  16,  17,  19,  20,  23,  24,  27,
    28, 34, 35, 36, 47, 48, 64, 100, 101, 102, 136, 137, 138, 256, 512,
  };
  static constexpr tran_low_t kGolombLevels[] = {
    3, 4, 11, 12, 14, 15, 16, 30, 45, 46, 47, 127, 128, 511, 4095,
  };
  DECLARE_ALIGNED(16, tran_low_t, qcoeff[MAX_TX_SQUARE]);
  LV_MAP_COEFF_COST costs;
  InitCoeffCosts(&costs);

  for (int txs = TX_4X4; txs < TX_SIZES_ALL; ++txs) {
    const TX_SIZE tx_size = static_cast<TX_SIZE>(txs);
    const int max_eob = get_txb_wide(tx_size) * get_txb_high(tx_size);
    for (TX_TYPE tx_type : kTxTypes) {
      const int16_t *const scan = get_scan(tx_size, tx_type)->scan;
      const int num_eobs =
          static_cast<int>(sizeof(kTestEobs) / sizeof(kTestEobs[0]));
      for (int ei = 0; ei <= num_eobs; ++ei) {
        const int eob = (ei < num_eobs) ? kTestEobs[ei] : max_eob;
        if (eob > max_eob) continue;
        // dist 0: sparse small levels (0..3)
        // dist 1: base-range + Golomb levels >= 15 (both signs)
        // dist 2: zero at scan[eob - 1] with mixed Golomb interior
        for (int dist = 0; dist < 3; ++dist) {
          memset(qcoeff, 0, sizeof(qcoeff));
          for (int c = 0; c < eob; ++c) {
            tran_low_t val = 0;
            const uint8_t r = rnd_.Rand8();
            if (dist == 0) {
              val = static_cast<tran_low_t>(r & 3);
            } else {
              if ((r & 3) == 0) {
                val = 0;
              } else if ((r & 3) == 1) {
                val = static_cast<tran_low_t>((r >> 2) & 3);
              } else {
                val = kGolombLevels[rnd_.Rand8() % (sizeof(kGolombLevels) /
                                                    sizeof(kGolombLevels[0]))];
              }
            }
            if (val != 0 && (rnd_.Rand8() & 1)) val = -val;
            qcoeff[scan[c]] = val;
          }
          if (dist == 2) {
            qcoeff[scan[eob - 1]] = 0;
          } else if (qcoeff[scan[eob - 1]] == 0) {
            qcoeff[scan[eob - 1]] = (dist == 1) ? -19 : 1;
          }
          const int dc_sign_ctx = (txs + ei + dist) % DC_SIGN_CONTEXTS;
          const int init_cost = (dist == 0) ? 0 : (rnd_.Rand16() & 0x7FFF);
          VerifyCase(qcoeff, tx_size, tx_type, dc_sign_ctx, &costs, eob,
                     init_cost, "general");
          if (HasFatalFailure()) return;
        }
      }
    }
  }
}

TEST_P(EncodeTxbCostCoeffsTest, MatchExtremeHighBitdepth) {
  static constexpr TX_TYPE kTxTypes[] = { DCT_DCT, V_DCT, H_DCT, IDTX };
  static constexpr int kTestEobs[] = {
    1, 2, 3, 4, 9, 10, 15, 16, 17, 36, 100, 101, 102, 136, 137, 138,
  };
  // Covers 12-bit extremes where low 16 bits wrap into [0, 14] if truncated.
  static constexpr tran_low_t kExtremeCoeffs[] = {
    0,
    1,
    -1,
    3,
    -14,
    15,
    -15,
    127,
    -128,
    32767,
    -32768,
    65535,
    -65535,
    65536,
    -65536,
    65539,
    -65539,
    65540,
    -65540,
    (1 << 18) - 1,
    -((1 << 18) - 1),
  };
  constexpr int kNumExtreme =
      static_cast<int>(sizeof(kExtremeCoeffs) / sizeof(kExtremeCoeffs[0]));
  DECLARE_ALIGNED(16, tran_low_t, qcoeff[MAX_TX_SQUARE]);
  LV_MAP_COEFF_COST costs;
  InitCoeffCosts(&costs);

  for (int txs = TX_4X4; txs < TX_SIZES_ALL; ++txs) {
    const TX_SIZE tx_size = static_cast<TX_SIZE>(txs);
    const int max_eob = get_txb_wide(tx_size) * get_txb_high(tx_size);
    for (TX_TYPE tx_type : kTxTypes) {
      const int16_t *const scan = get_scan(tx_size, tx_type)->scan;
      const int num_eobs =
          static_cast<int>(sizeof(kTestEobs) / sizeof(kTestEobs[0]));
      for (int ei = 0; ei <= num_eobs; ++ei) {
        const int eob = (ei < num_eobs) ? kTestEobs[ei] : max_eob;
        if (eob > max_eob) continue;
        memset(qcoeff, 0, sizeof(qcoeff));
        for (int c = 0; c < eob; ++c) {
          qcoeff[scan[c]] = kExtremeCoeffs[(c + txs + ei) % kNumExtreme];
        }
        VerifyCase(qcoeff, tx_size, tx_type, ei % DC_SIGN_CONTEXTS, &costs, eob,
                   512, "highbd_extreme");
        if (HasFatalFailure()) return;
      }
    }
  }
}

TEST_P(EncodeTxbCostCoeffsTest, MatchOverflowAndNegativeCostFallback) {
  static constexpr TX_TYPE kTxTypes[] = { DCT_DCT, V_DCT, H_DCT, IDTX };
  static constexpr int kTestEobs[] = { 1,  2,   3,   4,   9,   10, 16,
                                       36, 101, 102, 136, 137, 138 };
  DECLARE_ALIGNED(16, tran_low_t, qcoeff[MAX_TX_SQUARE]);
  LV_MAP_COEFF_COST costs_max_u16;
  LV_MAP_COEFF_COST costs_overflow;
  LV_MAP_COEFF_COST costs_single_overflow;
  LV_MAP_COEFF_COST costs_normal;
  InitCoeffCosts(&costs_max_u16);
  InitCoeffCosts(&costs_overflow);
  InitCoeffCosts(&costs_single_overflow);
  InitCoeffCosts(&costs_normal);

  // Max in-range uint16 table entries: 65535 for level 0, 65023 + 512 = 65535
  // for levels 1..3.
  for (int i = 0; i < SIG_COEF_CONTEXTS; ++i) {
    costs_max_u16.base_cost[i][0] = 65535;
    for (int j = 1; j < 4; ++j) {
      costs_max_u16.base_cost[i][j] = 65535 - (1 << AV1_PROB_COST_SHIFT);
    }
    costs_overflow.base_cost[i][0] = 65536;
    for (int j = 1; j < 4; ++j) {
      costs_overflow.base_cost[i][j] = 65025 + i * 17 + j;
    }
  }
  // Overflow only a single far-context bin (> 65024) so partial table overflow
  // is caught.
  costs_single_overflow.base_cost[24][3] = 65025;
  costs_single_overflow.base_cost[NZ_MAP_CTX_10 + 4][2] = 65025;

  for (int txs = TX_4X4; txs < TX_SIZES_ALL; ++txs) {
    const TX_SIZE tx_size = static_cast<TX_SIZE>(txs);
    const int max_eob = get_txb_wide(tx_size) * get_txb_high(tx_size);
    for (TX_TYPE tx_type : kTxTypes) {
      const int16_t *const scan = get_scan(tx_size, tx_type)->scan;
      const int num_eobs =
          static_cast<int>(sizeof(kTestEobs) / sizeof(kTestEobs[0]));
      for (int ei = 0; ei <= num_eobs; ++ei) {
        const int eob = (ei < num_eobs) ? kTestEobs[ei] : max_eob;
        if (eob > max_eob) continue;
        memset(qcoeff, 0, sizeof(qcoeff));
        for (int c = 0; c < eob; ++c) {
          const int mag = (c % 7 == 0) ? 0 : ((c % 5 == 0) ? 23 : (c & 3));
          qcoeff[scan[c]] = (c & 1) ? -mag : mag;
        }
        const int dc_ctx = txs % DC_SIGN_CONTEXTS;
        VerifyCase(qcoeff, tx_size, tx_type, dc_ctx, &costs_max_u16, eob, 0,
                   "max_u16");
        VerifyCase(qcoeff, tx_size, tx_type, dc_ctx, &costs_overflow, eob, 100,
                   "overflow_all");
        VerifyCase(qcoeff, tx_size, tx_type, dc_ctx, &costs_single_overflow,
                   eob, 100, "overflow_single");
        VerifyCase(qcoeff, tx_size, tx_type, dc_ctx, &costs_normal, eob,
                   -100000, "neg_cost_large");
        qcoeff[scan[eob - 1]] = 0;
        VerifyCase(qcoeff, tx_size, tx_type, dc_ctx, &costs_normal, eob, -1,
                   "neg_cost_minus1");
        if (HasFatalFailure()) return;
      }
    }
  }
}

TEST_P(EncodeTxbCostCoeffsTest, DISABLED_Speed) {
  CostCoeffsTxbFunc test_func = GetParam();
  DECLARE_ALIGNED(16, tran_low_t, qcoeff[MAX_TX_SQUARE]);
  LV_MAP_COEFF_COST costs;
  InitCoeffCosts(&costs);

  for (int txs = TX_4X4; txs < TX_SIZES_ALL; ++txs) {
    const TX_SIZE tx_size = static_cast<TX_SIZE>(txs);
    const int eob = get_txb_wide(tx_size) * get_txb_high(tx_size);
    const int16_t *const scan = get_scan(tx_size, DCT_DCT)->scan;
    memset(qcoeff, 0, sizeof(qcoeff));
    for (int c = 0; c < eob; ++c) {
      const int v = static_cast<int>(rnd_.Rand8() & 7);
      qcoeff[scan[c]] = (rnd_.Rand8() & 1) ? -v : v;
    }
    if (qcoeff[scan[eob - 1]] == 0) qcoeff[scan[eob - 1]] = 1;

    const int iters = 20000000 / eob;
    aom_usec_timer timer_ref, timer_opt;
    int sink = 0;
    aom_usec_timer_start(&timer_ref);
    for (int i = 0; i < iters; ++i) {
      sink ^= av1_cost_coeffs_txb_coeffs_c(qcoeff, tx_size, DCT_DCT, 0, &costs,
                                           eob, 0);
    }
    aom_usec_timer_mark(&timer_ref);

    aom_usec_timer_start(&timer_opt);
    for (int i = 0; i < iters; ++i) {
      sink ^= test_func(qcoeff, tx_size, DCT_DCT, 0, &costs, eob, 0);
    }
    aom_usec_timer_mark(&timer_opt);
    const double t_ref =
        static_cast<double>(aom_usec_timer_elapsed(&timer_ref));
    const double t_opt =
        static_cast<double>(aom_usec_timer_elapsed(&timer_opt));
    printf("cost_coeffs_txb_%2dx%2d: %7.1f ms ref %7.1f ms gain %4.2fx (%d)\n",
           tx_size_wide[txs], tx_size_high[txs], t_opt / 1000.0, t_ref / 1000.0,
           t_ref / (t_opt > 0.0 ? t_opt : 1.0), sink & 1);
  }
}

INSTANTIATE_TEST_SUITE_P(C, EncodeTxbCostCoeffsTest,
                         ::testing::Values(av1_cost_coeffs_txb_coeffs_c));

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(NEON, EncodeTxbCostCoeffsTest,
                         ::testing::Values(av1_cost_coeffs_txb_coeffs_neon));
#endif
}  // namespace
