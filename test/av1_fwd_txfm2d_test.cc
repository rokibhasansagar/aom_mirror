/*
 * Copyright (c) 2016, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include <algorithm>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <tuple>
#include <utility>
#include <vector>

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"
#include "config/av1_rtcd.h"

#include "test/acm_random.h"
#include "test/register_state_check.h"
#include "test/util.h"
#include "test/av1_txfm_test.h"
#include "av1/common/av1_txfm.h"
#include "av1/encoder/hybrid_fwd_txfm.h"
#if CONFIG_AV1_ENCODER && !CONFIG_REALTIME_ONLY && !CONFIG_SHARED
#include "av1/common/cfl.h"
#include "av1/common/reconintra.h"
#endif  // CONFIG_AV1_ENCODER && !CONFIG_REALTIME_ONLY && !CONFIG_SHARED

using libaom_test::ACMRandom;
using libaom_test::bd;
using libaom_test::compute_avg_abs_error;
using libaom_test::input_base;
using libaom_test::tx_type_name;
using libaom_test::TYPE_TXFM;

using std::vector;

namespace {
// tx_type_, tx_size_, max_error_, max_avg_error_
using AV1FwdTxfm2dParam = std::tuple<TX_TYPE, TX_SIZE, double, double>;

class AV1FwdTxfm2d : public ::testing::TestWithParam<AV1FwdTxfm2dParam> {
 public:
  void SetUp() override {
    tx_type_ = GET_PARAM(0);
    tx_size_ = GET_PARAM(1);
    max_error_ = GET_PARAM(2);
    max_avg_error_ = GET_PARAM(3);
    count_ = 500;
    TXFM_2D_FLIP_CFG fwd_txfm_flip_cfg;
    av1_get_fwd_txfm_cfg(tx_type_, tx_size_, &fwd_txfm_flip_cfg);
    amplify_factor_ = libaom_test::get_amplification_factor(tx_type_, tx_size_);
    tx_width_ = tx_size_wide[fwd_txfm_flip_cfg.tx_size];
    tx_height_ = tx_size_high[fwd_txfm_flip_cfg.tx_size];
    ud_flip_ = fwd_txfm_flip_cfg.ud_flip;
    lr_flip_ = fwd_txfm_flip_cfg.lr_flip;

    fwd_txfm_ = libaom_test::fwd_txfm_func_ls[tx_size_];
    txfm2d_size_ = tx_width_ * tx_height_;
    input_ = reinterpret_cast<int16_t *>(
        aom_memalign(16, sizeof(input_[0]) * txfm2d_size_));
    ASSERT_NE(input_, nullptr);
    output_ = reinterpret_cast<int32_t *>(
        aom_memalign(16, sizeof(output_[0]) * txfm2d_size_));
    ASSERT_NE(output_, nullptr);
    ref_input_ = reinterpret_cast<double *>(
        aom_memalign(16, sizeof(ref_input_[0]) * txfm2d_size_));
    ASSERT_NE(ref_input_, nullptr);
    ref_output_ = reinterpret_cast<double *>(
        aom_memalign(16, sizeof(ref_output_[0]) * txfm2d_size_));
    ASSERT_NE(ref_output_, nullptr);
  }

  void RunFwdAccuracyCheck() {
    ACMRandom rnd(ACMRandom::DeterministicSeed());
    double avg_abs_error = 0;
    for (int ci = 0; ci < count_; ci++) {
      for (int ni = 0; ni < txfm2d_size_; ++ni) {
        input_[ni] = rnd.Rand16() % input_base;
        ref_input_[ni] = static_cast<double>(input_[ni]);
        output_[ni] = 0;
        ref_output_[ni] = 0;
      }

      fwd_txfm_(input_, output_, tx_width_, tx_type_, bd);

      if (lr_flip_ && ud_flip_) {
        libaom_test::fliplrud(ref_input_, tx_width_, tx_height_, tx_width_);
      } else if (lr_flip_) {
        libaom_test::fliplr(ref_input_, tx_width_, tx_height_, tx_width_);
      } else if (ud_flip_) {
        libaom_test::flipud(ref_input_, tx_width_, tx_height_, tx_width_);
      }

      libaom_test::reference_hybrid_2d(ref_input_, ref_output_, tx_type_,
                                       tx_size_);

      double actual_max_error = 0;
      for (int ni = 0; ni < txfm2d_size_; ++ni) {
        ref_output_[ni] = round(ref_output_[ni]);
        const double this_error =
            fabs(output_[ni] - ref_output_[ni]) / amplify_factor_;
        actual_max_error = AOMMAX(actual_max_error, this_error);
      }
      EXPECT_GE(max_error_, actual_max_error)
          << "tx_w: " << tx_width_ << " tx_h: " << tx_height_
          << ", tx_type = " << (int)tx_type_;
      if (actual_max_error > max_error_) {  // exit early.
        break;
      }

      avg_abs_error += compute_avg_abs_error<int32_t, double>(
          output_, ref_output_, txfm2d_size_);
    }

    avg_abs_error /= amplify_factor_;
    avg_abs_error /= count_;
    EXPECT_GE(max_avg_error_, avg_abs_error)
        << "tx_size = " << tx_size_ << ", tx_type = " << tx_type_;
  }

  void TearDown() override {
    aom_free(input_);
    aom_free(output_);
    aom_free(ref_input_);
    aom_free(ref_output_);
  }

 private:
  double max_error_;
  double max_avg_error_;
  int count_;
  double amplify_factor_;
  TX_TYPE tx_type_;
  TX_SIZE tx_size_;
  int tx_width_;
  int tx_height_;
  int txfm2d_size_;
  FwdTxfm2dFunc fwd_txfm_;
  int16_t *input_;
  int32_t *output_;
  double *ref_input_;
  double *ref_output_;
  int ud_flip_;  // flip upside down
  int lr_flip_;  // flip left to right
};

static constexpr double avg_error_ls[TX_SIZES_ALL] = {
  0.5,   // 4x4 transform
  0.5,   // 8x8 transform
  1.2,   // 16x16 transform
  6.1,   // 32x32 transform
  3.4,   // 64x64 transform
  0.57,  // 4x8 transform
  0.68,  // 8x4 transform
  0.92,  // 8x16 transform
  1.1,   // 16x8 transform
  4.1,   // 16x32 transform
  6,     // 32x16 transform
  3.5,   // 32x64 transform
  5.7,   // 64x32 transform
  0.6,   // 4x16 transform
  0.9,   // 16x4 transform
  1.2,   // 8x32 transform
  1.7,   // 32x8 transform
  2.0,   // 16x64 transform
  4.7,   // 64x16 transform
};

static constexpr double max_error_ls[TX_SIZES_ALL] = {
  3,    // 4x4 transform
  5,    // 8x8 transform
  11,   // 16x16 transform
  70,   // 32x32 transform
  64,   // 64x64 transform
  3.9,  // 4x8 transform
  4.3,  // 8x4 transform
  12,   // 8x16 transform
  12,   // 16x8 transform
  32,   // 16x32 transform
  46,   // 32x16 transform
  136,  // 32x64 transform
  136,  // 64x32 transform
  5,    // 4x16 transform
  6,    // 16x4 transform
  21,   // 8x32 transform
  13,   // 32x8 transform
  30,   // 16x64 transform
  36,   // 64x16 transform
};

vector<AV1FwdTxfm2dParam> GetTxfm2dParamList() {
  vector<AV1FwdTxfm2dParam> param_list;
  for (int s = 0; s < TX_SIZES; ++s) {
    const double max_error = max_error_ls[s];
    const double avg_error = avg_error_ls[s];
    for (int t = 0; t < TX_TYPES; ++t) {
      const TX_TYPE tx_type = static_cast<TX_TYPE>(t);
      const TX_SIZE tx_size = static_cast<TX_SIZE>(s);
      if (libaom_test::IsTxSizeTypeValid(tx_size, tx_type)) {
        param_list.push_back(
            AV1FwdTxfm2dParam(tx_type, tx_size, max_error, avg_error));
      }
    }
  }
  return param_list;
}

INSTANTIATE_TEST_SUITE_P(C, AV1FwdTxfm2d,
                         ::testing::ValuesIn(GetTxfm2dParamList()));

TEST_P(AV1FwdTxfm2d, RunFwdAccuracyCheck) { RunFwdAccuracyCheck(); }

TEST(AV1FwdTxfm2d, CfgTest) {
  for (int bd_idx = 0; bd_idx < BD_NUM; ++bd_idx) {
    int bd = libaom_test::bd_arr[bd_idx];
    int8_t low_range = libaom_test::low_range_arr[bd_idx];
    int8_t high_range = libaom_test::high_range_arr[bd_idx];
    for (int tx_size = 0; tx_size < TX_SIZES_ALL; ++tx_size) {
      for (int tx_type = 0; tx_type < TX_TYPES; ++tx_type) {
        if (libaom_test::IsTxSizeTypeValid(static_cast<TX_SIZE>(tx_size),
                                           static_cast<TX_TYPE>(tx_type)) ==
            false) {
          continue;
        }
        TXFM_2D_FLIP_CFG cfg;
        av1_get_fwd_txfm_cfg(static_cast<TX_TYPE>(tx_type),
                             static_cast<TX_SIZE>(tx_size), &cfg);
        int8_t stage_range_col[MAX_TXFM_STAGE_NUM];
        int8_t stage_range_row[MAX_TXFM_STAGE_NUM];
        av1_gen_fwd_stage_range(stage_range_col, stage_range_row, &cfg, bd);
        libaom_test::txfm_stage_range_check(stage_range_col, cfg.stage_num_col,
                                            cfg.cos_bit_col, low_range,
                                            high_range);
        libaom_test::txfm_stage_range_check(stage_range_row, cfg.stage_num_row,
                                            cfg.cos_bit_row, low_range,
                                            high_range);
      }
    }
  }
}

using lowbd_fwd_txfm_func = void (*)(const int16_t *src_diff, tran_low_t *coeff,
                                     int diff_stride, TxfmParam *txfm_param);

void AV1FwdTxfm2dMatchTest(TX_SIZE tx_size, lowbd_fwd_txfm_func target_func) {
  const int bd = 8;
  TxfmParam param;
  memset(&param, 0, sizeof(param));
  const int rows = tx_size_high[tx_size];
  const int cols = tx_size_wide[tx_size];
  for (int tx_type = 0; tx_type < TX_TYPES; ++tx_type) {
    if (libaom_test::IsTxSizeTypeValid(
            tx_size, static_cast<TX_TYPE>(tx_type)) == false) {
      continue;
    }

    FwdTxfm2dFunc ref_func = libaom_test::fwd_txfm_func_ls[tx_size];
    if (ref_func != nullptr) {
      DECLARE_ALIGNED(32, int16_t, input_buf[64 * 64 + 16]) = { 0 };
      DECLARE_ALIGNED(32, int32_t, output[64 * 64]);
      DECLARE_ALIGNED(32, int32_t, ref_output[64 * 64]);
      ACMRandom rnd(ACMRandom::DeterministicSeed());
      for (int cnt = 0; cnt < 500; ++cnt) {
        // Test 32B-aligned and non-32B-aligned (16B-aligned) src_diff offsets,
        // minimal stride (cols) vs. 64, and signed residuals in [-255, +255].
        const int input_stride = (cnt == 0) ? 64 : ((cnt & 1) ? cols : 64);
        const int input_offset =
            (cnt == 0) ? 0 : ((cnt == 1 || (cnt & 2)) ? 8 : 0);
        int16_t *const input = input_buf + input_offset;
        if (cnt == 0) {
          for (int c = 0; c < cols; ++c) {
            for (int r = 0; r < rows; ++r) {
              input[r * input_stride + c] = (1 << bd) - 1;
            }
          }
        } else if (cnt == 1) {
          for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
              input[r * input_stride + c] = -((1 << bd) - 1);
            }
          }
        } else if (cnt & 4) {
          for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
              const int a = rnd.Rand16() % (1 << bd);
              const int b = rnd.Rand16() % (1 << bd);
              input[r * input_stride + c] = static_cast<int16_t>(a - b);
            }
          }
        } else {
          for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
              input[r * input_stride + c] = rnd.Rand16() % (1 << bd);
            }
          }
        }
        param.tx_type = (TX_TYPE)tx_type;
        param.tx_size = (TX_SIZE)tx_size;
        param.tx_set_type = EXT_TX_SET_ALL16;
        param.bd = bd;
        memset(output, 0x5a, sizeof(output));
        memset(ref_output, 0, sizeof(ref_output));
        ref_func(input, ref_output, input_stride, (TX_TYPE)tx_type, bd);
        target_func(input, output, input_stride, &param);
        const int check_cols = AOMMIN(32, cols);
        const int check_rows = AOMMIN(32, rows * cols / check_cols);
        for (int r = 0; r < check_rows; ++r) {
          for (int c = 0; c < check_cols; ++c) {
            ASSERT_EQ(ref_output[r * check_cols + c],
                      output[r * check_cols + c])
                << "[" << r << "," << c << "] cnt:" << cnt
                << " tx_size: " << cols << "x" << rows
                << " tx_type: " << tx_type_name[tx_type]
                << " stride: " << input_stride << " offset: " << input_offset;
          }
        }
      }
    }
  }
}

void AV1FwdTxfm2dSpeedTest(TX_SIZE tx_size, lowbd_fwd_txfm_func target_func) {
  TxfmParam param;
  memset(&param, 0, sizeof(param));
  const int rows = tx_size_high[tx_size];
  const int cols = tx_size_wide[tx_size];
  const int num_loops = 1000000 / (rows * cols);

  const int bd = 8;
  for (int tx_type = 0; tx_type < TX_TYPES; ++tx_type) {
    if (libaom_test::IsTxSizeTypeValid(
            tx_size, static_cast<TX_TYPE>(tx_type)) == false) {
      continue;
    }

    FwdTxfm2dFunc ref_func = libaom_test::fwd_txfm_func_ls[tx_size];
    if (ref_func != nullptr) {
      DECLARE_ALIGNED(32, int16_t, input[64 * 64]) = { 0 };
      DECLARE_ALIGNED(32, int32_t, output[64 * 64]);
      DECLARE_ALIGNED(32, int32_t, ref_output[64 * 64]);
      int input_stride = 64;
      ACMRandom rnd(ACMRandom::DeterministicSeed());

      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          input[r * input_stride + c] = rnd.Rand16() % (1 << bd);
        }
      }

      param.tx_type = (TX_TYPE)tx_type;
      param.tx_size = (TX_SIZE)tx_size;
      param.tx_set_type = EXT_TX_SET_ALL16;
      param.bd = bd;

      aom_usec_timer ref_timer, test_timer;

      aom_usec_timer_start(&ref_timer);
      for (int i = 0; i < num_loops; ++i) {
        ref_func(input, ref_output, input_stride, (TX_TYPE)tx_type, bd);
      }
      aom_usec_timer_mark(&ref_timer);
      const int elapsed_time_c =
          static_cast<int>(aom_usec_timer_elapsed(&ref_timer));

      aom_usec_timer_start(&test_timer);
      for (int i = 0; i < num_loops; ++i) {
        target_func(input, output, input_stride, &param);
      }
      aom_usec_timer_mark(&test_timer);
      const int elapsed_time_simd =
          static_cast<int>(aom_usec_timer_elapsed(&test_timer));

      printf(
          "txfm_size[%2dx%-2d] \t txfm_type[%d] \t c_time=%d \t"
          "simd_time=%d \t gain=%d \n",
          rows, cols, tx_type, elapsed_time_c, elapsed_time_simd,
          (elapsed_time_c / elapsed_time_simd));
    }
  }
}

using FwdTxfmFunc = void (*)(const int16_t *src_diff, tran_low_t *coeff,
                             int diff_stride, TxfmParam *txfm_param);

void BuildMixedTxTypeSchedule(TX_SIZE tx_size, TX_TYPE *schedule,
                              int schedule_len) {
  vector<TX_TYPE> valid_types;
  for (int t = 0; t < TX_TYPES; ++t) {
    const TX_TYPE tx_type = static_cast<TX_TYPE>(t);
    if (libaom_test::IsTxSizeTypeValid(tx_size, tx_type)) {
      valid_types.push_back(tx_type);
    }
  }

  ACMRandom rnd(ACMRandom::DeterministicSeed());
  if (libaom_test::IsTxSizeTypeValid(tx_size, ADST_ADST)) {
    // Sizes with max(w, h) <= 16 allow all 16 transform types: populate half of
    // the schedule with complete cycles of all 16 valid types (guaranteeing
    // full I-cache coverage) and half with DTT4 intra/inter modes (~16%
    // DCT_DCT, ~84% non-DCT_DCT), then shuffle using high-entropy Rand16 bits.
    static constexpr TX_TYPE kDtt4Types[4] = { DCT_DCT, ADST_DCT, DCT_ADST,
                                               ADST_ADST };
    const int num_valid = static_cast<int>(valid_types.size());
    const int half_len = schedule_len / 2;
    for (int i = 0; i < half_len; ++i) {
      schedule[i] = valid_types[i % num_valid];
    }
    for (int i = half_len; i < schedule_len; ++i) {
      schedule[i] = kDtt4Types[i & 3];
    }
    for (int i = schedule_len - 1; i > 0; --i) {
      std::swap(schedule[i], schedule[rnd.Rand16() % (i + 1)]);
    }
  } else if (libaom_test::IsTxSizeTypeValid(tx_size, IDTX)) {
    // Sizes whose larger dimension is 32 allow only DCT_DCT and IDTX (75%
    // DCT_DCT, 25% IDTX), shuffled with high-entropy Rand16 bits.
    const int idtx_count = schedule_len / 4;
    for (int i = 0; i < schedule_len; ++i) {
      schedule[i] = (i < idtx_count) ? IDTX : DCT_DCT;
    }
    for (int i = schedule_len - 1; i > 0; --i) {
      std::swap(schedule[i], schedule[rnd.Rand16() % (i + 1)]);
    }
  } else {
    for (int i = 0; i < schedule_len; ++i) {
      schedule[i] = valid_types[0];
    }
  }
}

void AV1FwdTxfm2dMixedSpeedTest(TX_SIZE tx_size, int bit_depth,
                                FwdTxfmFunc target_func) {
  const FwdTxfm2dFunc ref_func = libaom_test::fwd_txfm_func_ls[tx_size];
  if (ref_func == nullptr) return;

  // 4096 entries (16 KB) stays L1D-resident while exceeding hardware branch
  // history lengths so dynamic branch-misprediction penalties are captured.
  static constexpr int kScheduleLen = 4096;
  static_assert((kScheduleLen & (kScheduleLen - 1)) == 0,
                "kScheduleLen must be a power of two");
  TX_TYPE schedule[kScheduleLen];
  BuildMixedTxTypeSchedule(tx_size, schedule, kScheduleLen);

  const int rows = tx_size_high[tx_size];
  const int cols = tx_size_wide[tx_size];
  const int num_loops = AOMMAX(1000, (1000000 * 4) / (rows * cols));
  const int input_stride = 64;

  DECLARE_ALIGNED(32, int16_t, input[64 * 64]) = { 0 };
  DECLARE_ALIGNED(32, tran_low_t, output[64 * 64]);
  DECLARE_ALIGNED(32, tran_low_t, ref_output[64 * 64]) = { 0 };
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const int a = rnd.Rand16() % (1 << bit_depth);
      const int b = rnd.Rand16() % (1 << bit_depth);
      input[r * input_stride + c] = static_cast<int16_t>(a - b);
    }
  }

  TxfmParam param;
  memset(&param, 0, sizeof(param));
  param.tx_size = tx_size;
  param.tx_set_type = EXT_TX_SET_ALL16;
  param.bd = bit_depth;

  for (int i = 0; i < kScheduleLen; ++i) {
    ASSERT_TRUE(libaom_test::IsTxSizeTypeValid(tx_size, schedule[i]));
  }
  const int check_cols = AOMMIN(32, cols);
  const int check_rows = AOMMIN(32, rows * cols / check_cols);
  const int num_coeffs = check_cols * check_rows;
  for (int t = 0; t < TX_TYPES; ++t) {
    const TX_TYPE tx_type = static_cast<TX_TYPE>(t);
    if (!libaom_test::IsTxSizeTypeValid(tx_size, tx_type)) continue;
    param.tx_type = tx_type;
    memset(output, 0x5a, sizeof(output));
    memset(ref_output, 0, sizeof(ref_output));
    ref_func(input, ref_output, input_stride, tx_type, bit_depth);
    target_func(input, output, input_stride, &param);
    for (int j = 0; j < num_coeffs; ++j) {
      ASSERT_EQ(ref_output[j], output[j])
          << "j=" << j << " tx_size=" << cols << "x" << rows
          << " tx_type=" << tx_type_name[tx_type] << " bd=" << bit_depth;
    }
  }

  aom_usec_timer ref_timer, test_timer;
  aom_usec_timer_start(&ref_timer);
  for (int i = 0; i < num_loops; ++i) {
    const TX_TYPE tx_type = schedule[i & (kScheduleLen - 1)];
    ref_func(input, ref_output, input_stride, tx_type, bit_depth);
  }
  aom_usec_timer_mark(&ref_timer);
  const double elapsed_time_c =
      static_cast<double>(aom_usec_timer_elapsed(&ref_timer));

  aom_usec_timer_start(&test_timer);
  for (int i = 0; i < num_loops; ++i) {
    param.tx_type = schedule[i & (kScheduleLen - 1)];
    target_func(input, output, input_stride, &param);
  }
  aom_usec_timer_mark(&test_timer);
  const double elapsed_time_simd =
      static_cast<double>(aom_usec_timer_elapsed(&test_timer));

  const double gain =
      (elapsed_time_simd > 0.0) ? (elapsed_time_c / elapsed_time_simd) : 0.0;
  printf(
      "txfm_size[%2dx%-2d] bd[%2d] txfm_type[MIXED] \t c_time=%.0f us \t"
      "simd_time=%.0f us (%.1f ns/call) \t gain=%.2fx\n",
      cols, rows, bit_depth, elapsed_time_c, elapsed_time_simd,
      (elapsed_time_simd * 1000.0) / num_loops, gain);
}

using LbdFwdTxfm2dParam = std::tuple<TX_SIZE, lowbd_fwd_txfm_func>;

class AV1FwdTxfm2dTest : public ::testing::TestWithParam<LbdFwdTxfm2dParam> {};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(AV1FwdTxfm2dTest);

TEST_P(AV1FwdTxfm2dTest, match) {
  AV1FwdTxfm2dMatchTest(GET_PARAM(0), GET_PARAM(1));
}
TEST_P(AV1FwdTxfm2dTest, DISABLED_Speed) {
  AV1FwdTxfm2dSpeedTest(GET_PARAM(0), GET_PARAM(1));
}
TEST_P(AV1FwdTxfm2dTest, DISABLED_MixedTxTypeSpeed) {
  AV1FwdTxfm2dMixedSpeedTest(GET_PARAM(0), 8, GET_PARAM(1));
}
TEST(AV1FwdTxfm2dTest, DCTScaleTest) {
  BitDepthInfo bd_info;
  bd_info.bit_depth = 8;
  bd_info.use_highbitdepth_buf = 0;
  DECLARE_ALIGNED(32, int16_t, src_diff[1024]);
  DECLARE_ALIGNED(32, tran_low_t, coeff[1024]);

  const TX_SIZE tx_size_list[4] = { TX_4X4, TX_8X8, TX_16X16, TX_32X32 };
  const int stride_list[4] = { 4, 8, 16, 32 };
  const int ref_scale_list[4] = { 64, 64, 64, 16 };

  for (int i = 0; i < 4; i++) {
    TX_SIZE tx_size = tx_size_list[i];
    int stride = stride_list[i];
    int array_size = stride * stride;

    for (int j = 0; j < array_size; j++) {
      src_diff[j] = 8;
      coeff[j] = 0;
    }

    av1_quick_txfm(/*use_hadamard=*/0, tx_size, bd_info, src_diff, stride,
                   coeff);

    double input_sse = 0;
    double output_sse = 0;
    for (int j = 0; j < array_size; j++) {
      input_sse += pow(src_diff[j], 2);
      output_sse += pow(coeff[j], 2);
    }

    double scale = output_sse / input_sse;

    EXPECT_NEAR(scale, ref_scale_list[i], 5);
  }
}
TEST(AV1FwdTxfm2dTest, HadamardScaleTest) {
  BitDepthInfo bd_info;
  bd_info.bit_depth = 8;
  bd_info.use_highbitdepth_buf = 0;
  DECLARE_ALIGNED(32, int16_t, src_diff[1024]);
  DECLARE_ALIGNED(32, tran_low_t, coeff[1024]);

  const TX_SIZE tx_size_list[4] = { TX_4X4, TX_8X8, TX_16X16, TX_32X32 };
  const int stride_list[4] = { 4, 8, 16, 32 };
  const int ref_scale_list[4] = { 1, 64, 64, 16 };

  for (int i = 0; i < 4; i++) {
    TX_SIZE tx_size = tx_size_list[i];
    int stride = stride_list[i];
    int array_size = stride * stride;

    for (int j = 0; j < array_size; j++) {
      src_diff[j] = 8;
      coeff[j] = 0;
    }

    av1_quick_txfm(/*use_hadamard=*/1, tx_size, bd_info, src_diff, stride,
                   coeff);

    double input_sse = 0;
    double output_sse = 0;
    for (int j = 0; j < array_size; j++) {
      input_sse += pow(src_diff[j], 2);
      output_sse += pow(coeff[j], 2);
    }

    double scale = output_sse / input_sse;

    EXPECT_NEAR(scale, ref_scale_list[i], 5);
  }
}
using ::testing::Combine;
using ::testing::Values;
using ::testing::ValuesIn;

#if AOM_ARCH_X86 && HAVE_SSE2
static constexpr TX_SIZE fwd_txfm_for_sse2[] = {
  TX_4X4,
  TX_8X8,
  TX_16X16,
  TX_32X32,
  // TX_64X64,
  TX_4X8,
  TX_8X4,
  TX_8X16,
  TX_16X8,
  TX_16X32,
  TX_32X16,
  // TX_32X64,
  // TX_64X32,
  TX_4X16,
  TX_16X4,
  TX_8X32,
  TX_32X8,
  TX_16X64,
  TX_64X16,
};

INSTANTIATE_TEST_SUITE_P(SSE2, AV1FwdTxfm2dTest,
                         Combine(ValuesIn(fwd_txfm_for_sse2),
                                 Values(av1_lowbd_fwd_txfm_sse2)));
#endif  // AOM_ARCH_X86 && HAVE_SSE2

#if HAVE_SSE4_1
static constexpr TX_SIZE fwd_txfm_for_sse41[] = {
  TX_4X4,  TX_8X8,  TX_16X16, TX_32X32, TX_64X64, TX_4X8,   TX_8X4,
  TX_8X16, TX_16X8, TX_16X32, TX_32X16, TX_32X64, TX_64X32, TX_4X16,
  TX_16X4, TX_8X32, TX_32X8,  TX_16X64, TX_64X16
};

INSTANTIATE_TEST_SUITE_P(SSE4_1, AV1FwdTxfm2dTest,
                         Combine(ValuesIn(fwd_txfm_for_sse41),
                                 Values(av1_lowbd_fwd_txfm_sse4_1)));
#endif  // HAVE_SSE4_1

#if HAVE_AVX2
static constexpr TX_SIZE fwd_txfm_for_avx2[] = {
  TX_4X4,  TX_8X8,  TX_16X16, TX_32X32, TX_64X64, TX_4X8,   TX_8X4,
  TX_8X16, TX_16X8, TX_16X32, TX_32X16, TX_32X64, TX_64X32, TX_4X16,
  TX_16X4, TX_8X32, TX_32X8,  TX_16X64, TX_64X16,
};

INSTANTIATE_TEST_SUITE_P(AVX2, AV1FwdTxfm2dTest,
                         Combine(ValuesIn(fwd_txfm_for_avx2),
                                 Values(av1_lowbd_fwd_txfm_avx2)));
#endif  // HAVE_AVX2

#if CONFIG_HIGHWAY && HAVE_AVX512
static constexpr TX_SIZE fwd_txfm_for_avx512[] = {
  TX_4X4,  TX_8X8,  TX_16X16, TX_32X32, TX_64X64, TX_4X8,   TX_8X4,
  TX_8X16, TX_16X8, TX_16X32, TX_32X16, TX_32X64, TX_64X32, TX_4X16,
  TX_16X4, TX_8X32, TX_32X8,  TX_16X64, TX_64X16,
};

INSTANTIATE_TEST_SUITE_P(AVX512, AV1FwdTxfm2dTest,
                         Combine(ValuesIn(fwd_txfm_for_avx512),
                                 Values(av1_lowbd_fwd_txfm_avx512)));
#endif  // HAVE_AVX512

#if HAVE_NEON

static constexpr TX_SIZE fwd_txfm_for_neon[] = {
  TX_4X4,  TX_8X8,  TX_16X16, TX_32X32, TX_64X64, TX_4X8,   TX_8X4,
  TX_8X16, TX_16X8, TX_16X32, TX_32X16, TX_32X64, TX_64X32, TX_4X16,
  TX_16X4, TX_8X32, TX_32X8,  TX_16X64, TX_64X16
};

INSTANTIATE_TEST_SUITE_P(NEON, AV1FwdTxfm2dTest,
                         Combine(ValuesIn(fwd_txfm_for_neon),
                                 Values(av1_lowbd_fwd_txfm_neon)));

#endif  // HAVE_NEON

using Highbd_fwd_txfm_func = void (*)(const int16_t *src_diff,
                                      tran_low_t *coeff, int diff_stride,
                                      TxfmParam *txfm_param);

void AV1HighbdFwdTxfm2dMatchTest(TX_SIZE tx_size,
                                 Highbd_fwd_txfm_func target_func) {
  const int bd_ar[2] = { 10, 12 };
  TxfmParam param;
  memset(&param, 0, sizeof(param));
  const int rows = tx_size_high[tx_size];
  const int cols = tx_size_wide[tx_size];
  for (int i = 0; i < 2; ++i) {
    const int bd = bd_ar[i];
    for (int tx_type = 0; tx_type < TX_TYPES; ++tx_type) {
      if (libaom_test::IsTxSizeTypeValid(
              tx_size, static_cast<TX_TYPE>(tx_type)) == false) {
        continue;
      }

      FwdTxfm2dFunc ref_func = libaom_test::fwd_txfm_func_ls[tx_size];
      if (ref_func != nullptr) {
        DECLARE_ALIGNED(32, int16_t, input[64 * 64]) = { 0 };
        DECLARE_ALIGNED(32, int32_t, output[64 * 64]);
        DECLARE_ALIGNED(32, int32_t, ref_output[64 * 64]);
        int input_stride = 64;
        ACMRandom rnd(ACMRandom::DeterministicSeed());
        for (int cnt = 0; cnt < 500; ++cnt) {
          if (cnt == 0) {
            for (int r = 0; r < rows; ++r) {
              for (int c = 0; c < cols; ++c) {
                input[r * input_stride + c] = (1 << bd) - 1;
              }
            }
          } else {
            for (int r = 0; r < rows; ++r) {
              for (int c = 0; c < cols; ++c) {
                input[r * input_stride + c] = rnd.Rand16() % (1 << bd);
              }
            }
          }
          param.tx_type = (TX_TYPE)tx_type;
          param.tx_size = (TX_SIZE)tx_size;
          param.tx_set_type = EXT_TX_SET_ALL16;
          param.bd = bd;

          ref_func(input, ref_output, input_stride, (TX_TYPE)tx_type, bd);
          target_func(input, output, input_stride, &param);
          const int check_cols = AOMMIN(32, cols);
          const int check_rows = AOMMIN(32, rows * cols / check_cols);
          for (int r = 0; r < check_rows; ++r) {
            for (int c = 0; c < check_cols; ++c) {
              ASSERT_EQ(ref_output[c * check_rows + r],
                        output[c * check_rows + r])
                  << "[" << r << "," << c << "] cnt:" << cnt
                  << " tx_size: " << cols << "x" << rows
                  << " tx_type: " << tx_type;
            }
          }
        }
      }
    }
  }
}

void AV1HighbdFwdTxfm2dSpeedTest(TX_SIZE tx_size,
                                 Highbd_fwd_txfm_func target_func) {
  const int bd_ar[2] = { 10, 12 };
  TxfmParam param;
  memset(&param, 0, sizeof(param));
  const int rows = tx_size_high[tx_size];
  const int cols = tx_size_wide[tx_size];
  const int num_loops = 1000000 / (rows * cols);

  for (int i = 0; i < 2; ++i) {
    const int bd = bd_ar[i];
    for (int tx_type = 0; tx_type < TX_TYPES; ++tx_type) {
      if (libaom_test::IsTxSizeTypeValid(
              tx_size, static_cast<TX_TYPE>(tx_type)) == false) {
        continue;
      }

      FwdTxfm2dFunc ref_func = libaom_test::fwd_txfm_func_ls[tx_size];
      if (ref_func != nullptr) {
        DECLARE_ALIGNED(32, int16_t, input[64 * 64]) = { 0 };
        DECLARE_ALIGNED(32, int32_t, output[64 * 64]);
        DECLARE_ALIGNED(32, int32_t, ref_output[64 * 64]);
        int input_stride = 64;
        ACMRandom rnd(ACMRandom::DeterministicSeed());

        for (int r = 0; r < rows; ++r) {
          for (int c = 0; c < cols; ++c) {
            input[r * input_stride + c] = rnd.Rand16() % (1 << bd);
          }
        }

        param.tx_type = (TX_TYPE)tx_type;
        param.tx_size = (TX_SIZE)tx_size;
        param.tx_set_type = EXT_TX_SET_ALL16;
        param.bd = bd;

        aom_usec_timer ref_timer, test_timer;

        aom_usec_timer_start(&ref_timer);
        for (int j = 0; j < num_loops; ++j) {
          ref_func(input, ref_output, input_stride, (TX_TYPE)tx_type, bd);
        }
        aom_usec_timer_mark(&ref_timer);
        const int elapsed_time_c =
            static_cast<int>(aom_usec_timer_elapsed(&ref_timer));

        aom_usec_timer_start(&test_timer);
        for (int j = 0; j < num_loops; ++j) {
          target_func(input, output, input_stride, &param);
        }
        aom_usec_timer_mark(&test_timer);
        const int elapsed_time_simd =
            static_cast<int>(aom_usec_timer_elapsed(&test_timer));

        printf(
            "txfm_size[%2dx%-2d] \t txfm_type[%d] \t c_time=%d \t"
            "simd_time=%d \t gain=%d \n",
            cols, rows, tx_type, elapsed_time_c, elapsed_time_simd,
            (elapsed_time_c / elapsed_time_simd));
      }
    }
  }
}

using HighbdFwdTxfm2dParam = std::tuple<TX_SIZE, Highbd_fwd_txfm_func>;

class AV1HighbdFwdTxfm2dTest
    : public ::testing::TestWithParam<HighbdFwdTxfm2dParam> {};
GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(AV1HighbdFwdTxfm2dTest);

TEST_P(AV1HighbdFwdTxfm2dTest, match) {
  AV1HighbdFwdTxfm2dMatchTest(GET_PARAM(0), GET_PARAM(1));
}

TEST_P(AV1HighbdFwdTxfm2dTest, DISABLED_Speed) {
  AV1HighbdFwdTxfm2dSpeedTest(GET_PARAM(0), GET_PARAM(1));
}

TEST_P(AV1HighbdFwdTxfm2dTest, DISABLED_MixedTxTypeSpeed) {
  static constexpr int kBitDepths[2] = { 10, 12 };
  for (int bit_depth : kBitDepths) {
    ASSERT_NO_FATAL_FAILURE(
        AV1FwdTxfm2dMixedSpeedTest(GET_PARAM(0), bit_depth, GET_PARAM(1)));
  }
}

using ::testing::Combine;
using ::testing::Values;
using ::testing::ValuesIn;

#if HAVE_SSE4_1
static constexpr TX_SIZE Highbd_fwd_txfm_for_sse4_1[] = {
  TX_4X4,  TX_8X8,  TX_16X16, TX_32X32, TX_64X64, TX_4X8,   TX_8X4,
  TX_8X16, TX_16X8, TX_16X32, TX_32X16, TX_32X64, TX_64X32,
#if !CONFIG_REALTIME_ONLY
  TX_4X16, TX_16X4, TX_8X32,  TX_32X8,  TX_16X64, TX_64X16,
#endif  // !CONFIG_REALTIME_ONLY
};

INSTANTIATE_TEST_SUITE_P(SSE4_1, AV1HighbdFwdTxfm2dTest,
                         Combine(ValuesIn(Highbd_fwd_txfm_for_sse4_1),
                                 Values(av1_highbd_fwd_txfm)));
#endif  // HAVE_SSE4_1
#if HAVE_AVX2
static constexpr TX_SIZE Highbd_fwd_txfm_for_avx2[] = { TX_8X8,   TX_16X16,
                                                        TX_32X32, TX_64X64,
                                                        TX_8X16,  TX_16X8 };

INSTANTIATE_TEST_SUITE_P(AVX2, AV1HighbdFwdTxfm2dTest,
                         Combine(ValuesIn(Highbd_fwd_txfm_for_avx2),
                                 Values(av1_highbd_fwd_txfm)));
#endif  // HAVE_AVX2

#if HAVE_NEON
static constexpr TX_SIZE Highbd_fwd_txfm_for_neon[] = {
  TX_4X4,  TX_8X8,  TX_16X16, TX_32X32, TX_64X64, TX_4X8,   TX_8X4,
  TX_8X16, TX_16X8, TX_16X32, TX_32X16, TX_32X64, TX_64X32,
#if !CONFIG_REALTIME_ONLY
  TX_4X16, TX_16X4, TX_8X32,  TX_32X8,  TX_16X64, TX_64X16
#endif  // !CONFIG_REALTIME_ONLY
};

INSTANTIATE_TEST_SUITE_P(NEON, AV1HighbdFwdTxfm2dTest,
                         Combine(ValuesIn(Highbd_fwd_txfm_for_neon),
                                 Values(av1_highbd_fwd_txfm)));
#endif  // HAVE_NEON

#if CONFIG_AV1_ENCODER && !CONFIG_REALTIME_ONLY && !CONFIG_SHARED
TEST(CflLbd, DispatchAndFallback) {
  static constexpr TX_SIZE kCflTxSizes[] = {
    TX_4X4,  TX_4X8,  TX_8X4,  TX_4X16,  TX_16X4,  TX_8X8,   TX_8X16,
    TX_16X8, TX_8X32, TX_32X8, TX_16X16, TX_16X32, TX_32X16, TX_32X32,
  };
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  DECLARE_ALIGNED(32, uint8_t, src[32 * 48]);
  for (int i = 0; i < 32 * 48; ++i) src[i] = rnd.Rand8();

  for (TX_SIZE tx_size : kCflTxSizes) {
    const int w = tx_size_wide[tx_size];
    const int h = tx_size_high[tx_size];
    const cfl_subtract_average_fn sub_avg =
        cfl_get_subtract_average_fn(tx_size);

    // Flat buffer (<= kCflFlatAcThreshold = 31): both C and RTCD return 1.
    CFL_CTX cfl_flat = {};
    cfl_flat.buf_width = w;
    cfl_flat.buf_height = h;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        cfl_flat.recon_buf_q3[y * CFL_BUF_LINE + x] =
            1000 + ((y & 1) ? 31 : -31);
      }
    }
    CFL_CTX cfl_flat_rtcd = cfl_flat;
    EXPECT_EQ(av1_cfl_prepare_ac_lbd_c(&cfl_flat, tx_size), 1);
    EXPECT_EQ(cfl_flat.are_parameters_computed, 1);
    int rtcd_flat = -1;
    API_REGISTER_STATE_CHECK(
        rtcd_flat = av1_cfl_prepare_ac_lbd(&cfl_flat_rtcd, tx_size));
    EXPECT_EQ(rtcd_flat, 1);
    EXPECT_EQ(cfl_flat_rtcd.are_parameters_computed, 1);

    // Non-flat correlated buffer: C and RTCD agree on ac_buf_q3 and alpha idx.
    CFL_CTX cfl_c = {};
    cfl_c.buf_width = w;
    cfl_c.buf_height = h;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        cfl_c.recon_buf_q3[y * CFL_BUF_LINE + x] =
            static_cast<uint16_t>(rnd.Rand8() << 3);
      }
    }
    CFL_CTX cfl_rtcd = cfl_c;
    CFL_CTX cfl_ref = cfl_c;
    sub_avg(cfl_ref.recon_buf_q3, cfl_ref.ac_buf_q3);

    const int prep_c = av1_cfl_prepare_ac_lbd_c(&cfl_c, tx_size);
    int prep_rtcd = -1;
    API_REGISTER_STATE_CHECK(prep_rtcd =
                                 av1_cfl_prepare_ac_lbd(&cfl_rtcd, tx_size));
    EXPECT_EQ(prep_c, 0);
    EXPECT_EQ(prep_rtcd, prep_c);
    EXPECT_EQ(cfl_c.are_parameters_computed, 1);
    EXPECT_EQ(cfl_rtcd.are_parameters_computed, 1);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        ASSERT_EQ(cfl_c.ac_buf_q3[y * CFL_BUF_LINE + x],
                  cfl_ref.ac_buf_q3[y * CFL_BUF_LINE + x]);
        ASSERT_EQ(cfl_rtcd.ac_buf_q3[y * CFL_BUF_LINE + x],
                  cfl_ref.ac_buf_q3[y * CFL_BUF_LINE + x]);
      }
    }

    const int pick_c = av1_cfl_pick_plane_parameter_lbd_c(cfl_c.ac_buf_q3, src,
                                                          48, 128, tx_size);
    int pick_rtcd = -1;
    API_REGISTER_STATE_CHECK(pick_rtcd = av1_cfl_pick_plane_parameter_lbd(
                                 cfl_rtcd.ac_buf_q3, src, 48, 128, tx_size));
    EXPECT_GE(pick_c, 0);
    EXPECT_LT(pick_c, CFL_MAGS_SIZE);
    EXPECT_EQ(pick_rtcd, pick_c);
  }
}

TEST(CflLbd, ComputeDcValCflLbdMatchRef) {
  av1_init_intra_predictors();
  static constexpr TX_SIZE kCflTxSizes[] = {
    TX_4X4,  TX_4X8,  TX_8X4,  TX_4X16,  TX_16X4,  TX_8X8,   TX_8X16,
    TX_16X8, TX_8X32, TX_32X8, TX_16X16, TX_16X32, TX_32X16, TX_32X32,
  };
  static constexpr int kSubsampling[3][2] = { { 1, 1 }, { 1, 0 }, { 0, 0 } };
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  const int stride = 65;
  DECLARE_ALIGNED(32, uint8_t, buf[48 * 80]);
  DECLARE_ALIGNED(32, uint8_t, ref_dst[32 * 80]);
  uint8_t *const dst = buf + 2 * stride + 16;

  for (TX_SIZE tx_size : kCflTxSizes) {
    const int w = tx_size_wide[tx_size];
    const int h = tx_size_high[tx_size];
    const int right_cases[] = { w + 4, w, std::max(4, w - 4), 4, 0, -4 };
    const int bottom_cases[] = { h + 4, h, std::max(4, h - 4), 4, 0, -4 };

    for (int ss_idx = 0; ss_idx < 3; ++ss_idx) {
      const int ss_x = kSubsampling[ss_idx][0];
      const int ss_y = kSubsampling[ss_idx][1];
      const int plane = (ss_idx & 1) ? AOM_PLANE_V : AOM_PLANE_U;
      for (int have_top = 0; have_top <= 1; ++have_top) {
        for (int have_left = 0; have_left <= 1; ++have_left) {
          for (int r_idx = 0; r_idx < 6; ++r_idx) {
            for (int b_idx = 0; b_idx < 6; ++b_idx) {
              for (int x = -1; x < w; ++x) dst[-stride + x] = rnd.Rand8();
              for (int y = 0; y < h; ++y) dst[y * stride - 1] = rnd.Rand8();
              ref_dst[0] = 0x5a;

              MACROBLOCKD xd = {};
              YV12_BUFFER_CONFIG cur_buf = {};
              MB_MODE_INFO mbmi = {};
              MB_MODE_INFO *mi_ptr = &mbmi;
              xd.cur_buf = &cur_buf;
              xd.bd = 8;
              xd.mi = &mi_ptr;
              xd.chroma_up_available = have_top != 0;
              xd.chroma_left_available = have_left != 0;
              xd.up_available = have_top != 0;
              xd.left_available = have_left != 0;
              xd.plane[plane].dst.buf = dst;
              xd.plane[plane].dst.stride = stride;
              xd.plane[plane].subsampling_x = ss_x;
              xd.plane[plane].subsampling_y = ss_y;
              xd.plane[plane].width = w;
              xd.plane[plane].height = h;
              xd.mb_to_right_edge =
                  (right_cases[r_idx] - w) * (1 << (3 + ss_x));
              xd.mb_to_bottom_edge =
                  (bottom_cases[b_idx] - h) * (1 << (3 + ss_y));

              const uint8_t got_dc =
                  av1_compute_dc_val_cfl_lbd(&xd, plane, tx_size);
              av1_predict_intra_block(&xd, BLOCK_INVALID, 0, w, h, tx_size,
                                      DC_PRED, 0, 0, FILTER_INTRA_MODES, dst,
                                      stride, ref_dst, 64, 0, 0, plane);
              ASSERT_EQ(got_dc, ref_dst[0])
                  << w << "x" << h << " plane=" << plane << " ss=" << ss_x
                  << "x" << ss_y << " top=" << have_top << " left=" << have_left
                  << " right=" << right_cases[r_idx]
                  << " bottom=" << bottom_cases[b_idx];
            }
          }
        }
      }
    }
  }
}

#if HAVE_AVX2 && !CONFIG_HIGHWAY
TEST(AVX2, Av1CflPickPlaneParameterLbdMatchRef) {
  static constexpr TX_SIZE kCflTxSizes[] = {
    TX_4X4,  TX_4X8,  TX_8X4,  TX_4X16,  TX_16X4,  TX_8X8,   TX_8X16,
    TX_16X8, TX_8X32, TX_32X8, TX_16X16, TX_16X32, TX_32X16, TX_32X32,
  };
  ACMRandom rnd(ACMRandom::DeterministicSeed());
  const int dst_stride = 64;
  DECLARE_ALIGNED(32, uint8_t, src_buf[32 * 64 + 16]);
  DECLARE_ALIGNED(32, uint8_t, dst[64 * 64]);
  DECLARE_ALIGNED(32, int16_t, src_diff[32 * 32]);
  DECLARE_ALIGNED(32, tran_low_t, coeff[32 * 32]);

  for (TX_SIZE tx_size : kCflTxSizes) {
    const int w = tx_size_wide[tx_size];
    const int h = tx_size_high[tx_size];
    const int n_coeffs = tx_size_2d[tx_size];
    const cfl_predict_lbd_fn predict_lbd = cfl_get_predict_lbd_fn(tx_size);
    ASSERT_NE(predict_lbd, nullptr);
    const cfl_subtract_average_fn sub_avg =
        cfl_get_subtract_average_fn(tx_size);

    for (int mode = 0; mode < 7; ++mode) {
      // Mix tight (w), odd (37), and misaligned (src_buf + 1) src pointers.
      const int src_stride = (mode == 1) ? w : ((mode & 1) ? 37 : 48);
      uint8_t *const src = src_buf + ((mode & 1) ? 1 : 0);
      CFL_CTX cfl_got = {};
      CFL_CTX cfl_ref = {};
      const int bw = (mode == 1 && w > 4) ? (w - 4) : w;
      const int bh = (mode == 1 && h > 4) ? (h - 4) : h;
      cfl_got.buf_width = bw;
      cfl_got.buf_height = bh;
      cfl_ref.buf_width = w;
      cfl_ref.buf_height = h;
      memset(cfl_got.ac_buf_q3, 0x5a, sizeof(cfl_got.ac_buf_q3));

      const uint16_t base_q3 = static_cast<uint16_t>(rnd.Rand8() << 3);
      for (int y = 0; y < bh; ++y) {
        for (int x = 0; x < bw; ++x) {
          uint16_t val_q3 = 0;
          if (mode == 2) {
            val_q3 = static_cast<uint16_t>(
                (base_q3 >= 1 && base_q3 <= 2039)
                    ? base_q3 + (static_cast<int>(rnd(3)) - 1)
                    : 1000);
          } else if (mode == 3) {
            // Exact boundary inside kCflFlatAcThreshold (31): ac_q3 = +/-31.
            val_q3 = static_cast<uint16_t>(1000 + ((y & 1) ? 31 : -31));
          } else if (mode == 4) {
            // Exact boundary above kCflFlatAcThreshold (31): ac_q3 = +/-32.
            val_q3 = static_cast<uint16_t>(1000 + ((y & 1) ? 32 : -32));
          } else if (mode == 6) {
            // Structured spatial frequencies to catch vertical row
            // permutations.
            val_q3 = static_cast<uint16_t>(
                ((y * 17 + x * 11 + static_cast<int>(rnd(16))) & 0x7f) << 3);
          } else {
            val_q3 = static_cast<uint16_t>(rnd.Rand8() << 3);
          }
          cfl_got.recon_buf_q3[y * CFL_BUF_LINE + x] = val_q3;
        }
      }
      for (int y = 0; y < h; ++y) {
        const int sy = (y < bh) ? y : (bh - 1);
        for (int x = 0; x < w; ++x) {
          const int sx = (x < bw) ? x : (bw - 1);
          cfl_ref.recon_buf_q3[y * CFL_BUF_LINE + x] =
              cfl_got.recon_buf_q3[sy * CFL_BUF_LINE + sx];
        }
      }

      int got_flat = -1;
      API_REGISTER_STATE_CHECK(
          got_flat = av1_cfl_prepare_ac_lbd_avx2(&cfl_got, tx_size));
      sub_avg(cfl_ref.recon_buf_q3, cfl_ref.ac_buf_q3);
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          ASSERT_EQ(cfl_got.ac_buf_q3[y * CFL_BUF_LINE + x],
                    cfl_ref.ac_buf_q3[y * CFL_BUF_LINE + x])
              << w << "x" << h << " mode=" << mode << " y=" << y << " x=" << x;
        }
        for (int x = w; x < CFL_BUF_LINE; ++x) {
          ASSERT_EQ(cfl_got.ac_buf_q3[y * CFL_BUF_LINE + x], 0x5a5a);
        }
      }
      for (int y = h; y < CFL_BUF_LINE; ++y) {
        for (int x = 0; x < CFL_BUF_LINE; ++x) {
          ASSERT_EQ(cfl_got.ac_buf_q3[y * CFL_BUF_LINE + x], 0x5a5a);
        }
      }
      if (mode == 2 || mode == 3) {
        EXPECT_EQ(got_flat, 1) << w << "x" << h << " mode=" << mode;
      } else if (mode == 4) {
        EXPECT_EQ(got_flat, 0) << w << "x" << h << " mode=" << mode;
      }

      uint8_t dc_val = rnd.Rand8();
      if (mode == 5) {
        // Extreme 0/255 checkerboard residuals to stress non-wrapping bounds.
        dc_val = (static_cast<int>(tx_size) & 1) ? 0 : 255;
        for (int y = 0; y < h; ++y) {
          for (int x = 0; x < w; ++x) {
            src[y * src_stride + x] = ((x ^ y) & 1) ? 255 : 0;
          }
        }
      } else if (mode == 6) {
        dc_val = 128;
        const int target_alpha = (static_cast<int>(tx_size) & 1) ? 5 : -6;
        for (int y = 0; y < h; ++y) {
          for (int x = 0; x < w; ++x) {
            const int pred =
                dc_val +
                ROUND_POWER_OF_TWO_SIGNED(
                    target_alpha * cfl_ref.ac_buf_q3[y * CFL_BUF_LINE + x], 6) +
                (static_cast<int>(rnd(5)) - 2);
            src[y * src_stride + x] =
                static_cast<uint8_t>(std::max(0, std::min(255, pred)));
          }
        }
      } else {
        for (int y = 0; y < h; ++y) {
          for (int x = 0; x < w; ++x) {
            src[y * src_stride + x] = rnd.Rand8();
          }
        }
      }

      int got_idx = -1;
      API_REGISTER_STATE_CHECK(
          got_idx = av1_cfl_pick_plane_parameter_lbd_avx2(
              cfl_got.ac_buf_q3, src, src_stride, dc_val, tx_size));

      TxfmParam txfm_param = {};
      txfm_param.tx_type = DCT_DCT;
      txfm_param.tx_size = tx_size;
      txfm_param.lossless = 0;
      txfm_param.bd = 8;
      txfm_param.is_hbd = 0;
      txfm_param.tx_set_type = EXT_TX_SET_ALL16;

      for (int y = 0; y < h; ++y) {
        memset(dst + y * dst_stride, dc_val, w);
      }
      aom_subtract_block(h, w, src_diff, w, src, src_stride, dst, dst_stride);
      av1_lowbd_fwd_txfm(src_diff, coeff, w, &txfm_param);
      int64_t best_cfl_cost = aom_satd(coeff, n_coeffs);
      int ref_idx = CFL_INDEX_ZERO;

      for (int si = 0; si < 2; ++si) {
        const int dir = si ? -1 : 1;
        for (int i = 1; i <= CFL_INDEX_ZERO; ++i) {
          const int alpha_q3 = dir * i;
          for (int y = 0; y < h; ++y) {
            memset(dst + y * dst_stride, dc_val, w);
          }
          predict_lbd(cfl_ref.ac_buf_q3, dst, dst_stride, alpha_q3);
          aom_subtract_block(h, w, src_diff, w, src, src_stride, dst,
                             dst_stride);
          av1_lowbd_fwd_txfm(src_diff, coeff, w, &txfm_param);
          const int64_t cfl_cost = aom_satd(coeff, n_coeffs);
          if (cfl_cost < best_cfl_cost) {
            best_cfl_cost = cfl_cost;
            ref_idx = CFL_INDEX_ZERO + alpha_q3;
          } else {
            break;
          }
        }
      }
      ASSERT_EQ(got_idx, ref_idx) << w << "x" << h << " mode=" << mode;
      if (got_flat) {
        ASSERT_EQ(got_idx, CFL_INDEX_ZERO) << w << "x" << h << " flat mode";
      }
    }
  }
}
#endif  // HAVE_AVX2 && !CONFIG_HIGHWAY
#endif  // CONFIG_AV1_ENCODER && !CONFIG_REALTIME_ONLY && !CONFIG_SHARED

}  // namespace
