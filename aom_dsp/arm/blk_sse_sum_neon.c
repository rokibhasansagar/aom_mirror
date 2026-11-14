/*
 * Copyright (c) 2023, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include <arm_neon.h>
#include <assert.h>

#include "config/aom_dsp_rtcd.h"
#include "config/aom_config.h"

#include "aom_dsp/arm/mem_neon.h"
#include "aom_dsp/arm/sum_neon.h"

static inline void get_blk_sse_sum_4xh_neon(const int16_t *data, int stride,
                                            int bh, int *x_sum,
                                            int64_t *x2_sum) {
  int i = bh;
  int32x4_t sum = vdupq_n_s32(0);
  int32x4_t sse[2] = { vdupq_n_s32(0), vdupq_n_s32(0) };

  do {
    const int16x8_t d = vcombine_s16(vld1_s16(data), vld1_s16(data + stride));
    const int16x4_t d_lo = vget_low_s16(d);
    const int16x4_t d_hi = vget_high_s16(d);

    sum = vpadalq_s16(sum, d);
    sse[0] = vmlal_s16(sse[0], d_lo, d_lo);
    sse[1] = vmlal_s16(sse[1], d_hi, d_hi);

    data += 2 * stride;
    i -= 2;
  } while (i != 0);

  int64x2_t sse_s64 = vpaddlq_s32(sse[0]);
  sse_s64 = vpadalq_s32(sse_s64, sse[1]);
  *x_sum = horizontal_add_s32x4(sum);
  *x2_sum = horizontal_add_s64x2(sse_s64);
}

static inline void get_blk_sse_sum_8xh_neon(const int16_t *data, int stride,
                                            int bh, int *x_sum,
                                            int64_t *x2_sum) {
  int i = bh;
  int32x4_t sum[2] = { vdupq_n_s32(0), vdupq_n_s32(0) };
  int32x4_t sse[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
                       vdupq_n_s32(0) };

  // Input is 12-bit wide, so we can add up to 127 squared elements in a signed
  // 32-bits element. Since we're accumulating into 4 int32x4_t vectors and the
  // maximum value for bh is 32, we don't have to worry about sse overflowing.
  if (i & 1) {
    const int16x8_t d = vld1q_s16(data);
    const int16x4_t d_lo = vget_low_s16(d);
    const int16x4_t d_hi = vget_high_s16(d);
    sum[0] = vpadalq_s16(sum[0], d);
    sse[0] = vmlal_s16(sse[0], d_lo, d_lo);
    sse[1] = vmlal_s16(sse[1], d_hi, d_hi);
    data += stride;
    i -= 1;
  }

  while (i >= 2) {
    const int16x8_t d0 = vld1q_s16(data);
    const int16x8_t d1 = vld1q_s16(data + stride);
    const int16x4_t d0_lo = vget_low_s16(d0);
    const int16x4_t d0_hi = vget_high_s16(d0);
    const int16x4_t d1_lo = vget_low_s16(d1);
    const int16x4_t d1_hi = vget_high_s16(d1);

    sum[0] = vpadalq_s16(sum[0], d0);
    sum[1] = vpadalq_s16(sum[1], d1);
    sse[0] = vmlal_s16(sse[0], d0_lo, d0_lo);
    sse[1] = vmlal_s16(sse[1], d0_hi, d0_hi);
    sse[2] = vmlal_s16(sse[2], d1_lo, d1_lo);
    sse[3] = vmlal_s16(sse[3], d1_hi, d1_hi);

    data += 2 * stride;
    i -= 2;
  }

  int64x2_t sse_s64 = vpaddlq_s32(sse[0]);
  sse_s64 = vpadalq_s32(sse_s64, sse[1]);
  sse_s64 = vpadalq_s32(sse_s64, sse[2]);
  sse_s64 = vpadalq_s32(sse_s64, sse[3]);
  *x_sum = horizontal_add_s32x4(vaddq_s32(sum[0], sum[1]));
  *x2_sum = horizontal_add_s64x2(sse_s64);
}

static inline void get_blk_sse_sum_large_neon(const int16_t *data, int stride,
                                              int bw, int bh, int *x_sum,
                                              int64_t *x2_sum) {
  int32x4_t sum[2] = { vdupq_n_s32(0), vdupq_n_s32(0) };
  int64x2_t sse = vdupq_n_s64(0);

  // Input is 12-bit wide, so we can add up to 127 squared elements in a signed
  // 32-bits element. Since we're accumulating into int32x4_t vectors that
  // means we can process up to (127*4)/bw rows before we need to widen to
  // 64 bits.
  const int i_limit = (127 * 4) / bw;
  int i_tmp = bh > i_limit ? i_limit : bh;

  int i = 0;
  do {
    int32x4_t sse_s32[2] = { vdupq_n_s32(0), vdupq_n_s32(0) };
    do {
      int j = bw;
      const int16_t *data_ptr = data;
      while (j >= 16) {
        const int16x8_t d0 = vld1q_s16(data_ptr);
        const int16x8_t d1 = vld1q_s16(data_ptr + 8);
        const int16x4_t d0_lo = vget_low_s16(d0);
        const int16x4_t d0_hi = vget_high_s16(d0);
        const int16x4_t d1_lo = vget_low_s16(d1);
        const int16x4_t d1_hi = vget_high_s16(d1);

        sum[0] = vpadalq_s16(sum[0], d0);
        sum[1] = vpadalq_s16(sum[1], d1);
        sse_s32[0] = vmlal_s16(sse_s32[0], d0_lo, d0_lo);
        sse_s32[1] = vmlal_s16(sse_s32[1], d0_hi, d0_hi);
        sse_s32[0] = vmlal_s16(sse_s32[0], d1_lo, d1_lo);
        sse_s32[1] = vmlal_s16(sse_s32[1], d1_hi, d1_hi);

        data_ptr += 16;
        j -= 16;
      }
      if (j >= 8) {
        const int16x8_t d = vld1q_s16(data_ptr);
        sum[0] = vpadalq_s16(sum[0], d);
        sse_s32[0] = vmlal_s16(sse_s32[0], vget_low_s16(d), vget_low_s16(d));
        sse_s32[1] = vmlal_s16(sse_s32[1], vget_high_s16(d), vget_high_s16(d));
      }

      data += stride;
      i++;
    } while (i < i_tmp && i < bh);

    sse = vpadalq_s32(sse, sse_s32[0]);
    sse = vpadalq_s32(sse, sse_s32[1]);
    i_tmp += i_limit;
  } while (i < bh);

  *x_sum = horizontal_add_s32x4(vaddq_s32(sum[0], sum[1]));
  *x2_sum = horizontal_add_s64x2(sse);
}

void aom_get_blk_sse_sum_neon(const int16_t *data, int stride, int bw, int bh,
                              int *x_sum, int64_t *x2_sum) {
  if (bw == 4) {
    get_blk_sse_sum_4xh_neon(data, stride, bh, x_sum, x2_sum);
  } else if (bw == 8) {
    get_blk_sse_sum_8xh_neon(data, stride, bh, x_sum, x2_sum);
  } else {
    assert(bw % 8 == 0);
    get_blk_sse_sum_large_neon(data, stride, bw, bh, x_sum, x2_sum);
  }
}
