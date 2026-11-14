/*
 * Copyright (c) 2019, Alliance for Open Media. All rights reserved.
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

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/arm/mem_neon.h"
#include "aom_dsp/arm/sum_neon.h"

static AOM_FORCE_INLINE void block_error_16_init_neon(const tran_low_t *coeff,
                                                      const tran_low_t *dqcoeff,
                                                      uint64x2_t *err_u64,
                                                      int64x2_t *ssz_s64) {
  const int16x8_t c0 = load_tran_low_to_s16q(coeff);
  const int16x8_t c1 = load_tran_low_to_s16q(coeff + 8);
  const int16x8_t d0 = load_tran_low_to_s16q(dqcoeff);
  const int16x8_t d1 = load_tran_low_to_s16q(dqcoeff + 8);

  const uint16x8_t diff0 = vreinterpretq_u16_s16(vabdq_s16(c0, d0));
  const uint16x8_t diff1 = vreinterpretq_u16_s16(vabdq_s16(c1, d1));

  uint32x4_t err = vmull_u16(vget_low_u16(diff0), vget_low_u16(diff0));
  err = vmlal_u16(err, vget_high_u16(diff0), vget_high_u16(diff0));
  err = vmlal_u16(err, vget_low_u16(diff1), vget_low_u16(diff1));
  err = vmlal_u16(err, vget_high_u16(diff1), vget_high_u16(diff1));
  *err_u64 = vpaddlq_u32(err);

  int32x4_t ssz0 = vmull_s16(vget_low_s16(c0), vget_low_s16(c0));
  int32x4_t ssz1 = vmull_s16(vget_low_s16(c1), vget_low_s16(c1));
  ssz0 = vmlal_s16(ssz0, vget_high_s16(c0), vget_high_s16(c0));
  ssz1 = vmlal_s16(ssz1, vget_high_s16(c1), vget_high_s16(c1));
  *ssz_s64 = vpadalq_s32(vpaddlq_s32(ssz0), ssz1);
}

static AOM_FORCE_INLINE void block_error_16_accum_neon(
    const tran_low_t *coeff, const tran_low_t *dqcoeff, uint64x2_t *err_u64,
    int64x2_t *ssz_s64) {
  const int16x8_t c0 = load_tran_low_to_s16q(coeff);
  const int16x8_t c1 = load_tran_low_to_s16q(coeff + 8);
  const int16x8_t d0 = load_tran_low_to_s16q(dqcoeff);
  const int16x8_t d1 = load_tran_low_to_s16q(dqcoeff + 8);

  const uint16x8_t diff0 = vreinterpretq_u16_s16(vabdq_s16(c0, d0));
  const uint16x8_t diff1 = vreinterpretq_u16_s16(vabdq_s16(c1, d1));

  uint32x4_t err = vmull_u16(vget_low_u16(diff0), vget_low_u16(diff0));
  err = vmlal_u16(err, vget_high_u16(diff0), vget_high_u16(diff0));
  err = vmlal_u16(err, vget_low_u16(diff1), vget_low_u16(diff1));
  err = vmlal_u16(err, vget_high_u16(diff1), vget_high_u16(diff1));
  *err_u64 = vpadalq_u32(*err_u64, err);

  int32x4_t ssz0 = vmull_s16(vget_low_s16(c0), vget_low_s16(c0));
  int32x4_t ssz1 = vmull_s16(vget_low_s16(c1), vget_low_s16(c1));
  ssz0 = vmlal_s16(ssz0, vget_high_s16(c0), vget_high_s16(c0));
  ssz1 = vmlal_s16(ssz1, vget_high_s16(c1), vget_high_s16(c1));
  *ssz_s64 = vpadalq_s32(*ssz_s64, ssz0);
  *ssz_s64 = vpadalq_s32(*ssz_s64, ssz1);
}

int64_t av1_block_error_neon(const tran_low_t *coeff, const tran_low_t *dqcoeff,
                             intptr_t block_size, int64_t *ssz) {
  assert(block_size == 16 || (block_size >= 32 && (block_size % 32) == 0));

  uint64x2_t err_u64_0;
  int64x2_t ssz_s64_0;
  block_error_16_init_neon(coeff, dqcoeff, &err_u64_0, &ssz_s64_0);

  if (block_size >= 32) {
    uint64x2_t err_u64_1;
    int64x2_t ssz_s64_1;
    block_error_16_init_neon(coeff + 16, dqcoeff + 16, &err_u64_1, &ssz_s64_1);
    for (block_size -= 32; block_size != 0; block_size -= 32) {
      coeff += 32;
      dqcoeff += 32;
      block_error_16_accum_neon(coeff, dqcoeff, &err_u64_0, &ssz_s64_0);
      block_error_16_accum_neon(coeff + 16, dqcoeff + 16, &err_u64_1,
                                &ssz_s64_1);
    }
    err_u64_0 = vaddq_u64(err_u64_0, err_u64_1);
    ssz_s64_0 = vaddq_s64(ssz_s64_0, ssz_s64_1);
  }

  *ssz = horizontal_add_s64x2(ssz_s64_0);
  return (int64_t)horizontal_add_u64x2(err_u64_0);
}

static AOM_FORCE_INLINE uint64x2_t
block_error_lp_16_init_neon(const int16_t *coeff, const int16_t *dqcoeff) {
  const int16x8_t c0 = vld1q_s16(coeff);
  const int16x8_t c1 = vld1q_s16(coeff + 8);
  const int16x8_t d0 = vld1q_s16(dqcoeff);
  const int16x8_t d1 = vld1q_s16(dqcoeff + 8);

  const uint16x8_t diff0 = vreinterpretq_u16_s16(vabdq_s16(c0, d0));
  const uint16x8_t diff1 = vreinterpretq_u16_s16(vabdq_s16(c1, d1));

  uint32x4_t err = vmull_u16(vget_low_u16(diff0), vget_low_u16(diff0));
  err = vmlal_u16(err, vget_high_u16(diff0), vget_high_u16(diff0));
  err = vmlal_u16(err, vget_low_u16(diff1), vget_low_u16(diff1));
  err = vmlal_u16(err, vget_high_u16(diff1), vget_high_u16(diff1));
  return vpaddlq_u32(err);
}

static AOM_FORCE_INLINE uint64x2_t block_error_lp_16_accum_neon(
    const int16_t *coeff, const int16_t *dqcoeff, uint64x2_t err_u64) {
  const int16x8_t c0 = vld1q_s16(coeff);
  const int16x8_t c1 = vld1q_s16(coeff + 8);
  const int16x8_t d0 = vld1q_s16(dqcoeff);
  const int16x8_t d1 = vld1q_s16(dqcoeff + 8);

  const uint16x8_t diff0 = vreinterpretq_u16_s16(vabdq_s16(c0, d0));
  const uint16x8_t diff1 = vreinterpretq_u16_s16(vabdq_s16(c1, d1));

  uint32x4_t err = vmull_u16(vget_low_u16(diff0), vget_low_u16(diff0));
  err = vmlal_u16(err, vget_high_u16(diff0), vget_high_u16(diff0));
  err = vmlal_u16(err, vget_low_u16(diff1), vget_low_u16(diff1));
  err = vmlal_u16(err, vget_high_u16(diff1), vget_high_u16(diff1));
  return vpadalq_u32(err_u64, err);
}

int64_t av1_block_error_lp_neon(const int16_t *coeff, const int16_t *dqcoeff,
                                intptr_t block_size) {
  assert(block_size == 16 || (block_size >= 32 && (block_size % 32) == 0));

  uint64x2_t err_u64_0 = block_error_lp_16_init_neon(coeff, dqcoeff);

  if (block_size >= 32) {
    uint64x2_t err_u64_1 =
        block_error_lp_16_init_neon(coeff + 16, dqcoeff + 16);
    for (block_size -= 32; block_size != 0; block_size -= 32) {
      coeff += 32;
      dqcoeff += 32;
      err_u64_0 = block_error_lp_16_accum_neon(coeff, dqcoeff, err_u64_0);
      err_u64_1 =
          block_error_lp_16_accum_neon(coeff + 16, dqcoeff + 16, err_u64_1);
    }
    err_u64_0 = vaddq_u64(err_u64_0, err_u64_1);
  }

  return (int64_t)horizontal_add_u64x2(err_u64_0);
}

static AOM_FORCE_INLINE int any_nz_s32(int32x4_t v) {
#if AOM_ARCH_AARCH64
  return vmaxvq_u32(vreinterpretq_u32_s32(v)) != 0;
#else
  const uint64x2_t u64 = vreinterpretq_u64_s32(v);
  return (vgetq_lane_u64(u64, 0) | vgetq_lane_u64(u64, 1)) != 0;
#endif
}

static AOM_FORCE_INLINE uint64x2_t sum_sq_qm_4_u64(int32x4_t v, int32x4_t wt) {
  const int32x4_t prod = vmulq_s32(v, wt);
  const uint64x2_t sq_lo =
      vreinterpretq_u64_s64(vmull_s32(vget_low_s32(prod), vget_low_s32(prod)));
  const uint64x2_t sq_hi = vreinterpretq_u64_s64(
      vmull_s32(vget_high_s32(prod), vget_high_s32(prod)));
  return vaddq_u64(vrshrq_n_u64(sq_lo, 2 * AOM_QM_BITS),
                   vrshrq_n_u64(sq_hi, 2 * AOM_QM_BITS));
}

int64_t av1_block_error_qm_neon(const tran_low_t *coeff,
                                const tran_low_t *dqcoeff, intptr_t block_size,
                                const qm_val_t *qmatrix, const int16_t *scan,
                                int64_t *ssz, int bd) {
  assert(block_size >= 16);
  assert((block_size % 16) == 0);
  assert(bd == 8 || bd == 10 || bd == 12);

  uint64x2_t sse0 = vdupq_n_u64(0);
  uint64x2_t sse1 = vdupq_n_u64(0);
  uint64x2_t ssz0 = vdupq_n_u64(0);
  uint64x2_t ssz1 = vdupq_n_u64(0);
  const int16_t *const scan_end = scan + block_size;

  do {
    const int32x4_t c0 = vld1q_s32(coeff);
    const int32x4_t c1 = vld1q_s32(coeff + 4);
    const int32x4_t d0 = vld1q_s32(dqcoeff);
    const int32x4_t d1 = vld1q_s32(dqcoeff + 4);
    const int32x4_t c_or = vorrq_s32(c0, c1);
    const int32x4_t d_or = vorrq_s32(d0, d1);
    if (any_nz_s32(vorrq_s32(c_or, d_or))) {
      const int32_t wt0_arr[4] = {
        qmatrix[scan[0]],
        qmatrix[scan[1]],
        qmatrix[scan[2]],
        qmatrix[scan[3]],
      };
      const int32_t wt1_arr[4] = {
        qmatrix[scan[4]],
        qmatrix[scan[5]],
        qmatrix[scan[6]],
        qmatrix[scan[7]],
      };
      const int32x4_t wt0 = vld1q_s32(wt0_arr);
      const int32x4_t wt1 = vld1q_s32(wt1_arr);
      const uint64x2_t sq0 = sum_sq_qm_4_u64(c0, wt0);
      const uint64x2_t sq1 = sum_sq_qm_4_u64(c1, wt1);
      ssz0 = vaddq_u64(ssz0, sq0);
      ssz1 = vaddq_u64(ssz1, sq1);

      if (!any_nz_s32(d_or)) {
        sse0 = vaddq_u64(sse0, sq0);
        sse1 = vaddq_u64(sse1, sq1);
      } else {
        sse0 = vaddq_u64(sse0, sum_sq_qm_4_u64(vsubq_s32(c0, d0), wt0));
        sse1 = vaddq_u64(sse1, sum_sq_qm_4_u64(vsubq_s32(c1, d1), wt1));
      }
    }
    coeff += 8;
    dqcoeff += 8;
    scan += 8;
  } while (scan != scan_end);

  int64_t sse = (int64_t)horizontal_add_u64x2(vaddq_u64(sse0, sse1));
  int64_t sqcoeff = (int64_t)horizontal_add_u64x2(vaddq_u64(ssz0, ssz1));
  if (bd > 8) {
    const int shift = 2 * (bd - 8);
    const int rounding = (1 << shift) >> 1;
    sse = (sse + rounding) >> shift;
    sqcoeff = (sqcoeff + rounding) >> shift;
  }
  *ssz = sqcoeff;
  return sse;
}
