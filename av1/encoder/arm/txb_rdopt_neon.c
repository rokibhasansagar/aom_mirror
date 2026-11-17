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

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#if AOM_ARCH_AARCH64 && !CONFIG_BIG_ENDIAN
#include <arm_neon.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#pragma intrinsic(_BitScanForward64)
#endif

#include "aom_dsp/aom_dsp_common.h"
#include "aom_ports/mem.h"
#include "av1/common/scan.h"
#include "av1/common/txb_common.h"
#include "av1/encoder/block.h"
#include "av1/encoder/cost.h"
#include "av1/encoder/txb_rdopt_utils.h"

static_assert(TX_PAD_HOR == 4, "");

// Packed tx_info layout shared between txb_neon_high_eob_meta and NEON helpers:
//   bits  0.. 7: TX_SIZE (tx_size)
//   bits  8..15: bhl
//   bits 16..23: TX_CLASS (tx_class)
//   bits 24..29: n_cols (1..32, active columns in scan order)
//   bit  30:     top_half_only (1 when rows 0..15 of bhl==5 are active)
#define TXB_INFO_TX_SIZE_MASK 0xFFU
#define TXB_INFO_BHL_SHIFT 8
#define TXB_INFO_BHL_MASK 0xFFU
#define TXB_INFO_TX_CLASS_SHIFT 16
#define TXB_INFO_TX_CLASS_MASK 0xFFU
#define TXB_INFO_N_COLS_SHIFT 24
#define TXB_INFO_N_COLS_MASK 0x3FU
#define TXB_INFO_TOP_HALF_SHIFT 30
#define TXB_INFO_TOP_HALF_MASK 0x1U

#define TXB_INFO_PACK(tx_size, bhl, tx_class, n_cols, top_half_only) \
  ((uint32_t)(tx_size) | ((uint32_t)(bhl) << TXB_INFO_BHL_SHIFT) |   \
   ((uint32_t)(tx_class) << TXB_INFO_TX_CLASS_SHIFT) |               \
   ((uint32_t)(n_cols) << TXB_INFO_N_COLS_SHIFT) |                   \
   ((uint32_t)(top_half_only) << TXB_INFO_TOP_HALF_SHIFT))

static TXB_INLINE TX_SIZE txb_info_tx_size(const uint32_t tx_info) {
  return (TX_SIZE)(tx_info & TXB_INFO_TX_SIZE_MASK);
}

static TXB_INLINE int txb_info_bhl(const uint32_t tx_info) {
  return (int)((tx_info >> TXB_INFO_BHL_SHIFT) & TXB_INFO_BHL_MASK);
}

static TXB_INLINE TX_CLASS txb_info_tx_class(const uint32_t tx_info) {
  return (TX_CLASS)((tx_info >> TXB_INFO_TX_CLASS_SHIFT) &
                    TXB_INFO_TX_CLASS_MASK);
}

static TXB_INLINE int txb_info_n_cols(const uint32_t tx_info) {
  return (int)((tx_info >> TXB_INFO_N_COLS_SHIFT) & TXB_INFO_N_COLS_MASK);
}

static TXB_INLINE int txb_info_top_half_only(const uint32_t tx_info) {
  return (int)((tx_info >> TXB_INFO_TOP_HALF_SHIFT) & TXB_INFO_TOP_HALF_MASK);
}

// Base 2D nz_map context offsets from av1_nz_map_ctx_offset[tx_size]
// (txb_common.h:243-253) and br_ctx bases (txb_common.h:159-168).
#define TXB_NEON_CTX_2D_NEAR 1
#define TXB_NEON_CTX_2D_MID 6
#define TXB_NEON_CTX_2D_RECT_LT 11
#define TXB_NEON_CTX_2D_RECT_GT 16
#define TXB_NEON_CTX_2D_FAR 21

#define TXB_NEON_BR_CTX_NEAR 7
#define TXB_NEON_BR_CTX_FAR 14

// vqtbl4q lookup tables pack 3 context groups x 5 count bins x 4 clipped
// levels = 60 bytes (stride 20 = 5 * 4 bytes per group); offsets are 0, 20, 40.
#define TXB_NEON_TBL_STRIDE 20
#define TXB_NEON_TBL_OFF1 TXB_NEON_TBL_STRIDE
#define TXB_NEON_TBL_OFF2 (2 * TXB_NEON_TBL_STRIDE)

static const DECLARE_ALIGNED(16, uint8_t, kTxbNeonDcMask[16]) = {
  0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
  0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
};

static const DECLARE_ALIGNED(16, uint8_t, kTxbNeonPo16_2d_eq[5][16]) = {
  { 0, 0, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2 },
  { 0, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2 },
  { TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2 },
  { TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2 },
  { TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2 },
};

static const DECLARE_ALIGNED(16, uint8_t, kTxbNeonPo16_2d_lt[3][16]) = {
  { 0, TXB_NEON_TBL_OFF1, 0, 0, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2 },
  { TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, 0, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2 },
  { TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2 },
};

static const DECLARE_ALIGNED(16, uint8_t, kTxbNeonPo16_2d_gt[5][16]) = {
  { TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
    TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
    TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
    TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
    TXB_NEON_TBL_OFF1 },
  { TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
    TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
    TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
    TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
    TXB_NEON_TBL_OFF1 },
  { 0, 0, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2 },
  { 0, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2 },
  { TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
    TXB_NEON_TBL_OFF2 },
};

static const DECLARE_ALIGNED(16, uint8_t, kTxbNeonPo4_2d_sq[16]) = {
  0,
  0,
  TXB_NEON_TBL_OFF1,
  TXB_NEON_TBL_OFF1,
  0,
  TXB_NEON_TBL_OFF1,
  TXB_NEON_TBL_OFF1,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF1,
  TXB_NEON_TBL_OFF1,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF1,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF2,
};

static const DECLARE_ALIGNED(16, uint8_t, kTxbNeonPo4Ver[16]) = {
  0, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
  0, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
  0, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
  0, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
};

static const DECLARE_ALIGNED(16, uint8_t, kTxbNeonPo4Hor0[16]) = {
  0,
  0,
  0,
  0,
  TXB_NEON_TBL_OFF1,
  TXB_NEON_TBL_OFF1,
  TXB_NEON_TBL_OFF1,
  TXB_NEON_TBL_OFF1,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF2,
  TXB_NEON_TBL_OFF2,
};

static TXB_INLINE void txb_neon_2d_ctx_offsets(const TX_SIZE tx_size,
                                               int *const off0, int *const off1,
                                               int *const off2) {
  const int real_w = tx_size_wide[tx_size];
  const int real_h = tx_size_high[tx_size];
  if (real_w == real_h) {
    *off0 = TXB_NEON_CTX_2D_NEAR;
    *off1 = TXB_NEON_CTX_2D_MID;
    *off2 = TXB_NEON_CTX_2D_FAR;
  } else if (real_w < real_h) {
    *off0 = TXB_NEON_CTX_2D_MID;
    *off1 = TXB_NEON_CTX_2D_RECT_LT;
    *off2 = TXB_NEON_CTX_2D_FAR;
  } else {
    *off0 = TXB_NEON_CTX_2D_MID;
    *off1 = TXB_NEON_CTX_2D_RECT_GT;
    *off2 = TXB_NEON_CTX_2D_FAR;
  }
}

static TXB_INLINE int txb_ctzll_u64(uint64_t mask) {
  assert(mask != 0);
#if defined(_MSC_VER) && !defined(__clang__)
  unsigned long index;
  _BitScanForward64(&index, mask);
  return (int)index;
#else
  return __builtin_ctzll(mask);
#endif
}

static TXB_INLINE uint8x16_t txb_neon_vshr1_u8x16_2d(const uint8x16_t v) {
  return vreinterpretq_u8_u64(vshrq_n_u64(vreinterpretq_u64_u8(v), 8));
}

static TXB_INLINE uint8x16_t txb_neon_vshr1_u8x16_4x4(const uint8x16_t v) {
  return vreinterpretq_u8_u32(vshrq_n_u32(vreinterpretq_u32_u8(v), 8));
}

static TXB_INLINE uint64_t txb_neon_lookup16_mask(
    const uint8x16_t min_lvl, const uint8x16_t count, const uint8x16_t po_x4,
    const uint8x16_t active_mask, const uint8x16_t v3,
    const uint8x16x4_t *const tbl_lo, const uint8x16x4_t *const tbl_hi,
    uint8x16_t *const lo_out, uint8x16_t *const hi_out) {
  const uint8x16_t base_idx = vaddq_u8(min_lvl, po_x4);
  uint8x16_t idx = vaddq_u8(vshlq_n_u8(count, 2), base_idx);
  idx = vornq_u8(idx, active_mask);

  *lo_out = vqtbl4q_u8(*tbl_lo, idx);
  *hi_out = vqtbl4q_u8(*tbl_hi, idx);

  const uint8x16_t gt2 = vandq_u8(vceqq_u8(min_lvl, v3), active_mask);
  const uint8x8_t nib = vshrn_n_u16(vreinterpretq_u16_u8(gt2), 4);
  // Keep only bit 3 per 4-bit lane so callers can iterate with mask &= mask - 1
  // and still extract lane index via txb_ctzll_u64(mask) >> 2.
  return vget_lane_u64(vreinterpret_u64_u8(nib), 0) & 0x8888888888888888ULL;
}

static TXB_INLINE uint64_t txb_neon_lookup16_raw(
    const uint8x16_t min_lvl, const uint8x16_t count, const uint8x16_t po_x4,
    const int16_t *const TXB_RESTRICT iscan, const int16x8_t v_eob_m1,
    const uint8x16_t dc_mask, const uint8x16_t v3,
    const uint8x16x4_t *const tbl_lo, const uint8x16x4_t *const tbl_hi,
    const int pos, uint8x16_t *const lo_out, uint8x16_t *const hi_out) {
  const int16x8_t is0 = vld1q_s16(&iscan[pos]);
  const int16x8_t is1 = vld1q_s16(&iscan[pos + 8]);
  const uint16x8_t m0 = vcgtq_s16(v_eob_m1, is0);
  const uint16x8_t m1 = vcgtq_s16(v_eob_m1, is1);
  const uint8x16_t active_mask = vandq_u8(
      vuzp1q_u8(vreinterpretq_u8_u16(m0), vreinterpretq_u8_u16(m1)), dc_mask);
  return txb_neon_lookup16_mask(min_lvl, count, po_x4, active_mask, v3, tbl_lo,
                                tbl_hi, lo_out, hi_out);
}

static TXB_INLINE uint64_t txb_neon_lookup16(
    const uint8x16_t min_lvl, const uint8x16_t count, const uint8x16_t po_x4,
    const int16_t *const TXB_RESTRICT iscan, const int16x8_t v_eob_m1,
    const uint8x16_t dc_mask, const uint8x16_t v3,
    const uint8x16x4_t *const tbl_lo, const uint8x16x4_t *const tbl_hi,
    const int pos, uint16x8_t *const acc_lo, uint16x8_t *const acc_hi) {
  uint8x16_t lo, hi;
  const uint64_t mask =
      txb_neon_lookup16_raw(min_lvl, count, po_x4, iscan, v_eob_m1, dc_mask, v3,
                            tbl_lo, tbl_hi, pos, &lo, &hi);
  *acc_lo = vpadalq_u8(*acc_lo, lo);
  *acc_hi = vpadalq_u8(*acc_hi, hi);
  return mask;
}

static TXB_INLINE uint64_t txb_neon_lookup16_ac(
    const uint8x16_t min_lvl, const uint8x16_t count, const uint8x16_t po_x4,
    const int16_t *const TXB_RESTRICT iscan, const int16x8_t v_eob_m1,
    const uint8x16_t v3, const uint8x16x4_t *const tbl_lo,
    const uint8x16x4_t *const tbl_hi, const int pos, uint16x8_t *const acc_lo,
    uint16x8_t *const acc_hi) {
  const int16x8_t is0 = vld1q_s16(&iscan[pos]);
  const int16x8_t is1 = vld1q_s16(&iscan[pos + 8]);
  const uint16x8_t m0 = vcgtq_s16(v_eob_m1, is0);
  const uint16x8_t m1 = vcgtq_s16(v_eob_m1, is1);
  const uint8x16_t active_mask =
      vuzp1q_u8(vreinterpretq_u8_u16(m0), vreinterpretq_u8_u16(m1));
  uint8x16_t lo, hi;
  const uint64_t mask = txb_neon_lookup16_mask(
      min_lvl, count, po_x4, active_mask, v3, tbl_lo, tbl_hi, &lo, &hi);
  *acc_lo = vpadalq_u8(*acc_lo, lo);
  *acc_hi = vpadalq_u8(*acc_hi, hi);
  return mask;
}

static TXB_INLINE int txb_neon_add_br16(
    uint64_t mask, const int pos, const tran_low_t *const TXB_RESTRICT qcoeff,
    const uint8_t *const TXB_RESTRICT levels, const int bhl,
    const TX_CLASS tx_class,
    const int (*const lps_cost)[COEFF_BASE_RANGE + 1 + COEFF_BASE_RANGE + 1],
    const int allow_br7) {
  const int stride = (1 << bhl) + TX_PAD_HOR;
  const int row_mask = (1 << bhl) - 1;
  int br_cost = 0;
  do {
    const int lane = txb_ctzll_u64(mask) >> 2;
    const int p = pos + lane;
    const int col = p >> bhl;
    const int row = p & row_mask;
    const uint8_t *const lv = levels + col * stride + row;
    const int lv0 = lv[0];
    int mag, br_base;
    if (tx_class == TX_CLASS_2D) {
      mag = lv[1] + lv[stride] + lv[stride + 1];
      br_base = (allow_br7 && ((row | col) < 2)) ? TXB_NEON_BR_CTX_NEAR
                                                 : TXB_NEON_BR_CTX_FAR;
    } else if (tx_class == TX_CLASS_VERT) {
      mag = lv[1] + lv[2] + lv[stride];
      br_base = (row == 0) ? TXB_NEON_BR_CTX_NEAR : TXB_NEON_BR_CTX_FAR;
    } else {
      assert(tx_class == TX_CLASS_HORIZ);
      mag = lv[1] + lv[stride] + lv[2 * stride];
      br_base = (col == 0) ? TXB_NEON_BR_CTX_NEAR : TXB_NEON_BR_CTX_FAR;
    }
    const int br_ctx = AOMMIN((mag + 1) >> 1, 6) + br_base;
    if (lv0 < 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE) {
      br_cost += lps_cost[br_ctx][lv0 - 1 - NUM_BASE_LEVELS];
    } else {
      const int level = abs(qcoeff[p]);
      br_cost += get_br_cost(level, lps_cost[br_ctx]);
    }
    mask &= mask - 1;
  } while (mask != 0);
  return br_cost;
}

static TXB_INLINE int txb_neon_active_cols(const TX_CLASS tx_class,
                                           const int bhl, const int width,
                                           const int height,
                                           const int active_eob,
                                           int *const top_half_only) {
  assert(bhl >= 2 && bhl <= 5);
  *top_half_only = 0;
  if (tx_class == TX_CLASS_HORIZ) {
    assert(bhl <= 4);
    // H_DCT/H_ADST/H_FLIPADST use mcol_scan (column-major).
    const int n_cols = ((active_eob - 1) >> bhl) + 1;
    return AOMMIN(n_cols, width);
  }
  if (tx_class == TX_CLASS_VERT) {
    assert(bhl <= 4);
    // V_DCT/V_ADST/V_FLIPADST use mrow_scan (row-major).
    return width;
  }
  const int tri_full = (height * (height + 1)) >> 1;
  if (active_eob <= tri_full) {
    static const uint16_t kTri[32] = {
      1,   3,   6,   10,  15,  21,  28,  36,  45,  55,  66,
      78,  91,  105, 120, 136, 153, 171, 190, 210, 231, 253,
      276, 300, 325, 351, 378, 406, 435, 465, 496, 528,
    };
    int d = (active_eob > kTri[15]) ? 16 : 0;
    if (active_eob > kTri[d + 7]) d += 8;
    if (active_eob > kTri[d + 3]) d += 4;
    if (active_eob > kTri[d + 1]) d += 2;
    if (active_eob > kTri[d]) d += 1;
    if (bhl == 5) {
      const int tri_half =
          (width >= 16) ? 136
                        : (((width * (width + 1)) >> 1) + (16 - width) * width);
      if (active_eob <= tri_half) *top_half_only = 1;
    }
    return AOMMIN(d + 1, width);
  }
  if (width > height) {
    const int extra = active_eob - tri_full;
    const int d = height + ((extra - 1) >> bhl);
    return AOMMIN(d + 1, width);
  }
  return width;
}

static TXB_INLINE int txb_neon_active_chunks(
    const TX_CLASS tx_class, const int bhl, const int width, const int height,
    const int active_eob, int *const n_cols_out, int *const top_half_only_out) {
  int top_half_only = 0;
  const int n_cols = txb_neon_active_cols(tx_class, bhl, width, height,
                                          active_eob, &top_half_only);
  *n_cols_out = n_cols;
  *top_half_only_out = top_half_only;
  if (bhl == 5) return top_half_only ? n_cols : (n_cols << 1);
  if (bhl == 4) return n_cols;
  if (bhl == 3) return (n_cols + 1) >> 1;
  return (n_cols + 3) >> 2;
}

// Empirical cut-overs (min_eob, min AC coeffs per 16-coeff NEON chunk) gating
// when NEON vqtbl costing beats scalar arithmetic costing for eob > 15.
static TXB_INLINE int txb_neon_high_eob_meta(const TX_SIZE tx_size,
                                             const int bhl,
                                             const TX_CLASS tx_class,
                                             const int width, const int eob,
                                             uint32_t *const meta_out) {
  const int height = 1 << bhl;
  int min_eob, mult;
  if (tx_class == TX_CLASS_2D) {
    if (bhl <= 2) {
      min_eob = 16;
      mult = 4;
    } else if (bhl == 3) {
      min_eob = (tx_size == TX_8X8) ? 35 : 28;
      mult = 4;
    } else if (bhl == 4) {
      min_eob = 36;
      mult = 4;
    } else {
      min_eob = 24;
      mult = 3;
    }
  } else {
    // 1D transform types are valid only up to 16x16; return 0 on 32-pt sizes.
    if (bhl > 4 || width > 16) return 0;
    if (tx_class == TX_CLASS_HORIZ) {
      min_eob = (tx_size == TX_8X8) ? 20 : 16;
      mult = (tx_size == TX_8X8) ? 2 : 4;
    } else {
      min_eob = (bhl <= 3) ? 24 : 48;
      mult = 3;
    }
  }
  if (eob < min_eob) return 0;
  int n_cols, top_half_only;
  const int n_chunks = txb_neon_active_chunks(tx_class, bhl, width, height,
                                              eob - 1, &n_cols, &top_half_only);
  if (eob - 1 < mult * n_chunks) return 0;
  *meta_out = TXB_INFO_PACK(tx_size, bhl, tx_class, n_cols, top_half_only);
  return 1;
}

static TXB_INLINE int txb_neon_build_tbl(const int (*const base_cost)[8],
                                         const int off0, const int off1,
                                         const int off2, const int cost,
                                         uint8x16x4_t *const tbl_lo,
                                         uint8x16x4_t *const tbl_hi) {
  const int (*const p0)[8] = &base_cost[off0];
  const int (*const p1)[8] = &base_cost[off1];
  const int (*const p2)[8] = &base_cost[off2];
  static const DECLARE_ALIGNED(16, int32_t,
                               kLitAdd[4]) = { 0, 1 << AV1_PROB_COST_SHIFT,
                                               1 << AV1_PROB_COST_SHIFT,
                                               1 << AV1_PROB_COST_SHIFT };
  const int32x4_t v_lit = vld1q_s32(kLitAdd);

  const uint32x4_t r0 =
      vreinterpretq_u32_s32(vaddq_s32(vld1q_s32(p0[0]), v_lit));
  const uint32x4_t r1 =
      vreinterpretq_u32_s32(vaddq_s32(vld1q_s32(p0[1]), v_lit));
  const uint32x4_t r2 =
      vreinterpretq_u32_s32(vaddq_s32(vld1q_s32(p0[2]), v_lit));
  const uint32x4_t r3 =
      vreinterpretq_u32_s32(vaddq_s32(vld1q_s32(p0[3]), v_lit));
  const uint32x4_t r4 =
      vreinterpretq_u32_s32(vaddq_s32(vld1q_s32(p0[4]), v_lit));
  const uint32x4_t r5 =
      vreinterpretq_u32_s32(vaddq_s32(vld1q_s32(p1[0]), v_lit));
  const uint32x4_t r6 =
      vreinterpretq_u32_s32(vaddq_s32(vld1q_s32(p1[1]), v_lit));
  const uint32x4_t r7 =
      vreinterpretq_u32_s32(vaddq_s32(vld1q_s32(p1[2]), v_lit));
  const uint32x4_t r8 =
      vreinterpretq_u32_s32(vaddq_s32(vld1q_s32(p1[3]), v_lit));
  const uint32x4_t r9 =
      vreinterpretq_u32_s32(vaddq_s32(vld1q_s32(p1[4]), v_lit));
  const uint32x4_t r10 =
      vreinterpretq_u32_s32(vaddq_s32(vld1q_s32(p2[0]), v_lit));
  const uint32x4_t r11 =
      vreinterpretq_u32_s32(vaddq_s32(vld1q_s32(p2[1]), v_lit));
  const uint32x4_t r12 =
      vreinterpretq_u32_s32(vaddq_s32(vld1q_s32(p2[2]), v_lit));
  const uint32x4_t r13 =
      vreinterpretq_u32_s32(vaddq_s32(vld1q_s32(p2[3]), v_lit));
  const uint32x4_t r14 =
      vreinterpretq_u32_s32(vaddq_s32(vld1q_s32(p2[4]), v_lit));
  const uint32x4_t r15 = vdupq_n_u32(0);

  const uint32x4_t b0 = vorrq_u32(vorrq_u32(r0, r1), vorrq_u32(r2, r3));
  const uint32x4_t b1 = vorrq_u32(vorrq_u32(r4, r5), vorrq_u32(r6, r7));
  const uint32x4_t b2 = vorrq_u32(vorrq_u32(r8, r9), vorrq_u32(r10, r11));
  const uint32x4_t b3 = vorrq_u32(vorrq_u32(r12, r13), r14);
  const uint32x4_t bor = vorrq_u32(vorrq_u32(b0, b1), vorrq_u32(b2, b3));
  // Return -1 as a fallback sentinel so callers use scalar/direct costing if
  // any entry overflows uint16 or incoming cost is negative (callers check >=
  // 0).
  if (vmaxvq_u32(vshrq_n_u32(bor, 16)) != 0 || cost < 0) return -1;

  const uint16x8_t q01 =
      vuzp1q_u16(vreinterpretq_u16_u32(r0), vreinterpretq_u16_u32(r1));
  const uint16x8_t q23 =
      vuzp1q_u16(vreinterpretq_u16_u32(r2), vreinterpretq_u16_u32(r3));
  tbl_lo->val[0] =
      vuzp1q_u8(vreinterpretq_u8_u16(q01), vreinterpretq_u8_u16(q23));
  tbl_hi->val[0] =
      vuzp2q_u8(vreinterpretq_u8_u16(q01), vreinterpretq_u8_u16(q23));

  const uint16x8_t q45 =
      vuzp1q_u16(vreinterpretq_u16_u32(r4), vreinterpretq_u16_u32(r5));
  const uint16x8_t q67 =
      vuzp1q_u16(vreinterpretq_u16_u32(r6), vreinterpretq_u16_u32(r7));
  tbl_lo->val[1] =
      vuzp1q_u8(vreinterpretq_u8_u16(q45), vreinterpretq_u8_u16(q67));
  tbl_hi->val[1] =
      vuzp2q_u8(vreinterpretq_u8_u16(q45), vreinterpretq_u8_u16(q67));

  const uint16x8_t q89 =
      vuzp1q_u16(vreinterpretq_u16_u32(r8), vreinterpretq_u16_u32(r9));
  const uint16x8_t qab =
      vuzp1q_u16(vreinterpretq_u16_u32(r10), vreinterpretq_u16_u32(r11));
  tbl_lo->val[2] =
      vuzp1q_u8(vreinterpretq_u8_u16(q89), vreinterpretq_u8_u16(qab));
  tbl_hi->val[2] =
      vuzp2q_u8(vreinterpretq_u8_u16(q89), vreinterpretq_u8_u16(qab));

  const uint16x8_t qcd =
      vuzp1q_u16(vreinterpretq_u16_u32(r12), vreinterpretq_u16_u32(r13));
  const uint16x8_t qef =
      vuzp1q_u16(vreinterpretq_u16_u32(r14), vreinterpretq_u16_u32(r15));
  tbl_lo->val[3] =
      vuzp1q_u8(vreinterpretq_u8_u16(qcd), vreinterpretq_u8_u16(qef));
  tbl_hi->val[3] =
      vuzp2q_u8(vreinterpretq_u8_u16(qcd), vreinterpretq_u8_u16(qef));
  return 0;
}

// Outlined to keep register pressure low in cost_coeffs_txb_high_eob_neon.
static AOM_NOINLINE int cost_coeffs_txb_high_eob_neon_1d(
    const tran_low_t *const TXB_RESTRICT qcoeff,
    const SCAN_ORDER *const TXB_RESTRICT scan_order, const int eob,
    const uint8_t *const TXB_RESTRICT levels, const uint32_t tx_info,
    const int dc_sign_ctx, const LV_MAP_COEFF_COST *const coeff_costs,
    int cost) {
  const int bhl = txb_info_bhl(tx_info);
  const TX_CLASS tx_class = txb_info_tx_class(tx_info);
  const int n_cols = txb_info_n_cols(tx_info);
  // 1D tx types exist only up to 16x16 (av1_ext_tx_set_lookup, blockd.h).
  assert(tx_class != TX_CLASS_2D);
  assert(bhl >= 2 && bhl <= 4);
  assert(n_cols >= 1 && n_cols <= 16);
  const int16_t *const TXB_RESTRICT iscan = scan_order->iscan;

  const int (*const lps_cost)[COEFF_BASE_RANGE + 1 + COEFF_BASE_RANGE + 1] =
      coeff_costs->lps_cost;
  const int (*const base_cost)[8] = coeff_costs->base_cost;

  uint8x16x4_t tbl_lo, tbl_hi;
  if (txb_neon_build_tbl(base_cost, NZ_MAP_CTX_0, NZ_MAP_CTX_5, NZ_MAP_CTX_10,
                         cost, &tbl_lo, &tbl_hi) < 0) {
    return -1;
  }

  const uint8x16_t v3 = vdupq_n_u8(3);
  const uint8x16_t v4 = vdupq_n_u8(4);
  const uint8x16_t zeros = vdupq_n_u8(0);
  const int16x8_t v_eob_m1 = vdupq_n_s16((int16_t)(eob - 1));
  uint16x8_t acc_lo, acc_hi;

  const int total = n_cols << bhl;
  assert(total > 0);
  const uint8_t *lv = levels;

  if (tx_class == TX_CLASS_VERT) {
    assert(total >= 32 && (total & 15) == 0);
    const uint8x16_t dc_mask = vld1q_u8(kTxbNeonDcMask);
    switch (bhl) {
      case 4: {
        static const DECLARE_ALIGNED(16, uint8_t, kPo16Ver[16]) = {
          0,
          TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
        };
        const uint8x16_t po = vld1q_u8(kPo16Ver);
        uint8x16_t v_c0 = vminq_u8(vld1q_u8(lv), v3);
        {
          const uint8x16_t v_c1 = vminq_u8(vld1q_u8(lv + 20), v3);
          const uint8x16_t s12 =
              vaddq_u8(vextq_u8(v_c0, zeros, 1), vextq_u8(v_c0, zeros, 2));
          const uint8x16_t s34 = vextq_u8(s12, zeros, 2);
          const uint8x16_t sum = vaddq_u8(v_c1, vaddq_u8(s12, s34));
          const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
          uint8x16_t seed_lo, seed_hi;
          const uint64_t m =
              txb_neon_lookup16_raw(v_c0, cnt, po, iscan, v_eob_m1, dc_mask, v3,
                                    &tbl_lo, &tbl_hi, 0, &seed_lo, &seed_hi);
          acc_lo = vpaddlq_u8(seed_lo);
          acc_hi = vpaddlq_u8(seed_hi);
          if (m != 0) {
            cost += txb_neon_add_br16(m, 0, qcoeff, levels, bhl, TX_CLASS_VERT,
                                      lps_cost, 0);
          }
          v_c0 = v_c1;
          lv += 20;
        }
        int pos = 16;
        do {
          const uint8x16_t v_c1 = vminq_u8(vld1q_u8(lv + 20), v3);
          const uint8x16_t s12 =
              vaddq_u8(vextq_u8(v_c0, zeros, 1), vextq_u8(v_c0, zeros, 2));
          const uint8x16_t s34 = vextq_u8(s12, zeros, 2);
          const uint8x16_t sum = vaddq_u8(v_c1, vaddq_u8(s12, s34));
          const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
          const uint64_t m =
              txb_neon_lookup16_ac(v_c0, cnt, po, iscan, v_eob_m1, v3, &tbl_lo,
                                   &tbl_hi, pos, &acc_lo, &acc_hi);
          if (m != 0) {
            cost += txb_neon_add_br16(m, pos, qcoeff, levels, bhl,
                                      TX_CLASS_VERT, lps_cost, 0);
          }
          v_c0 = v_c1;
          lv += 20;
          pos += 16;
        } while (pos != total);
        break;
      }
      case 3: {
        static const DECLARE_ALIGNED(16, uint8_t, kPo8Ver[16]) = {
          0,
          TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          0,
          TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2,
        };
        const uint8x16_t po = vld1q_u8(kPo8Ver);
        uint8x16_t v01 =
            vminq_u8(vcombine_u8(vld1_u8(lv), vld1_u8(lv + 12)), v3);
        {
          const uint8x16_t v23 =
              vminq_u8(vcombine_u8(vld1_u8(lv + 24), vld1_u8(lv + 36)), v3);
          const uint8x16_t v12 = vextq_u8(v01, v23, 8);
          const uint8x16_t r1 = txb_neon_vshr1_u8x16_2d(v01);
          const uint8x16_t r2 = txb_neon_vshr1_u8x16_2d(r1);
          const uint8x16_t s12 = vaddq_u8(r1, r2);
          const uint8x16_t s34 =
              vreinterpretq_u8_u64(vshrq_n_u64(vreinterpretq_u64_u8(s12), 16));
          const uint8x16_t sum = vaddq_u8(v12, vaddq_u8(s12, s34));
          const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
          uint8x16_t seed_lo, seed_hi;
          const uint64_t m =
              txb_neon_lookup16_raw(v01, cnt, po, iscan, v_eob_m1, dc_mask, v3,
                                    &tbl_lo, &tbl_hi, 0, &seed_lo, &seed_hi);
          acc_lo = vpaddlq_u8(seed_lo);
          acc_hi = vpaddlq_u8(seed_hi);
          if (m != 0) {
            cost += txb_neon_add_br16(m, 0, qcoeff, levels, bhl, TX_CLASS_VERT,
                                      lps_cost, 0);
          }
          v01 = v23;
          lv += 24;
        }
        int pos = 16;
        do {
          const uint8x16_t v23 =
              vminq_u8(vcombine_u8(vld1_u8(lv + 24), vld1_u8(lv + 36)), v3);
          const uint8x16_t v12 = vextq_u8(v01, v23, 8);
          const uint8x16_t r1 = txb_neon_vshr1_u8x16_2d(v01);
          const uint8x16_t r2 = txb_neon_vshr1_u8x16_2d(r1);
          const uint8x16_t s12 = vaddq_u8(r1, r2);
          const uint8x16_t s34 =
              vreinterpretq_u8_u64(vshrq_n_u64(vreinterpretq_u64_u8(s12), 16));
          const uint8x16_t sum = vaddq_u8(v12, vaddq_u8(s12, s34));
          const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
          const uint64_t m =
              txb_neon_lookup16_ac(v01, cnt, po, iscan, v_eob_m1, v3, &tbl_lo,
                                   &tbl_hi, pos, &acc_lo, &acc_hi);
          if (m != 0) {
            cost += txb_neon_add_br16(m, pos, qcoeff, levels, bhl,
                                      TX_CLASS_VERT, lps_cost, 0);
          }
          v01 = v23;
          lv += 24;
          pos += 16;
        } while (pos != total);
        break;
      }
      default: {
        assert(bhl == 2);
        const uint8x16_t po = vld1q_u8(kTxbNeonPo4Ver);
        uint8x16_t v01 = vminq_u8(vreinterpretq_u8_u32(vuzp1q_u32(
                                      vreinterpretq_u32_u8(vld1q_u8(lv)),
                                      vreinterpretq_u32_u8(vld1q_u8(lv + 16)))),
                                  v3);
        {
          const uint8x16_t v23 =
              vminq_u8(vreinterpretq_u8_u32(
                           vuzp1q_u32(vreinterpretq_u32_u8(vld1q_u8(lv + 32)),
                                      vreinterpretq_u32_u8(vld1q_u8(lv + 48)))),
                       v3);
          const uint8x16_t c1 = vreinterpretq_u8_u32(vextq_u32(
              vreinterpretq_u32_u8(v01), vreinterpretq_u32_u8(v23), 1));
          const uint8x16_t r1 = txb_neon_vshr1_u8x16_4x4(v01);
          const uint8x16_t r2 = txb_neon_vshr1_u8x16_4x4(r1);
          const uint8x16_t r3 = txb_neon_vshr1_u8x16_4x4(r2);
          const uint8x16_t sum = vaddq_u8(vaddq_u8(r1, r2), vaddq_u8(r3, c1));
          const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
          uint8x16_t seed_lo, seed_hi;
          const uint64_t m =
              txb_neon_lookup16_raw(v01, cnt, po, iscan, v_eob_m1, dc_mask, v3,
                                    &tbl_lo, &tbl_hi, 0, &seed_lo, &seed_hi);
          acc_lo = vpaddlq_u8(seed_lo);
          acc_hi = vpaddlq_u8(seed_hi);
          if (m != 0) {
            cost += txb_neon_add_br16(m, 0, qcoeff, levels, bhl, TX_CLASS_VERT,
                                      lps_cost, 0);
          }
          v01 = v23;
          lv += 32;
        }
        int pos = 16;
        do {
          const uint8x16_t v23 =
              vminq_u8(vreinterpretq_u8_u32(
                           vuzp1q_u32(vreinterpretq_u32_u8(vld1q_u8(lv + 32)),
                                      vreinterpretq_u32_u8(vld1q_u8(lv + 48)))),
                       v3);
          const uint8x16_t c1 = vreinterpretq_u8_u32(vextq_u32(
              vreinterpretq_u32_u8(v01), vreinterpretq_u32_u8(v23), 1));
          const uint8x16_t r1 = txb_neon_vshr1_u8x16_4x4(v01);
          const uint8x16_t r2 = txb_neon_vshr1_u8x16_4x4(r1);
          const uint8x16_t r3 = txb_neon_vshr1_u8x16_4x4(r2);
          const uint8x16_t sum = vaddq_u8(vaddq_u8(r1, r2), vaddq_u8(r3, c1));
          const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
          const uint64_t m =
              txb_neon_lookup16_ac(v01, cnt, po, iscan, v_eob_m1, v3, &tbl_lo,
                                   &tbl_hi, pos, &acc_lo, &acc_hi);
          if (m != 0) {
            cost += txb_neon_add_br16(m, pos, qcoeff, levels, bhl,
                                      TX_CLASS_VERT, lps_cost, 0);
          }
          v01 = v23;
          lv += 32;
          pos += 16;
        } while (pos != total);
        break;
      }
    }
  } else {
    assert(tx_class == TX_CLASS_HORIZ);
    const uint8x16_t v_ff = vdupq_n_u8(0xFF);
    uint8x16_t dc_mask = vld1q_u8(kTxbNeonDcMask);
    acc_lo = vdupq_n_u16(0);
    acc_hi = vdupq_n_u16(0);
    switch (bhl) {
      case 4: {
        uint8x16_t po = zeros;
        uint8x16_t po_next = vdupq_n_u8(TXB_NEON_TBL_OFF1);
        const uint8x16_t po_40 = vdupq_n_u8(TXB_NEON_TBL_OFF2);
        uint8x16_t v_c0 = vminq_u8(vld1q_u8(lv), v3);
        uint8x16_t v_c1 = vminq_u8(vld1q_u8(lv + 20), v3);
        uint8x16_t v_c2 = vminq_u8(vld1q_u8(lv + 40), v3);
        uint8x16_t v_c3 = vminq_u8(vld1q_u8(lv + 60), v3);
        int pos = 0;
        do {
          const uint8x16_t v_c4 = vminq_u8(vld1q_u8(lv + 80), v3);
          const uint8x16_t sum =
              vaddq_u8(vextq_u8(v_c0, zeros, 1),
                       vaddq_u8(vaddq_u8(v_c1, v_c2), vaddq_u8(v_c3, v_c4)));
          const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
          const uint64_t m =
              txb_neon_lookup16(v_c0, cnt, po, iscan, v_eob_m1, dc_mask, v3,
                                &tbl_lo, &tbl_hi, pos, &acc_lo, &acc_hi);
          dc_mask = v_ff;
          if (m != 0) {
            cost += txb_neon_add_br16(m, pos, qcoeff, levels, bhl,
                                      TX_CLASS_HORIZ, lps_cost, 0);
          }
          v_c0 = v_c1;
          v_c1 = v_c2;
          v_c2 = v_c3;
          v_c3 = v_c4;
          po = po_next;
          po_next = po_40;
          lv += 20;
          pos += 16;
        } while (pos != total);
        break;
      }
      case 3: {
        static const DECLARE_ALIGNED(16, uint8_t, kPo8Hor0[16]) = {
          0,
          0,
          0,
          0,
          0,
          0,
          0,
          0,
          TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1,
        };
        uint8x16_t po = vld1q_u8(kPo8Hor0);
        const uint8x16_t po_40 = vdupq_n_u8(TXB_NEON_TBL_OFF2);
        uint8x16_t v01 =
            vminq_u8(vcombine_u8(vld1_u8(lv), vld1_u8(lv + 12)), v3);
        uint8x16_t v23 =
            vminq_u8(vcombine_u8(vld1_u8(lv + 24), vld1_u8(lv + 36)), v3);
        int pos = 0;
        do {
          const uint8x16_t v45 =
              vminq_u8(vcombine_u8(vld1_u8(lv + 48), vld1_u8(lv + 60)), v3);
          const uint8x16_t c1 = vextq_u8(v01, v23, 8);
          const uint8x16_t c3 = vextq_u8(v23, v45, 8);
          const uint8x16_t r1 = txb_neon_vshr1_u8x16_2d(v01);
          const uint8x16_t sum =
              vaddq_u8(r1, vaddq_u8(vaddq_u8(c1, v23), vaddq_u8(c3, v45)));
          const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
          const uint64_t m =
              txb_neon_lookup16(v01, cnt, po, iscan, v_eob_m1, dc_mask, v3,
                                &tbl_lo, &tbl_hi, pos, &acc_lo, &acc_hi);
          dc_mask = v_ff;
          if (m != 0) {
            cost += txb_neon_add_br16(m, pos, qcoeff, levels, bhl,
                                      TX_CLASS_HORIZ, lps_cost, 0);
          }
          v01 = v23;
          v23 = v45;
          po = po_40;
          lv += 24;
          pos += 16;
        } while (pos < total);
        break;
      }
      default: {
        assert(bhl == 2);
        uint8x16_t po = vld1q_u8(kTxbNeonPo4Hor0);
        const uint8x16_t po_40 = vdupq_n_u8(TXB_NEON_TBL_OFF2);
        uint8x16_t v01 = vminq_u8(vreinterpretq_u8_u32(vuzp1q_u32(
                                      vreinterpretq_u32_u8(vld1q_u8(lv)),
                                      vreinterpretq_u32_u8(vld1q_u8(lv + 16)))),
                                  v3);
        int pos = 0;
        do {
          const uint8x16_t v23 =
              vminq_u8(vreinterpretq_u8_u32(
                           vuzp1q_u32(vreinterpretq_u32_u8(vld1q_u8(lv + 32)),
                                      vreinterpretq_u32_u8(vld1q_u8(lv + 48)))),
                       v3);
          const uint32x4_t u01 = vreinterpretq_u32_u8(v01);
          const uint32x4_t u23 = vreinterpretq_u32_u8(v23);
          const uint8x16_t c1 = vreinterpretq_u8_u32(vextq_u32(u01, u23, 1));
          const uint8x16_t c2 = vreinterpretq_u8_u32(vextq_u32(u01, u23, 2));
          const uint8x16_t c3 = vreinterpretq_u8_u32(vextq_u32(u01, u23, 3));
          const uint8x16_t r1 = txb_neon_vshr1_u8x16_4x4(v01);
          const uint8x16_t sum =
              vaddq_u8(r1, vaddq_u8(vaddq_u8(c1, c2), vaddq_u8(c3, v23)));
          const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
          const uint64_t m =
              txb_neon_lookup16(v01, cnt, po, iscan, v_eob_m1, dc_mask, v3,
                                &tbl_lo, &tbl_hi, pos, &acc_lo, &acc_hi);
          dc_mask = v_ff;
          if (m != 0) {
            cost += txb_neon_add_br16(m, pos, qcoeff, levels, bhl,
                                      TX_CLASS_HORIZ, lps_cost, 0);
          }
          v01 = v23;
          po = po_40;
          lv += 32;
          pos += 16;
        } while (pos < total);
        break;
      }
    }
  }

  cost += (int)vaddlvq_u16(acc_lo) + ((int)vaddlvq_u16(acc_hi) << 8);

  // DC coeff (c == 0, pos == 0)
  {
    const tran_low_t v = qcoeff[0];
    const intptr_t stride = ((intptr_t)1 << bhl) + TX_PAD_HOR;
    const int coeff_ctx = get_lower_levels_ctx_dc(levels, stride, tx_class);
    const int level = abs(v);
    cost += base_cost[coeff_ctx][AOMMIN(level, 3)];
    cost += (v != 0) ? coeff_costs->dc_sign_cost[dc_sign_ctx][v < 0] : 0;
    if (level > NUM_BASE_LEVELS) {
      const int br_ctx = get_br_ctx(levels, 0, bhl, tx_class);
      cost += get_br_cost(level, lps_cost[br_ctx]);
    }
  }

  return cost;
}

// Outlined to avoid register spills in cost_coeffs_txb_high_eob_neon.
static AOM_NOINLINE int cost_coeffs_txb_high_eob_neon_bhl5(
    const tran_low_t *const TXB_RESTRICT qcoeff,
    const SCAN_ORDER *const TXB_RESTRICT scan_order, const int eob,
    const uint8_t *const TXB_RESTRICT levels, const uint32_t tx_info,
    const int dc_sign_ctx, const LV_MAP_COEFF_COST *const coeff_costs,
    int cost) {
  const TX_SIZE tx_size = txb_info_tx_size(tx_info);
  const int bhl = txb_info_bhl(tx_info);
  const int n_cols = txb_info_n_cols(tx_info);
  const int top_half_only = txb_info_top_half_only(tx_info);
  assert(txb_info_tx_class(tx_info) == TX_CLASS_2D);
  assert(bhl == 5);
  // min_eob = 24 guarantees >= 7 active columns, so peeling pos = 0 is valid
  // and drops the loop-carried dc_mask register.
  assert(n_cols >= 2 && n_cols <= 32);
  (void)bhl;
  const int16_t *const TXB_RESTRICT iscan = scan_order->iscan;

  const int (*const lps_cost)[COEFF_BASE_RANGE + 1 + COEFF_BASE_RANGE + 1] =
      coeff_costs->lps_cost;
  const int (*const base_cost)[8] = coeff_costs->base_cost;

  int off0, off1, off2;
  txb_neon_2d_ctx_offsets(tx_size, &off0, &off1, &off2);

  uint8x16x4_t tbl_lo, tbl_hi;
  if (txb_neon_build_tbl(base_cost, off0, off1, off2, cost, &tbl_lo, &tbl_hi) <
      0) {
    return -1;
  }

  const int real_w = tx_size_wide[tx_size];
  const int real_h = tx_size_high[tx_size];
  const uint8x16_t v3 = vdupq_n_u8(3);
  const uint8x16_t v4 = vdupq_n_u8(4);
  const uint8x16_t zeros = vdupq_n_u8(0);
  const int16x8_t v_eob_m1 = vdupq_n_s16((int16_t)(eob - 1));
  uint16x8_t acc_lo;
  uint16x8_t acc_hi;

  const int total = n_cols << 5;
  assert(total >= 64 && (total & 31) == 0);
  const uint8_t *lv = levels;

  static const DECLARE_ALIGNED(16, uint8_t, kPo16_2d_gt_hi[3][16]) = {
    { TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
      TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
      TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
      TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
      TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
      TXB_NEON_TBL_OFF1 },
    { TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
      TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
      TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
      TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
      TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
      TXB_NEON_TBL_OFF1 },
    { TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
      TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
      TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
      TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
      TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
      TXB_NEON_TBL_OFF2 },
  };

  const uint8_t (*p_po)[16];
  const uint8_t (*p_po_end)[16];
  const uint8_t (*p_po_hi)[16];
  const uint8_t (*p_po_hi_end)[16];
  if (real_w == real_h) {
    p_po = kTxbNeonPo16_2d_eq;
    p_po_end = &kTxbNeonPo16_2d_eq[4];
    p_po_hi = &kTxbNeonPo16_2d_eq[4];
    p_po_hi_end = &kTxbNeonPo16_2d_eq[4];
  } else if (real_w < real_h) {
    p_po = kTxbNeonPo16_2d_lt;
    p_po_end = &kTxbNeonPo16_2d_lt[2];
    p_po_hi = &kTxbNeonPo16_2d_eq[4];
    p_po_hi_end = &kTxbNeonPo16_2d_eq[4];
  } else {
    p_po = kTxbNeonPo16_2d_gt;
    p_po_end = &kTxbNeonPo16_2d_gt[4];
    p_po_hi = kPo16_2d_gt_hi;
    p_po_hi_end = &kPo16_2d_gt_hi[2];
  }

  if (top_half_only) {
    uint8x16_t v_c0 = vminq_u8(vld1q_u8(lv), v3);
    const uint8x16_t v_c0_r1 = vminq_u8(vld1q_u8(lv + 1), v3);
    const uint8x16_t v_c0_r2 = vminq_u8(vld1q_u8(lv + 2), v3);
    uint8x16_t s12_c0 = vaddq_u8(v_c0_r1, v_c0_r2);

    uint8x16_t v_c1 = vminq_u8(vld1q_u8(lv + 36), v3);
    const uint8x16_t v_c1_r1 = vminq_u8(vld1q_u8(lv + 37), v3);
    const uint8x16_t v_c1_r2 = vminq_u8(vld1q_u8(lv + 38), v3);
    uint8x16_t s01_c1 = vaddq_u8(v_c1, v_c1_r1);
    uint8x16_t s12_c1 = vaddq_u8(v_c1_r1, v_c1_r2);

    {
      const uint8x16_t dc_mask = vld1q_u8(kTxbNeonDcMask);
      const uint8x16_t v_c2 = vminq_u8(vld1q_u8(lv + 72), v3);
      const uint8x16_t v_c2_r1 = vminq_u8(vld1q_u8(lv + 73), v3);
      const uint8x16_t v_c2_r2 = vminq_u8(vld1q_u8(lv + 74), v3);
      const uint8x16_t sum = vaddq_u8(s12_c0, vaddq_u8(s01_c1, v_c2));
      const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
      uint8x16_t seed_lo, seed_hi;
      const uint64_t m = txb_neon_lookup16_raw(
          v_c0, cnt, vld1q_u8(p_po[0]), iscan, v_eob_m1, dc_mask, v3, &tbl_lo,
          &tbl_hi, 0, &seed_lo, &seed_hi);
      acc_lo = vpaddlq_u8(seed_lo);
      acc_hi = vpaddlq_u8(seed_hi);
      if (m != 0) {
        cost += txb_neon_add_br16(m, 0, qcoeff, levels, 5, TX_CLASS_2D,
                                  lps_cost, 1);
      }
      s12_c0 = s12_c1;
      s01_c1 = vaddq_u8(v_c2, v_c2_r1);
      s12_c1 = vaddq_u8(v_c2_r1, v_c2_r2);
      v_c0 = v_c1;
      v_c1 = v_c2;
      ++p_po;
      lv += 36;
    }

    int pos = 32;
    do {
      const uint8x16_t v_c2 = vminq_u8(vld1q_u8(lv + 72), v3);
      const uint8x16_t v_c2_r1 = vminq_u8(vld1q_u8(lv + 73), v3);
      const uint8x16_t v_c2_r2 = vminq_u8(vld1q_u8(lv + 74), v3);
      const uint8x16_t sum = vaddq_u8(s12_c0, vaddq_u8(s01_c1, v_c2));
      const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
      const uint64_t m =
          txb_neon_lookup16_ac(v_c0, cnt, vld1q_u8(*p_po), iscan, v_eob_m1, v3,
                               &tbl_lo, &tbl_hi, pos, &acc_lo, &acc_hi);
      if (m != 0) {
        cost += txb_neon_add_br16(m, pos, qcoeff, levels, 5, TX_CLASS_2D,
                                  lps_cost, pos == 32);
      }
      s12_c0 = s12_c1;
      s01_c1 = vaddq_u8(v_c2, v_c2_r1);
      s12_c1 = vaddq_u8(v_c2_r1, v_c2_r2);
      v_c0 = v_c1;
      v_c1 = v_c2;
      p_po += (p_po < p_po_end);
      lv += 36;
      pos += 32;
    } while (pos != total);
  } else {
    uint8x16_t v0_c0 = vminq_u8(vld1q_u8(lv), v3);
    uint8x16_t v1_c0 = vminq_u8(vld1q_u8(lv + 16), v3);
    uint8x16_t v0_c1 = vminq_u8(vld1q_u8(lv + 36), v3);
    uint8x16_t v1_c1 = vminq_u8(vld1q_u8(lv + 52), v3);
    const uint8x16_t s01_lo_c0 = vaddq_u8(v0_c0, vextq_u8(v0_c0, v1_c0, 1));
    const uint8x16_t s01_hi_c0 = vaddq_u8(v1_c0, vextq_u8(v1_c0, zeros, 1));
    uint8x16_t s12_lo_c0 = vextq_u8(s01_lo_c0, s01_hi_c0, 1);
    uint8x16_t s12_hi_c0 = vextq_u8(s01_hi_c0, zeros, 1);
    uint8x16_t s01_lo_c1 = vaddq_u8(v0_c1, vextq_u8(v0_c1, v1_c1, 1));
    uint8x16_t s01_hi_c1 = vaddq_u8(v1_c1, vextq_u8(v1_c1, zeros, 1));

    {
      const uint8x16_t dc_mask = vld1q_u8(kTxbNeonDcMask);
      const uint8x16_t v0_c2 = vminq_u8(vld1q_u8(lv + 72), v3);
      const uint8x16_t v1_c2 = vminq_u8(vld1q_u8(lv + 88), v3);
      const uint8x16_t sum_lo = vaddq_u8(s12_lo_c0, vaddq_u8(s01_lo_c1, v0_c2));
      const uint8x16_t sum_hi = vaddq_u8(s12_hi_c0, vaddq_u8(s01_hi_c1, v1_c2));
      const uint8x16_t cnt_lo = vminq_u8(vrshrq_n_u8(sum_lo, 1), v4);
      const uint8x16_t cnt_hi = vminq_u8(vrshrq_n_u8(sum_hi, 1), v4);
      uint8x16_t seed_lo, seed_hi;
      const uint64_t m0 = txb_neon_lookup16_raw(
          v0_c0, cnt_lo, vld1q_u8(p_po[0]), iscan, v_eob_m1, dc_mask, v3,
          &tbl_lo, &tbl_hi, 0, &seed_lo, &seed_hi);
      acc_lo = vpaddlq_u8(seed_lo);
      acc_hi = vpaddlq_u8(seed_hi);
      const uint64_t m1 = txb_neon_lookup16_ac(
          v1_c0, cnt_hi, vld1q_u8(*p_po_hi), iscan, v_eob_m1, v3, &tbl_lo,
          &tbl_hi, 16, &acc_lo, &acc_hi);
      if ((m0 | m1) != 0) {
        if (m0 != 0)
          cost += txb_neon_add_br16(m0, 0, qcoeff, levels, 5, TX_CLASS_2D,
                                    lps_cost, 1);
        if (m1 != 0)
          cost += txb_neon_add_br16(m1, 16, qcoeff, levels, 5, TX_CLASS_2D,
                                    lps_cost, 0);
      }
      s12_lo_c0 = vextq_u8(s01_lo_c1, s01_hi_c1, 1);
      s12_hi_c0 = vextq_u8(s01_hi_c1, zeros, 1);
      s01_lo_c1 = vaddq_u8(v0_c2, vextq_u8(v0_c2, v1_c2, 1));
      s01_hi_c1 = vaddq_u8(v1_c2, vextq_u8(v1_c2, zeros, 1));
      v0_c0 = v0_c1;
      v0_c1 = v0_c2;
      v1_c0 = v1_c1;
      v1_c1 = v1_c2;
      ++p_po;
      p_po_hi += (p_po_hi < p_po_hi_end);
      lv += 36;
    }

    int pos = 32;
    do {
      const uint8x16_t v0_c2 = vminq_u8(vld1q_u8(lv + 72), v3);
      const uint8x16_t v1_c2 = vminq_u8(vld1q_u8(lv + 88), v3);
      const uint8x16_t sum_lo = vaddq_u8(s12_lo_c0, vaddq_u8(s01_lo_c1, v0_c2));
      const uint8x16_t sum_hi = vaddq_u8(s12_hi_c0, vaddq_u8(s01_hi_c1, v1_c2));
      const uint8x16_t cnt_lo = vminq_u8(vrshrq_n_u8(sum_lo, 1), v4);
      const uint8x16_t cnt_hi = vminq_u8(vrshrq_n_u8(sum_hi, 1), v4);
      const uint64_t m0 =
          txb_neon_lookup16_ac(v0_c0, cnt_lo, vld1q_u8(*p_po), iscan, v_eob_m1,
                               v3, &tbl_lo, &tbl_hi, pos, &acc_lo, &acc_hi);
      const uint64_t m1 = txb_neon_lookup16_ac(
          v1_c0, cnt_hi, vld1q_u8(*p_po_hi), iscan, v_eob_m1, v3, &tbl_lo,
          &tbl_hi, pos + 16, &acc_lo, &acc_hi);
      if ((m0 | m1) != 0) {
        if (m0 != 0)
          cost += txb_neon_add_br16(m0, pos, qcoeff, levels, 5, TX_CLASS_2D,
                                    lps_cost, pos == 32);
        if (m1 != 0)
          cost += txb_neon_add_br16(m1, pos + 16, qcoeff, levels, 5,
                                    TX_CLASS_2D, lps_cost, 0);
      }
      s12_lo_c0 = vextq_u8(s01_lo_c1, s01_hi_c1, 1);
      s12_hi_c0 = vextq_u8(s01_hi_c1, zeros, 1);
      s01_lo_c1 = vaddq_u8(v0_c2, vextq_u8(v0_c2, v1_c2, 1));
      s01_hi_c1 = vaddq_u8(v1_c2, vextq_u8(v1_c2, zeros, 1));
      v0_c0 = v0_c1;
      v0_c1 = v0_c2;
      v1_c0 = v1_c1;
      v1_c1 = v1_c2;
      p_po += (p_po < p_po_end);
      p_po_hi += (p_po_hi < p_po_hi_end);
      lv += 36;
      pos += 32;
    } while (pos != total);
  }

  cost += (int)vaddlvq_u16(acc_lo) + ((int)vaddlvq_u16(acc_hi) << 8);

  {
    const tran_low_t v = qcoeff[0];
    const int level = abs(v);
    cost += base_cost[0][AOMMIN(level, 3)];
    cost += (v != 0) ? coeff_costs->dc_sign_cost[dc_sign_ctx][v < 0] : 0;
    if (level > NUM_BASE_LEVELS) {
      const int br_ctx = get_br_ctx(levels, 0, 5, TX_CLASS_2D);
      cost += get_br_cost(level, lps_cost[br_ctx]);
    }
  }
  return cost;
}

// Outlined to keep stack frame and I-cache footprint small in callers.
static AOM_NOINLINE int cost_coeffs_txb_high_eob_neon_2d(
    const tran_low_t *const TXB_RESTRICT qcoeff,
    const SCAN_ORDER *const TXB_RESTRICT scan_order, const int eob,
    const uint8_t *const TXB_RESTRICT levels, const uint32_t tx_info,
    const int dc_sign_ctx, const LV_MAP_COEFF_COST *const coeff_costs,
    int cost) {
  const TX_SIZE tx_size = txb_info_tx_size(tx_info);
  const int bhl = txb_info_bhl(tx_info);
  const int n_cols = txb_info_n_cols(tx_info);
  assert(txb_info_tx_class(tx_info) == TX_CLASS_2D);
  assert(bhl >= 2 && bhl <= 4);
  assert(n_cols >= 1 && n_cols <= 32);
  const int16_t *const TXB_RESTRICT iscan = scan_order->iscan;

  const int (*const lps_cost)[COEFF_BASE_RANGE + 1 + COEFF_BASE_RANGE + 1] =
      coeff_costs->lps_cost;
  const int (*const base_cost)[8] = coeff_costs->base_cost;

  int off0, off1, off2;
  txb_neon_2d_ctx_offsets(tx_size, &off0, &off1, &off2);

  uint8x16x4_t tbl_lo, tbl_hi;
  if (txb_neon_build_tbl(base_cost, off0, off1, off2, cost, &tbl_lo, &tbl_hi) <
      0) {
    return -1;
  }

  const int real_w = tx_size_wide[tx_size];
  const int real_h = tx_size_high[tx_size];
  const uint8x16_t v3 = vdupq_n_u8(3);
  const uint8x16_t v4 = vdupq_n_u8(4);
  const uint8x16_t zeros = vdupq_n_u8(0);
  const int16x8_t v_eob_m1 = vdupq_n_s16((int16_t)(eob - 1));
  const uint8x16_t dc_mask = vld1q_u8(kTxbNeonDcMask);

  uint16x8_t acc_lo;
  uint16x8_t acc_hi;

  const int total = n_cols << bhl;
  assert(total > 16);
  const uint8_t *lv = levels;

  switch (bhl) {
    case 4: {
      assert(total >= 64 && (total & 15) == 0);
      const uint8_t (*p_po)[16];
      const uint8_t (*p_po_end)[16];
      if (real_w == real_h) {
        p_po = kTxbNeonPo16_2d_eq;
        p_po_end = &kTxbNeonPo16_2d_eq[4];
      } else if (real_w < real_h) {
        p_po = kTxbNeonPo16_2d_lt;
        p_po_end = &kTxbNeonPo16_2d_lt[2];
      } else {
        p_po = kTxbNeonPo16_2d_gt;
        p_po_end = &kTxbNeonPo16_2d_gt[4];
      }
      uint8x16_t v_c0 = vminq_u8(vld1q_u8(lv), v3);
      uint8x16_t v_c1 = vminq_u8(vld1q_u8(lv + 20), v3);
      const uint8x16_t s01_c0 = vaddq_u8(v_c0, vextq_u8(v_c0, zeros, 1));
      uint8x16_t s12_c0 = vextq_u8(s01_c0, zeros, 1);
      uint8x16_t s01_c1 = vaddq_u8(v_c1, vextq_u8(v_c1, zeros, 1));
      {
        const uint8x16_t v_c2 = vminq_u8(vld1q_u8(lv + 40), v3);
        const uint8x16_t sum = vaddq_u8(s12_c0, vaddq_u8(s01_c1, v_c2));
        const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
        uint8x16_t seed_lo, seed_hi;
        const uint64_t m = txb_neon_lookup16_raw(
            v_c0, cnt, vld1q_u8(p_po[0]), iscan, v_eob_m1, dc_mask, v3, &tbl_lo,
            &tbl_hi, 0, &seed_lo, &seed_hi);
        acc_lo = vpaddlq_u8(seed_lo);
        acc_hi = vpaddlq_u8(seed_hi);
        if (m != 0) {
          cost += txb_neon_add_br16(m, 0, qcoeff, levels, 4, TX_CLASS_2D,
                                    lps_cost, 1);
        }
        s12_c0 = vextq_u8(s01_c1, zeros, 1);
        s01_c1 = vaddq_u8(v_c2, vextq_u8(v_c2, zeros, 1));
        v_c0 = v_c1;
        v_c1 = v_c2;
        ++p_po;
        lv += 20;
      }
      int pos = 16;
      do {
        const uint8x16_t v_c2 = vminq_u8(vld1q_u8(lv + 40), v3);
        const uint8x16_t sum = vaddq_u8(s12_c0, vaddq_u8(s01_c1, v_c2));
        const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
        const uint64_t m =
            txb_neon_lookup16_ac(v_c0, cnt, vld1q_u8(*p_po), iscan, v_eob_m1,
                                 v3, &tbl_lo, &tbl_hi, pos, &acc_lo, &acc_hi);
        if (m != 0) {
          cost += txb_neon_add_br16(m, pos, qcoeff, levels, 4, TX_CLASS_2D,
                                    lps_cost, pos < (2 << 4));
        }
        s12_c0 = vextq_u8(s01_c1, zeros, 1);
        s01_c1 = vaddq_u8(v_c2, vextq_u8(v_c2, zeros, 1));
        v_c0 = v_c1;
        v_c1 = v_c2;
        p_po += (p_po < p_po_end);
        lv += 20;
        pos += 16;
      } while (pos != total);
      break;
    }
    case 3: {
      static const DECLARE_ALIGNED(16, uint8_t, kPo8_2d_eq[2][16]) = {
        { 0, 0, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, 0,
          TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2 },
        { TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2 },
      };
      static const DECLARE_ALIGNED(16, uint8_t, kPo8_2d_lt[2][16]) = {
        { 0, TXB_NEON_TBL_OFF1, 0, 0, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1, 0, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2 },
        { TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2 },
      };
      static const DECLARE_ALIGNED(16, uint8_t, kPo8_2d_gt[2][16]) = {
        { TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1, TXB_NEON_TBL_OFF1,
          TXB_NEON_TBL_OFF1 },
        { 0, 0, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, 0,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2, TXB_NEON_TBL_OFF2,
          TXB_NEON_TBL_OFF2 },
      };
      const uint8_t (*p_po)[16];
      if (real_w == real_h) {
        p_po = kPo8_2d_eq;
      } else if (real_w < real_h) {
        p_po = kPo8_2d_lt;
      } else {
        p_po = kPo8_2d_gt;
      }
      uint8x16_t v01 = vminq_u8(vcombine_u8(vld1_u8(lv), vld1_u8(lv + 12)), v3);
      const uint8x16_t s01_01 = vaddq_u8(v01, txb_neon_vshr1_u8x16_2d(v01));
      uint8x16_t s12_01 = txb_neon_vshr1_u8x16_2d(s01_01);
      uint8x16_t prev_s01 = s01_01;
      {
        const uint8x16_t v23 =
            vminq_u8(vcombine_u8(vld1_u8(lv + 24), vld1_u8(lv + 36)), v3);
        const uint8x16_t s01_23 = vaddq_u8(v23, txb_neon_vshr1_u8x16_2d(v23));
        const uint8x16_t s01_12 = vextq_u8(prev_s01, s01_23, 8);
        const uint8x16_t sum = vaddq_u8(s12_01, vaddq_u8(s01_12, v23));
        const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
        uint8x16_t seed_lo, seed_hi;
        const uint64_t m = txb_neon_lookup16_raw(
            v01, cnt, vld1q_u8(p_po[0]), iscan, v_eob_m1, dc_mask, v3, &tbl_lo,
            &tbl_hi, 0, &seed_lo, &seed_hi);
        acc_lo = vpaddlq_u8(seed_lo);
        acc_hi = vpaddlq_u8(seed_hi);
        if (m != 0) {
          cost += txb_neon_add_br16(m, 0, qcoeff, levels, 3, TX_CLASS_2D,
                                    lps_cost, 1);
        }
        s12_01 = txb_neon_vshr1_u8x16_2d(s01_23);
        prev_s01 = s01_23;
        v01 = v23;
        lv += 24;
      }
      assert(total > 16);
      uint8x16_t po = vld1q_u8(p_po[1]);
      const uint8x16_t po_40 = vdupq_n_u8(TXB_NEON_TBL_OFF2);
      int pos = 16;
      do {
        const uint8x16_t v23 =
            vminq_u8(vcombine_u8(vld1_u8(lv + 24), vld1_u8(lv + 36)), v3);
        const uint8x16_t s01_23 = vaddq_u8(v23, txb_neon_vshr1_u8x16_2d(v23));
        const uint8x16_t s01_12 = vextq_u8(prev_s01, s01_23, 8);
        const uint8x16_t sum = vaddq_u8(s12_01, vaddq_u8(s01_12, v23));
        const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
        const uint64_t m =
            txb_neon_lookup16_ac(v01, cnt, po, iscan, v_eob_m1, v3, &tbl_lo,
                                 &tbl_hi, pos, &acc_lo, &acc_hi);
        if (m != 0) {
          cost += txb_neon_add_br16(m, pos, qcoeff, levels, 3, TX_CLASS_2D,
                                    lps_cost, 0);
        }
        s12_01 = txb_neon_vshr1_u8x16_2d(s01_23);
        prev_s01 = s01_23;
        v01 = v23;
        po = po_40;
        lv += 24;
        pos += 16;
      } while (pos < total);
      break;
    }
    default: {
      assert(bhl == 2);
      // TX_4X4 dispatches to cost_coeffs_txb_4x4_*_neon.
      assert(real_w > real_h);
      assert(total >= 24);
      static const DECLARE_ALIGNED(16, uint8_t, kPo4_2d_gt[16]) = {
        0,
        TXB_NEON_TBL_OFF1,
        TXB_NEON_TBL_OFF1,
        TXB_NEON_TBL_OFF1,
        TXB_NEON_TBL_OFF1,
        TXB_NEON_TBL_OFF1,
        TXB_NEON_TBL_OFF1,
        TXB_NEON_TBL_OFF1,
        0,
        0,
        TXB_NEON_TBL_OFF2,
        TXB_NEON_TBL_OFF2,
        0,
        TXB_NEON_TBL_OFF2,
        TXB_NEON_TBL_OFF2,
        TXB_NEON_TBL_OFF2,
      };
      uint8x16_t v01 = vminq_u8(vreinterpretq_u8_u32(vuzp1q_u32(
                                    vreinterpretq_u32_u8(vld1q_u8(lv)),
                                    vreinterpretq_u32_u8(vld1q_u8(lv + 16)))),
                                v3);
      uint8x16_t s01_01 = vaddq_u8(v01, txb_neon_vshr1_u8x16_4x4(v01));
      {
        const uint8x16_t v23 =
            vminq_u8(vreinterpretq_u8_u32(
                         vuzp1q_u32(vreinterpretq_u32_u8(vld1q_u8(lv + 32)),
                                    vreinterpretq_u32_u8(vld1q_u8(lv + 48)))),
                     v3);
        const uint8x16_t s01_23 = vaddq_u8(v23, txb_neon_vshr1_u8x16_4x4(v23));
        const uint8x16_t s12_01 = txb_neon_vshr1_u8x16_4x4(s01_01);
        const uint8x16_t s01_12 = vreinterpretq_u8_u32(vextq_u32(
            vreinterpretq_u32_u8(s01_01), vreinterpretq_u32_u8(s01_23), 1));
        const uint8x16_t c2 = vreinterpretq_u8_u32(
            vextq_u32(vreinterpretq_u32_u8(v01), vreinterpretq_u32_u8(v23), 2));
        const uint8x16_t sum = vaddq_u8(s12_01, vaddq_u8(s01_12, c2));
        const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
        uint8x16_t seed_lo, seed_hi;
        const uint64_t m = txb_neon_lookup16_raw(
            v01, cnt, vld1q_u8(kPo4_2d_gt), iscan, v_eob_m1, dc_mask, v3,
            &tbl_lo, &tbl_hi, 0, &seed_lo, &seed_hi);
        acc_lo = vpaddlq_u8(seed_lo);
        acc_hi = vpaddlq_u8(seed_hi);
        if (m != 0) {
          cost += txb_neon_add_br16(m, 0, qcoeff, levels, 2, TX_CLASS_2D,
                                    lps_cost, 1);
        }
        v01 = v23;
        s01_01 = s01_23;
        lv += 32;
      }
      const uint8x16_t po_40 = vdupq_n_u8(TXB_NEON_TBL_OFF2);
      int pos = 16;
      do {
        const uint8x16_t v23 =
            vminq_u8(vreinterpretq_u8_u32(
                         vuzp1q_u32(vreinterpretq_u32_u8(vld1q_u8(lv + 32)),
                                    vreinterpretq_u32_u8(vld1q_u8(lv + 48)))),
                     v3);
        const uint8x16_t s01_23 = vaddq_u8(v23, txb_neon_vshr1_u8x16_4x4(v23));
        const uint8x16_t s12_01 = txb_neon_vshr1_u8x16_4x4(s01_01);
        const uint8x16_t s01_12 = vreinterpretq_u8_u32(vextq_u32(
            vreinterpretq_u32_u8(s01_01), vreinterpretq_u32_u8(s01_23), 1));
        const uint8x16_t c2 = vreinterpretq_u8_u32(
            vextq_u32(vreinterpretq_u32_u8(v01), vreinterpretq_u32_u8(v23), 2));
        const uint8x16_t sum = vaddq_u8(s12_01, vaddq_u8(s01_12, c2));
        const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
        const uint64_t m =
            txb_neon_lookup16_ac(v01, cnt, po_40, iscan, v_eob_m1, v3, &tbl_lo,
                                 &tbl_hi, pos, &acc_lo, &acc_hi);
        if (m != 0) {
          cost += txb_neon_add_br16(m, pos, qcoeff, levels, 2, TX_CLASS_2D,
                                    lps_cost, 0);
        }
        v01 = v23;
        s01_01 = s01_23;
        lv += 32;
        pos += 16;
      } while (pos < total);
      break;
    }
  }

  cost += (int)vaddlvq_u16(acc_lo) + ((int)vaddlvq_u16(acc_hi) << 8);

  // DC coeff (c == 0, pos == 0)
  {
    const tran_low_t v = qcoeff[0];
    const int level = abs(v);
    cost += base_cost[0][AOMMIN(level, 3)];
    cost += (v != 0) ? coeff_costs->dc_sign_cost[dc_sign_ctx][v < 0] : 0;
    if (level > NUM_BASE_LEVELS) {
      const int br_ctx = get_br_ctx(levels, 0, bhl, TX_CLASS_2D);
      cost += get_br_cost(level, lps_cost[br_ctx]);
    }
  }

  return cost;
}

static TXB_INLINE uint8x16_t
txb_load_4x4_levels_neon(const tran_low_t *const TXB_RESTRICT qcoeff) {
  const int32x4_t q0 = vld1q_s32(qcoeff);
  const int32x4_t q1 = vld1q_s32(qcoeff + 4);
  const int32x4_t q2 = vld1q_s32(qcoeff + 8);
  const int32x4_t q3 = vld1q_s32(qcoeff + 12);
  const uint16x8_t u01 =
      vcombine_u16(vqmovun_s32(vqabsq_s32(q0)), vqmovun_s32(vqabsq_s32(q1)));
  const uint16x8_t u23 =
      vcombine_u16(vqmovun_s32(vqabsq_s32(q2)), vqmovun_s32(vqabsq_s32(q3)));
  return vcombine_u8(vqmovn_u16(u01), vqmovn_u16(u23));
}

static TXB_INLINE uint8x16_t txb_4x4_1d_br_ctx_vec(const uint8x16_t lv12,
                                                   const TX_CLASS tx_class) {
  assert(tx_class != TX_CLASS_2D);
  const uint32x4_t zeros32 = vdupq_n_u32(0);
  uint8x16_t mag, br_base;
  if (tx_class == TX_CLASS_VERT) {
    static const DECLARE_ALIGNED(16, uint8_t, kBr4_Ver[16]) = {
      0,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_NEAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_NEAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_NEAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
    };
    const uint8x16_t r1 = txb_neon_vshr1_u8x16_4x4(lv12);
    const uint8x16_t r2 = txb_neon_vshr1_u8x16_4x4(r1);
    const uint8x16_t c1 =
        vreinterpretq_u8_u32(vextq_u32(vreinterpretq_u32_u8(lv12), zeros32, 1));
    mag = vaddq_u8(vaddq_u8(r1, r2), c1);
    br_base = vld1q_u8(kBr4_Ver);
  } else {
    assert(tx_class == TX_CLASS_HORIZ);
    static const DECLARE_ALIGNED(16, uint8_t, kBr4_Hor[16]) = {
      0,
      TXB_NEON_BR_CTX_NEAR,
      TXB_NEON_BR_CTX_NEAR,
      TXB_NEON_BR_CTX_NEAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
    };
    const uint32x4_t u12 = vreinterpretq_u32_u8(lv12);
    const uint8x16_t r1 = txb_neon_vshr1_u8x16_4x4(lv12);
    const uint8x16_t c1 = vreinterpretq_u8_u32(vextq_u32(u12, zeros32, 1));
    const uint8x16_t c2 = vreinterpretq_u8_u32(vextq_u32(u12, zeros32, 2));
    mag = vaddq_u8(r1, vaddq_u8(c1, c2));
    br_base = vld1q_u8(kBr4_Hor);
  }
  return vaddq_u8(vminq_u8(vrshrq_n_u8(mag, 1), vdupq_n_u8(6)), br_base);
}

static TXB_INLINE uint8x16_t txb_4x4_br_ctx_vec(const uint8x16_t lv12,
                                                const TX_CLASS tx_class) {
  if (tx_class == TX_CLASS_2D) {
    static const DECLARE_ALIGNED(16, uint8_t, kBr4_2d[16]) = {
      0,
      TXB_NEON_BR_CTX_NEAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_NEAR,
      TXB_NEON_BR_CTX_NEAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
      TXB_NEON_BR_CTX_FAR,
    };
    const uint32x4_t zeros32 = vdupq_n_u32(0);
    const uint8x16_t r1 = txb_neon_vshr1_u8x16_4x4(lv12);
    const uint8x16_t s01 = vaddq_u8(lv12, r1);
    const uint8x16_t s01_c1 =
        vreinterpretq_u8_u32(vextq_u32(vreinterpretq_u32_u8(s01), zeros32, 1));
    const uint8x16_t mag = vaddq_u8(r1, s01_c1);
    return vaddq_u8(vminq_u8(vrshrq_n_u8(mag, 1), vdupq_n_u8(6)),
                    vld1q_u8(kBr4_2d));
  }
  return txb_4x4_1d_br_ctx_vec(lv12, tx_class);
}

static TXB_INLINE int txb_4x4_dc_br_ctx(const uint8x16_t lv_raw,
                                        const TX_CLASS tx_class) {
  const uint8x16_t lv12 = vminq_u8(lv_raw, vdupq_n_u8(12));
  const uint64_t lv_lo = vgetq_lane_u64(vreinterpretq_u64_u8(lv12), 0);
  int d2;
  if (tx_class == TX_CLASS_2D) {
    d2 = (int)((lv_lo >> 40) & 0xFFU);
  } else if (tx_class == TX_CLASS_HORIZ) {
    const uint64_t lv_hi = vgetq_lane_u64(vreinterpretq_u64_u8(lv12), 1);
    d2 = (int)(lv_hi & 0xFFU);
  } else {
    d2 = (int)((lv_lo >> 16) & 0xFFU);
  }
  const int mag =
      (int)((lv_lo >> 8) & 0xFFU) + (int)((lv_lo >> 32) & 0xFFU) + d2;
  return AOMMIN((mag + 1) >> 1, 6);
}

// Handles 4x4 blocks with eob in 4..9 (or uint16 vqtbl overflow fallback);
// outlined to keep vqtbl and eob <= 3 paths free of register spills.
static AOM_NOINLINE int cost_coeffs_txb_4x4_direct_neon(
    const tran_low_t *const TXB_RESTRICT qcoeff, const TX_TYPE tx_type,
    const TX_CLASS tx_class, const int dc_sign_ctx,
    const LV_MAP_COEFF_COST *const coeff_costs, const int eob, int cost) {
  assert(eob > 3 && eob <= 16);
  const int16_t *const TXB_RESTRICT scan = get_scan(TX_4X4, tx_type)->scan;
  const int (*const lps_cost)[COEFF_BASE_RANGE + 1 + COEFF_BASE_RANGE + 1] =
      coeff_costs->lps_cost;
  const int (*const base_cost)[8] = coeff_costs->base_cost;

  const uint8x16_t v3 = vdupq_n_u8(3);
  const uint8x16_t v4 = vdupq_n_u8(4);
  const uint32x4_t zeros32 = vdupq_n_u32(0);
  const uint8x16_t lv_raw = txb_load_4x4_levels_neon(qcoeff);
  const uint8x16_t v0 = vminq_u8(lv_raw, v3);

  uint8x16_t sum, po;
  if (tx_class == TX_CLASS_2D) {
    static const DECLARE_ALIGNED(16, uint8_t, kOff4_2d[16]) = {
      0,
      TXB_NEON_CTX_2D_NEAR,
      TXB_NEON_CTX_2D_MID,
      TXB_NEON_CTX_2D_MID,
      TXB_NEON_CTX_2D_NEAR,
      TXB_NEON_CTX_2D_MID,
      TXB_NEON_CTX_2D_MID,
      TXB_NEON_CTX_2D_FAR,
      TXB_NEON_CTX_2D_MID,
      TXB_NEON_CTX_2D_MID,
      TXB_NEON_CTX_2D_FAR,
      TXB_NEON_CTX_2D_FAR,
      TXB_NEON_CTX_2D_MID,
      TXB_NEON_CTX_2D_FAR,
      TXB_NEON_CTX_2D_FAR,
      TXB_NEON_CTX_2D_FAR,
    };
    const uint8x16_t s01 = vaddq_u8(v0, txb_neon_vshr1_u8x16_4x4(v0));
    const uint8x16_t s12 = txb_neon_vshr1_u8x16_4x4(s01);
    const uint8x16_t s01_c1 =
        vreinterpretq_u8_u32(vextq_u32(vreinterpretq_u32_u8(s01), zeros32, 1));
    const uint8x16_t c2 =
        vreinterpretq_u8_u32(vextq_u32(vreinterpretq_u32_u8(v0), zeros32, 2));
    sum = vaddq_u8(s12, vaddq_u8(s01_c1, c2));
    po = vld1q_u8(kOff4_2d);
  } else if (tx_class == TX_CLASS_VERT) {
    static const DECLARE_ALIGNED(16, uint8_t, kOff4_Ver[16]) = {
      NZ_MAP_CTX_0, NZ_MAP_CTX_5, NZ_MAP_CTX_10, NZ_MAP_CTX_10,
      NZ_MAP_CTX_0, NZ_MAP_CTX_5, NZ_MAP_CTX_10, NZ_MAP_CTX_10,
      NZ_MAP_CTX_0, NZ_MAP_CTX_5, NZ_MAP_CTX_10, NZ_MAP_CTX_10,
      NZ_MAP_CTX_0, NZ_MAP_CTX_5, NZ_MAP_CTX_10, NZ_MAP_CTX_10,
    };
    const uint8x16_t c1 =
        vreinterpretq_u8_u32(vextq_u32(vreinterpretq_u32_u8(v0), zeros32, 1));
    const uint8x16_t r1 = txb_neon_vshr1_u8x16_4x4(v0);
    const uint8x16_t r2 = txb_neon_vshr1_u8x16_4x4(r1);
    const uint8x16_t r3 = txb_neon_vshr1_u8x16_4x4(r2);
    sum = vaddq_u8(vaddq_u8(r1, r2), vaddq_u8(r3, c1));
    po = vld1q_u8(kOff4_Ver);
  } else {
    static const DECLARE_ALIGNED(16, uint8_t, kOff4_Hor[16]) = {
      NZ_MAP_CTX_0,  NZ_MAP_CTX_0,  NZ_MAP_CTX_0,  NZ_MAP_CTX_0,
      NZ_MAP_CTX_5,  NZ_MAP_CTX_5,  NZ_MAP_CTX_5,  NZ_MAP_CTX_5,
      NZ_MAP_CTX_10, NZ_MAP_CTX_10, NZ_MAP_CTX_10, NZ_MAP_CTX_10,
      NZ_MAP_CTX_10, NZ_MAP_CTX_10, NZ_MAP_CTX_10, NZ_MAP_CTX_10,
    };
    const uint32x4_t u0 = vreinterpretq_u32_u8(v0);
    const uint8x16_t c1 = vreinterpretq_u8_u32(vextq_u32(u0, zeros32, 1));
    const uint8x16_t c2 = vreinterpretq_u8_u32(vextq_u32(u0, zeros32, 2));
    const uint8x16_t c3 = vreinterpretq_u8_u32(vextq_u32(u0, zeros32, 3));
    const uint8x16_t r1 = txb_neon_vshr1_u8x16_4x4(v0);
    sum = vaddq_u8(r1, vaddq_u8(vaddq_u8(c1, c2), c3));
    po = vld1q_u8(kOff4_Hor);
  }

  const uint8x16_t ctx_vec = vaddq_u8(vminq_u8(vrshrq_n_u8(sum, 1), v4), po);
  const uint64_t ctx_lo = vgetq_lane_u64(vreinterpretq_u64_u8(ctx_vec), 0);
  const uint64_t ctx_hi = vgetq_lane_u64(vreinterpretq_u64_u8(ctx_vec), 1);

  {
    const int c = eob - 1;
    const int pos = scan[c];
    const tran_low_t v = qcoeff[pos];
    if (v) {
      const int sign = AOMSIGN(v);
      const int level = (v ^ sign) - sign;
      const int coeff_ctx = get_lower_levels_ctx_eob(2, 4, c);
      cost += coeff_costs->base_eob_cost[coeff_ctx][AOMMIN(level, 3) - 1];
      if (level > NUM_BASE_LEVELS) {
        const int ctx = get_br_ctx_eob(pos, 2, tx_class);
        cost += get_br_cost(level, lps_cost[ctx]);
      }
      cost += av1_cost_literal(1);
    }
  }

  // Compute br_ctx once before the loop only if any coeff has level > 2,
  // avoiding LLVM LICM hoisting all three tx_class tables onto the fast path.
  uint64_t br_lo = 0;
  uint64_t br_hi = 0;
  if (vmaxvq_u8(v0) == 3) {
    const uint8x16_t lv12 = vminq_u8(lv_raw, vdupq_n_u8(12));
    const uint8x16_t br_vec = txb_4x4_br_ctx_vec(lv12, tx_class);
    br_lo = vgetq_lane_u64(vreinterpretq_u64_u8(br_vec), 0);
    br_hi = vgetq_lane_u64(vreinterpretq_u64_u8(br_vec), 1);
  }
  int lit_count = 0;
  int c = eob - 2;
  do {
    const int pos = scan[c];
    const int shift = (pos & 7) << 3;
    const uint64_t word = (pos & 8) ? ctx_hi : ctx_lo;
    const int coeff_ctx = (int)((word >> shift) & 0xFFU);
    const int level = abs(qcoeff[pos]);
    const int min_lvl = AOMMIN(level, 3);
    lit_count += (level != 0);
    cost += base_cost[coeff_ctx][min_lvl];
    if (level > NUM_BASE_LEVELS) {
      const uint64_t br_word = (pos & 8) ? br_hi : br_lo;
      const int ctx = (int)((br_word >> shift) & 0xFFU);
      cost += get_br_cost(level, lps_cost[ctx]);
    }
  } while (--c != 0);
  cost += lit_count << AV1_PROB_COST_SHIFT;

  const tran_low_t v = qcoeff[0];
  const int dc_ctx = (tx_class == TX_CLASS_2D) ? 0 : (int)(ctx_lo & 0xFFU);
  const int level = abs(v);
  cost += base_cost[dc_ctx][AOMMIN(level, 3)];
  cost += (v != 0) ? coeff_costs->dc_sign_cost[dc_sign_ctx][v < 0] : 0;
  if (level > NUM_BASE_LEVELS) {
    const int ctx = (int)(br_lo & 0xFFU);
    cost += get_br_cost(level, lps_cost[ctx]);
  }
  return cost;
}

static TXB_INLINE int txb_neon_add_br16_4x4(
    uint64_t mask, const tran_low_t *const TXB_RESTRICT qcoeff,
    const uint8x16_t lv_raw, const uint8x16_t br_ctx_vec,
    const int (*const lps_cost)[COEFF_BASE_RANGE + 1 + COEFF_BASE_RANGE + 1]) {
  assert(mask != 0);
  const uint64_t br_lo = vgetq_lane_u64(vreinterpretq_u64_u8(br_ctx_vec), 0);
  const uint64_t br_hi = vgetq_lane_u64(vreinterpretq_u64_u8(br_ctx_vec), 1);
  const uint64_t lv_lo = vgetq_lane_u64(vreinterpretq_u64_u8(lv_raw), 0);
  const uint64_t lv_hi = vgetq_lane_u64(vreinterpretq_u64_u8(lv_raw), 1);
  int br_cost = 0;
  do {
    const int lane = txb_ctzll_u64(mask) >> 2;
    const int shift = (lane & 7) << 3;
    const uint64_t lv_word = (lane & 8) ? lv_hi : lv_lo;
    const int lv8 = (int)((lv_word >> shift) & 0xFFU);
    const uint64_t br_word = (lane & 8) ? br_hi : br_lo;
    const int br_ctx = (int)((br_word >> shift) & 0xFFU);
    if (lv8 < 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE) {
      br_cost += lps_cost[br_ctx][lv8 - 1 - NUM_BASE_LEVELS];
    } else {
      const int level = abs(qcoeff[lane]);
      br_cost += get_br_cost(level, lps_cost[br_ctx]);
    }
    mask &= mask - 1;
  } while (mask != 0);
  return br_cost;
}

// Outlined so the common 2D 4x4 vqtbl path keeps minimal register pressure.
static AOM_NOINLINE int cost_coeffs_txb_4x4_vqtbl_1d_neon(
    const tran_low_t *const TXB_RESTRICT qcoeff, const TX_TYPE tx_type,
    const TX_CLASS tx_class, const int dc_sign_ctx,
    const LV_MAP_COEFF_COST *const coeff_costs, const int eob, int cost) {
  assert(tx_class != TX_CLASS_2D);
  assert(eob >= 10 && eob <= 16);
  const int (*const lps_cost)[COEFF_BASE_RANGE + 1 + COEFF_BASE_RANGE + 1] =
      coeff_costs->lps_cost;
  const int (*const base_cost)[8] = coeff_costs->base_cost;

  uint8x16x4_t tbl_lo, tbl_hi;
  if (txb_neon_build_tbl(base_cost, NZ_MAP_CTX_0, NZ_MAP_CTX_5, NZ_MAP_CTX_10,
                         cost, &tbl_lo, &tbl_hi) < 0) {
    return -1;
  }

  const SCAN_ORDER *const scan_order = get_scan(TX_4X4, tx_type);
  const int16_t *const TXB_RESTRICT scan = scan_order->scan;
  const int16_t *const TXB_RESTRICT iscan = scan_order->iscan;

  const uint8x16_t v3 = vdupq_n_u8(3);
  const uint8x16_t v4 = vdupq_n_u8(4);
  const uint32x4_t zeros32 = vdupq_n_u32(0);
  const uint8x16_t lv_raw = txb_load_4x4_levels_neon(qcoeff);
  const uint8x16_t v0 = vminq_u8(lv_raw, v3);

  uint8x16_t sum, po_x4;
  if (tx_class == TX_CLASS_VERT) {
    const uint8x16_t c1 =
        vreinterpretq_u8_u32(vextq_u32(vreinterpretq_u32_u8(v0), zeros32, 1));
    const uint8x16_t r1 = txb_neon_vshr1_u8x16_4x4(v0);
    const uint8x16_t r2 = txb_neon_vshr1_u8x16_4x4(r1);
    const uint8x16_t r3 = txb_neon_vshr1_u8x16_4x4(r2);
    sum = vaddq_u8(vaddq_u8(r1, r2), vaddq_u8(r3, c1));
    po_x4 = vld1q_u8(kTxbNeonPo4Ver);
  } else {
    const uint32x4_t u0 = vreinterpretq_u32_u8(v0);
    const uint8x16_t c1 = vreinterpretq_u8_u32(vextq_u32(u0, zeros32, 1));
    const uint8x16_t c2 = vreinterpretq_u8_u32(vextq_u32(u0, zeros32, 2));
    const uint8x16_t c3 = vreinterpretq_u8_u32(vextq_u32(u0, zeros32, 3));
    const uint8x16_t r1 = txb_neon_vshr1_u8x16_4x4(v0);
    sum = vaddq_u8(r1, vaddq_u8(vaddq_u8(c1, c2), c3));
    po_x4 = vld1q_u8(kTxbNeonPo4Hor0);
  }

  const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
  uint8x16_t lo, hi;
  const uint64_t m = txb_neon_lookup16_raw(
      v0, cnt, po_x4, iscan, vdupq_n_s16((int16_t)(eob - 1)),
      vld1q_u8(kTxbNeonDcMask), v3, &tbl_lo, &tbl_hi, 0, &lo, &hi);
  cost += (int)vaddlvq_u8(lo) + ((int)vaddlvq_u8(hi) << 8);
  if (m != 0) {
    const uint8x16_t lv12 = vminq_u8(lv_raw, vdupq_n_u8(12));
    cost += txb_neon_add_br16_4x4(
        m, qcoeff, lv_raw, txb_4x4_1d_br_ctx_vec(lv12, tx_class), lps_cost);
  }

  {
    const int c = eob - 1;
    const int pos = scan[c];
    const tran_low_t v = qcoeff[pos];
    if (v) {
      const int sign = AOMSIGN(v);
      const int level = (v ^ sign) - sign;
      cost += coeff_costs->base_eob_cost[3][AOMMIN(level, 3) - 1];
      if (level > NUM_BASE_LEVELS) {
        const int ctx = get_br_ctx_eob(pos, 2, tx_class);
        cost += get_br_cost(level, lps_cost[ctx]);
      }
      cost += av1_cost_literal(1);
    }
  }

  const tran_low_t v = qcoeff[0];
  const int dc_ctx = NZ_MAP_CTX_0 + (int)vgetq_lane_u8(cnt, 0);
  const int level = abs(v);
  cost += base_cost[dc_ctx][AOMMIN(level, 3)];
  cost += (v != 0) ? coeff_costs->dc_sign_cost[dc_sign_ctx][v < 0] : 0;
  if (level > NUM_BASE_LEVELS) {
    const int ctx = txb_4x4_dc_br_ctx(lv_raw, tx_class);
    cost += get_br_cost(level, lps_cost[ctx]);
  }
  return cost;
}

// Outlined to keep 4x4 table setup and vqtbl costing out of callers.
static AOM_NOINLINE int cost_coeffs_txb_4x4_vqtbl_neon(
    const tran_low_t *const TXB_RESTRICT qcoeff, const TX_TYPE tx_type,
    const int dc_sign_ctx, const LV_MAP_COEFF_COST *const coeff_costs,
    const int eob, int cost) {
  assert(eob >= 10 && eob <= 16);
  const int (*const lps_cost)[COEFF_BASE_RANGE + 1 + COEFF_BASE_RANGE + 1] =
      coeff_costs->lps_cost;
  const int (*const base_cost)[8] = coeff_costs->base_cost;

  uint8x16x4_t tbl_lo, tbl_hi;
  if (txb_neon_build_tbl(base_cost, TXB_NEON_CTX_2D_NEAR, TXB_NEON_CTX_2D_MID,
                         TXB_NEON_CTX_2D_FAR, cost, &tbl_lo, &tbl_hi) < 0) {
    return -1;
  }

  const SCAN_ORDER *const scan_order = get_scan(TX_4X4, tx_type);
  const int16_t *const TXB_RESTRICT scan = scan_order->scan;
  const int16_t *const TXB_RESTRICT iscan = scan_order->iscan;
  const int pos_last = scan[eob - 1];
  assert(pos_last > 0 && pos_last < 16);

  const uint8x16_t v3 = vdupq_n_u8(3);
  const uint8x16_t v4 = vdupq_n_u8(4);
  const uint32x4_t zeros32 = vdupq_n_u32(0);
  const uint8x16_t lv_raw = txb_load_4x4_levels_neon(qcoeff);
  const uint8x16_t v0 = vminq_u8(lv_raw, v3);

  const uint8x16_t s01 = vaddq_u8(v0, txb_neon_vshr1_u8x16_4x4(v0));
  const uint8x16_t s12 = txb_neon_vshr1_u8x16_4x4(s01);
  const uint8x16_t s01_c1 =
      vreinterpretq_u8_u32(vextq_u32(vreinterpretq_u32_u8(s01), zeros32, 1));
  const uint8x16_t c2 =
      vreinterpretq_u8_u32(vextq_u32(vreinterpretq_u32_u8(v0), zeros32, 2));
  const uint8x16_t sum = vaddq_u8(s12, vaddq_u8(s01_c1, c2));
  const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
  uint8x16_t lo, hi;
  const uint64_t m = txb_neon_lookup16_raw(
      v0, cnt, vld1q_u8(kTxbNeonPo4_2d_sq), iscan,
      vdupq_n_s16((int16_t)(eob - 1)), vld1q_u8(kTxbNeonDcMask), v3, &tbl_lo,
      &tbl_hi, 0, &lo, &hi);
  cost += (int)vaddlvq_u8(lo) + ((int)vaddlvq_u8(hi) << 8);
  if (m != 0) {
    const uint8x16_t lv12 = vminq_u8(lv_raw, vdupq_n_u8(12));
    cost += txb_neon_add_br16_4x4(
        m, qcoeff, lv_raw, txb_4x4_br_ctx_vec(lv12, TX_CLASS_2D), lps_cost);
  }

  {
    const tran_low_t v = qcoeff[pos_last];
    if (v) {
      const int sign = AOMSIGN(v);
      const int level = (v ^ sign) - sign;
      cost += coeff_costs->base_eob_cost[3][AOMMIN(level, 3) - 1];
      if (level > NUM_BASE_LEVELS) {
        // In 4x4 column-major raster order (pos = col * 4 + row), bits 0, 1,
        // 4, 5 (mask 0x33u) mark (row | col) < 2, selecting base ctx 7.
        const int ctx = ((0x33u >> pos_last) & 1u) ? TXB_NEON_BR_CTX_NEAR
                                                   : TXB_NEON_BR_CTX_FAR;
        cost += get_br_cost(level, lps_cost[ctx]);
      }
      cost += av1_cost_literal(1);
    }
  }

  const tran_low_t v = qcoeff[0];
  const int level = abs(v);
  cost += base_cost[0][AOMMIN(level, 3)];
  cost += (v != 0) ? coeff_costs->dc_sign_cost[dc_sign_ctx][v < 0] : 0;
  if (level > NUM_BASE_LEVELS) {
    const int ctx = txb_4x4_dc_br_ctx(lv_raw, TX_CLASS_2D);
    cost += get_br_cost(level, lps_cost[ctx]);
  }
  return cost;
}

// High-eob NEON entry point; av1_txb_init_levels_neon ensures precondition
// levels[padded(p)] == AOMMIN(abs(qcoeff[p]), INT8_MAX) even for 12-bit
// |qcoeff[p]| > INT16_MAX.
static AOM_NOINLINE int cost_coeffs_txb_high_eob_neon(
    const tran_low_t *const TXB_RESTRICT qcoeff, const TX_SIZE tx_size,
    const TX_TYPE tx_type, const TX_CLASS tx_class, const uint32_t meta,
    const int dc_sign_ctx, const LV_MAP_COEFF_COST *const coeff_costs,
    const int eob, const int base_in_cost) {
  const int bhl = txb_info_bhl(meta);
  const int width = get_txb_wide(tx_size);
  const int height = 1 << bhl;
  const SCAN_ORDER *const scan_order = get_scan(tx_size, tx_type);
  const int16_t *const scan = scan_order->scan;
  uint8_t levels_buf[TX_PAD_2D];
  uint8_t *const levels = set_levels(levels_buf, height);

  av1_txb_init_levels_neon(qcoeff, width, height, levels);

  int cost = base_in_cost;
  {
    const int c = eob - 1;
    const int pos = scan[c];
    const tran_low_t v = qcoeff[pos];
    if (v) {
      const int sign = AOMSIGN(v);
      const int level = (v ^ sign) - sign;
      const int coeff_ctx = get_lower_levels_ctx_eob(bhl, width, c);
      cost += coeff_costs->base_eob_cost[coeff_ctx][AOMMIN(level, 3) - 1];
      if (level > NUM_BASE_LEVELS) {
        const int ctx = get_br_ctx_eob(pos, bhl, tx_class);
        cost += get_br_cost(level, coeff_costs->lps_cost[ctx]);
      }
      cost += av1_cost_literal(1);
    }
  }

  int neon_cost;
  if (tx_class != TX_CLASS_2D) {
    neon_cost = cost_coeffs_txb_high_eob_neon_1d(
        qcoeff, scan_order, eob, levels, meta, dc_sign_ctx, coeff_costs, cost);
  } else if (bhl == 5) {
    neon_cost = cost_coeffs_txb_high_eob_neon_bhl5(
        qcoeff, scan_order, eob, levels, meta, dc_sign_ctx, coeff_costs, cost);
  } else {
    neon_cost = cost_coeffs_txb_high_eob_neon_2d(
        qcoeff, scan_order, eob, levels, meta, dc_sign_ctx, coeff_costs, cost);
  }
  if (neon_cost >= 0) return neon_cost;
  return av1_cost_coeffs_txb_coeffs_c(qcoeff, tx_size, tx_type, dc_sign_ctx,
                                      coeff_costs, eob, base_in_cost);
}
#endif  // AOM_ARCH_AARCH64 && !CONFIG_BIG_ENDIAN

int av1_cost_coeffs_txb_coeffs_neon(
    const tran_low_t *const qcoeff, const TX_SIZE tx_size,
    const TX_TYPE tx_type, const int dc_sign_ctx,
    const struct lv_map_coeff_cost *const coeff_costs, const int eob,
    int cost) {
  assert(eob >= 1);
#if AOM_ARCH_AARCH64 && !CONFIG_BIG_ENDIAN
  if (eob <= 3) {
    return av1_cost_coeffs_txb_coeffs_c(qcoeff, tx_size, tx_type, dc_sign_ctx,
                                        coeff_costs, eob, cost);
  }
  const TX_CLASS tx_class = tx_type_to_class[tx_type];
  if (tx_size == TX_4X4) {
    if (eob >= 10) {
      const int neon_cost =
          (tx_class != TX_CLASS_2D)
              ? cost_coeffs_txb_4x4_vqtbl_1d_neon(qcoeff, tx_type, tx_class,
                                                  dc_sign_ctx, coeff_costs, eob,
                                                  cost)
              : cost_coeffs_txb_4x4_vqtbl_neon(qcoeff, tx_type, dc_sign_ctx,
                                               coeff_costs, eob, cost);
      if (neon_cost >= 0) return neon_cost;
    }
    return cost_coeffs_txb_4x4_direct_neon(qcoeff, tx_type, tx_class,
                                           dc_sign_ctx, coeff_costs, eob, cost);
  }
  if (eob > 15) {
    const int bhl = get_txb_bhl(tx_size);
    const int width = get_txb_wide(tx_size);
    uint32_t meta;
    if (txb_neon_high_eob_meta(tx_size, bhl, tx_class, width, eob, &meta)) {
      return cost_coeffs_txb_high_eob_neon(qcoeff, tx_size, tx_type, tx_class,
                                           meta, dc_sign_ctx, coeff_costs, eob,
                                           cost);
    }
  }
#endif  // AOM_ARCH_AARCH64 && !CONFIG_BIG_ENDIAN
  return av1_cost_coeffs_txb_coeffs_c(qcoeff, tx_size, tx_type, dc_sign_ctx,
                                      coeff_costs, eob, cost);
}
