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
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"
#include "config/av1_rtcd.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_ports/mem.h"

#include "av1/common/enums.h"
#include "av1/common/pred_common.h"
#include "av1/common/reconintra.h"

#include "av1/encoder/encodemb.h"
#include "av1/encoder/hybrid_fwd_txfm.h"
#include "av1/encoder/intra_mode_search_utils.h"

typedef int (*hadamard_satd_sub_fn_t)(const uint8_t *src, int src_stride,
                                      const uint8_t *dst, int dst_stride);

// Only aom_subtract_block_sse2 requires 16-byte aligned src and src_stride for
// cols >= 16; AVX2, AVX-512, and NEON all use unaligned loads.
static inline bool subtract_block_needs_aligned_src(void) {
#if HAVE_SSE2 && HAVE_X86_ASM
#if CONFIG_RUNTIME_CPU_DETECT
  return aom_subtract_block == aom_subtract_block_sse2;
#elif !HAVE_AVX2 && !(CONFIG_HIGHWAY && HAVE_AVX512)
  return true;
#else
  return false;
#endif
#else
  return false;
#endif
}

static inline hadamard_satd_sub_fn_t get_hadamard_satd_sub_fn(TX_SIZE tx_size) {
  assert(tx_size <= TX_32X32);
  switch (tx_size) {
    case TX_4X4: return av1_hadamard_satd_4x4_sub;
    case TX_8X8: return av1_hadamard_satd_8x8_sub;
    case TX_16X16: return av1_hadamard_satd_16x16_sub;
    case TX_32X32:
    default: assert(tx_size == TX_32X32); return av1_hadamard_satd_32x32_sub;
  }
}

// Intentionally dispatch through aom_dsp RTCD primitives so non-NEON SIMD
// targets retain SIMD acceleration without separate fused kernels.
int av1_hadamard_satd_4x4_sub_c(const uint8_t *src, int src_stride,
                                const uint8_t *dst, int dst_stride) {
  DECLARE_ALIGNED(16, int16_t, src_diff[16]);
  DECLARE_ALIGNED(16, tran_low_t, coeff[16]);
  aom_subtract_block(4, 4, src_diff, 4, src, src_stride, dst, dst_stride);
  aom_hadamard_4x4(src_diff, 4, coeff);
  return aom_satd(coeff, 16);
}

int av1_hadamard_satd_8x8_sub_c(const uint8_t *src, int src_stride,
                                const uint8_t *dst, int dst_stride) {
  DECLARE_ALIGNED(16, int16_t, src_diff[64]);
  DECLARE_ALIGNED(16, int16_t, lp_coeff[64]);
  aom_subtract_block(8, 8, src_diff, 8, src, src_stride, dst, dst_stride);
  aom_hadamard_lp_8x8(src_diff, 8, lp_coeff);
  return aom_satd_lp(lp_coeff, 64);
}

int av1_hadamard_satd_16x16_sub_c(const uint8_t *src, int src_stride,
                                  const uint8_t *dst, int dst_stride) {
  // aom_subtract_block_avx2 uses aligned 256-bit stores on src_diff.
  DECLARE_ALIGNED(32, int16_t, src_diff[256]);
  DECLARE_ALIGNED(16, int16_t, lp_coeff[256]);
  if (!subtract_block_needs_aligned_src() ||
      (((uintptr_t)src & (uintptr_t)15) == 0 &&
       ((unsigned int)src_stride & 15u) == 0)) {
    aom_subtract_block(16, 16, src_diff, 16, src, src_stride, dst, dst_stride);
  } else {
    aom_subtract_block_c(16, 16, src_diff, 16, src, src_stride, dst,
                         dst_stride);
  }
  aom_hadamard_lp_16x16(src_diff, 16, lp_coeff);
  return aom_satd_lp(lp_coeff, 256);
}

int av1_hadamard_satd_32x32_sub_c(const uint8_t *src, int src_stride,
                                  const uint8_t *dst, int dst_stride) {
  DECLARE_ALIGNED(32, int16_t, src_diff[256]);
  DECLARE_ALIGNED(16, int16_t, lp_coeff[1024]);
  const bool use_aligned_sub = !subtract_block_needs_aligned_src() ||
                               (((uintptr_t)src & (uintptr_t)15) == 0 &&
                                ((unsigned int)src_stride & 15u) == 0);
  for (int q = 0; q < 4; ++q) {
    const ptrdiff_t row_off = (q >> 1) * 16;
    const ptrdiff_t col_off = (q & 1) * 16;
    const uint8_t *const src_q =
        src + row_off * (ptrdiff_t)src_stride + col_off;
    const uint8_t *const dst_q =
        dst + row_off * (ptrdiff_t)dst_stride + col_off;
    if (use_aligned_sub) {
      aom_subtract_block(16, 16, src_diff, 16, src_q, src_stride, dst_q,
                         dst_stride);
    } else {
      aom_subtract_block_c(16, 16, src_diff, 16, src_q, src_stride, dst_q,
                           dst_stride);
    }
    aom_hadamard_lp_16x16(src_diff, 16, lp_coeff + q * 256);
  }
  int satd = 0;
  for (int i = 0; i < 256; ++i) {
    const int a0 = lp_coeff[i];
    const int a1 = lp_coeff[i + 256];
    const int a2 = lp_coeff[i + 512];
    const int a3 = lp_coeff[i + 768];
    const int b0 = (a0 + a1) >> 2;
    const int b1 = (a0 - a1) >> 2;
    const int b2 = (a2 + a3) >> 2;
    const int b3 = (a2 - a3) >> 2;
    satd += abs(b0 + b2) + abs(b1 + b3) + abs(b0 - b2) + abs(b1 - b3);
  }
  return satd;
}

int av1_quick_sub_hadamard_satd_lowbd(const uint8_t *src, int src_stride,
                                      const uint8_t *dst, int dst_stride,
                                      TX_SIZE tx_size) {
  assert(tx_size <= TX_32X32);
  switch (tx_size) {
    case TX_4X4:
      return av1_hadamard_satd_4x4_sub(src, src_stride, dst, dst_stride);
    case TX_8X8:
      return av1_hadamard_satd_8x8_sub(src, src_stride, dst, dst_stride);
    case TX_16X16:
      return av1_hadamard_satd_16x16_sub(src, src_stride, dst, dst_stride);
    case TX_32X32:
    default:
      assert(tx_size == TX_32X32);
      return av1_hadamard_satd_32x32_sub(src, src_stride, dst, dst_stride);
  }
}

int64_t av1_intra_model_rd_slow(const AV1_COMMON *cm, MACROBLOCK *const x,
                                int plane, BLOCK_SIZE plane_bsize,
                                TX_SIZE tx_size, int use_hadamard,
                                bool need_border_pad) {
  MACROBLOCKD *const xd = &x->e_mbd;
  const struct macroblock_plane *const p = &x->plane[plane];
  const struct macroblockd_plane *const pd = &xd->plane[plane];
  const uint8_t *const src_buf = p->src.buf;
  const int src_stride = p->src.stride;
  const uint8_t *const dst_buf = pd->dst.buf;
  const int dst_stride = pd->dst.stride;
  const int stepr = tx_size_high_unit[tx_size];
  const int stepc = tx_size_wide_unit[tx_size];
  const int max_blocks_wide = max_block_wide(xd, plane_bsize, plane);
  const int max_blocks_high = max_block_high(xd, plane_bsize, plane);
  const bool is_hbd = is_cur_buf_hbd(xd);
  int64_t satd_cost = 0;

  if (av1_has_fused_hadamard_satd_sub() && use_hadamard && !need_border_pad &&
      !is_hbd) {
    const hadamard_satd_sub_fn_t hadamard_satd_sub_fn =
        get_hadamard_satd_sub_fn(tx_size);
    for (int row = 0; row < max_blocks_high; row += stepr) {
      for (int col = 0; col < max_blocks_wide; col += stepc) {
        av1_predict_intra_block_facade(cm, xd, plane, col, row, tx_size);
        satd_cost += hadamard_satd_sub_fn(
            src_buf + (((row * src_stride) + col) << 2), src_stride,
            dst_buf + (((row * dst_stride) + col) << 2), dst_stride);
      }
    }
    return satd_cost;
  }

  // Here we use p->src_diff and p->coeff as temporary buffers for
  // prediction residue and transform coefficients. The buffers are only
  // used in this for loop, therefore we don't need to properly add offset
  // to the buffers.
  const BitDepthInfo bd_info = get_bit_depth_info(xd);
  const int txbw = tx_size_wide[tx_size];
  const int txbh = tx_size_high[tx_size];
  int16_t *const src_diff = p->src_diff;
  tran_low_t *const coeff = p->coeff;
  const int num_coeffs = tx_size_2d[tx_size];
  const bool use_lp_hadamard =
      use_hadamard && !is_hbd && (tx_size == TX_8X8 || tx_size == TX_16X16);
  // Prediction.
  for (int row = 0; row < max_blocks_high; row += stepr) {
    for (int col = 0; col < max_blocks_wide; col += stepc) {
      av1_predict_intra_block_facade(cm, xd, plane, col, row, tx_size);
      av1_subtract_block(
          x, txbh, txbw, src_diff, txbw,
          src_buf + (((row * src_stride) + col) << 2), src_stride,
          dst_buf + (((row * dst_stride) + col) << 2), dst_stride, plane,
          plane_bsize, col, row, DCT_DCT, need_border_pad);
      if (use_lp_hadamard) {
        int16_t *const lp_coeff = (int16_t *)coeff;
        if (tx_size == TX_8X8) {
          aom_hadamard_lp_8x8(src_diff, txbw, lp_coeff);
        } else {
          aom_hadamard_lp_16x16(src_diff, txbw, lp_coeff);
        }
        satd_cost += aom_satd_lp(lp_coeff, num_coeffs);
      } else {
        av1_quick_txfm(use_hadamard, tx_size, bd_info, src_diff, txbw, coeff);
        satd_cost += aom_satd(coeff, num_coeffs);
      }
    }
  }
  return satd_cost;
}
