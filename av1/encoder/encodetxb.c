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

#include "av1/encoder/encodetxb.h"

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "config/av1_rtcd.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_dsp/prob.h"
#include "aom_ports/bitops.h"
#include "aom_ports/mem.h"
#if CONFIG_BITSTREAM_DEBUG
#include "aom_util/debug_util.h"
#endif  // CONFIG_BITSTREAM_DEBUG
#include "av1/common/blockd.h"
#include "av1/common/idct.h"
#include "av1/common/pred_common.h"
#include "av1/common/scan.h"
#include "av1/encoder/bitstream.h"
#include "av1/encoder/cost.h"
#include "av1/encoder/encodeframe.h"
#include "av1/encoder/encoder_utils.h"
#include "av1/encoder/hash.h"
#include "av1/encoder/rdopt.h"
#include "av1/encoder/tokenize.h"

enum { kMaxCodedTxbSquare = 32 * 32 };
static_assert(COEFF_BASE_RANGE % (BR_CDF_SIZE - 1) == 0, "");

void av1_alloc_txb_buf(AV1_COMP *cpi) {
  AV1_COMMON *cm = &cpi->common;
  CoeffBufferPool *coeff_buf_pool = &cpi->coeff_buffer_pool;
  int mi_rows = cm->mi_params.mi_rows;
  int mi_cols = cm->mi_params.mi_cols;
  if (cpi->oxcf.frm_dim_cfg.forced_max_frame_width) {
    mi_cols = size_in_mi(cpi->oxcf.frm_dim_cfg.forced_max_frame_width);
  }
  if (cpi->oxcf.frm_dim_cfg.forced_max_frame_height) {
    mi_rows = size_in_mi(cpi->oxcf.frm_dim_cfg.forced_max_frame_height);
  }
  const int num_sb_rows =
      CEIL_POWER_OF_TWO(mi_rows, cm->seq_params->mib_size_log2);
  const int num_sb_cols =
      CEIL_POWER_OF_TWO(mi_cols, cm->seq_params->mib_size_log2);
  const int size = num_sb_rows * num_sb_cols;
  const int num_planes = av1_num_planes(cm);
  const int subsampling_x = cm->seq_params->subsampling_x;
  const int subsampling_y = cm->seq_params->subsampling_y;
  const int luma_max_sb_square =
      1 << num_pels_log2_lookup[cm->seq_params->sb_size];
  const int chroma_max_sb_square =
      luma_max_sb_square >> (subsampling_x + subsampling_y);
  const int total_max_sb_square =
      (luma_max_sb_square + (num_planes - 1) * chroma_max_sb_square);
  if ((size_t)size > SIZE_MAX / (size_t)total_max_sb_square) {
    aom_internal_error(cm->error, AOM_CODEC_ERROR,
                       "A multiplication would overflow size_t");
  }
  const size_t num_tcoeffs = (size_t)size * (size_t)total_max_sb_square;
  const int txb_unit_size = TX_SIZE_W_MIN * TX_SIZE_H_MIN;

  av1_free_txb_buf(cpi);
  // TODO(jingning): This should be further reduced.
  CHECK_MEM_ERROR(cm, cpi->coeff_buffer_base,
                  aom_malloc(sizeof(*cpi->coeff_buffer_base) * size));
  cpi->coeff_buffer_stride = num_sb_cols;
  if (sizeof(*coeff_buf_pool->tcoeff) > SIZE_MAX / num_tcoeffs) {
    aom_internal_error(cm->error, AOM_CODEC_ERROR,
                       "A multiplication would overflow size_t");
  }
  CHECK_MEM_ERROR(
      cm, coeff_buf_pool->tcoeff,
      aom_memalign(32, sizeof(*coeff_buf_pool->tcoeff) * num_tcoeffs));
  if (sizeof(*coeff_buf_pool->eobs) > SIZE_MAX / num_tcoeffs) {
    aom_internal_error(cm->error, AOM_CODEC_ERROR,
                       "A multiplication would overflow size_t");
  }
  CHECK_MEM_ERROR(
      cm, coeff_buf_pool->eobs,
      aom_malloc(sizeof(*coeff_buf_pool->eobs) * num_tcoeffs / txb_unit_size));
  if (sizeof(*coeff_buf_pool->entropy_ctx) > SIZE_MAX / num_tcoeffs) {
    aom_internal_error(cm->error, AOM_CODEC_ERROR,
                       "A multiplication would overflow size_t");
  }
  CHECK_MEM_ERROR(cm, coeff_buf_pool->entropy_ctx,
                  aom_malloc(sizeof(*coeff_buf_pool->entropy_ctx) *
                             num_tcoeffs / txb_unit_size));

  tran_low_t *tcoeff_ptr = coeff_buf_pool->tcoeff;
  uint16_t *eob_ptr = coeff_buf_pool->eobs;
  uint8_t *entropy_ctx_ptr = coeff_buf_pool->entropy_ctx;
  for (int i = 0; i < size; i++) {
    for (int plane = 0; plane < num_planes; plane++) {
      const int max_sb_square =
          (plane == AOM_PLANE_Y) ? luma_max_sb_square : chroma_max_sb_square;
      cpi->coeff_buffer_base[i].tcoeff[plane] = tcoeff_ptr;
      cpi->coeff_buffer_base[i].eobs[plane] = eob_ptr;
      cpi->coeff_buffer_base[i].entropy_ctx[plane] = entropy_ctx_ptr;
      tcoeff_ptr += max_sb_square;
      eob_ptr += max_sb_square / txb_unit_size;
      entropy_ctx_ptr += max_sb_square / txb_unit_size;
    }
  }
}

void av1_free_txb_buf(AV1_COMP *cpi) {
  CoeffBufferPool *coeff_buf_pool = &cpi->coeff_buffer_pool;
  aom_free(cpi->coeff_buffer_base);
  cpi->coeff_buffer_base = NULL;
  cpi->coeff_buffer_stride = 0;
  aom_free(coeff_buf_pool->tcoeff);
  coeff_buf_pool->tcoeff = NULL;
  aom_free(coeff_buf_pool->eobs);
  coeff_buf_pool->eobs = NULL;
  aom_free(coeff_buf_pool->entropy_ctx);
  coeff_buf_pool->entropy_ctx = NULL;
}

// Escape coding (level > 14) is cold; keeping it outlined prevents spill bloat
// in the hot coefficient loops while passing ec state by value.
static AOM_NOINLINE od_ec_enc_state write_golomb(aom_writer *w,
                                                 od_ec_enc_state st,
                                                 int level) {
  assert(level >= 0);
  const unsigned int x = (unsigned int)level + 1;
  const int length = get_msb(x) + 1;
  assert(length > 0);

  for (int i = 0; i < length - 1; ++i) aom_write_bit_state(w, &st, 0);

  int i = length;
  do {
    --i;
    aom_write_bit_state(w, &st, (int)((x >> i) & 0x01u));
  } while (i != 0);
  return st;
}

static AOM_FORCE_INLINE void write_cdf_state_no_update(aom_writer *w,
                                                       od_ec_enc_state *s,
                                                       int symb,
                                                       const aom_cdf_prob *cdf,
                                                       int nsymbs) {
#if CONFIG_BITSTREAM_DEBUG
  bitstream_queue_push(symb, cdf, nsymbs);
#endif
  od_ec_encode_cdf_q15_state(&w->ec, s, symb, cdf, nsymbs);
}

// Isolate multi-symbol base-range tail (level >= 6) off coeff loops.
static AOM_NOINLINE od_ec_enc_state
write_coeff_br_tail(aom_writer *w, od_ec_enc_state st, aom_cdf_prob *cdf,
                    int base_range, const int allow_update_cdf) {
  assert(base_range >= BR_CDF_SIZE - 1);
  int idx = BR_CDF_SIZE - 1;
  do {
    const int k = AOMMIN(base_range - idx, BR_CDF_SIZE - 1);
    write_cdf_state_no_update(w, &st, k, cdf, BR_CDF_SIZE);
    if (allow_update_cdf) update_cdf(cdf, (int8_t)k, BR_CDF_SIZE);
    if (k < BR_CDF_SIZE - 1) break;
    idx += BR_CDF_SIZE - 1;
  } while (idx != COEFF_BASE_RANGE);
  return st;
}

static AOM_FORCE_INLINE void write_coeff_br(aom_writer *w, od_ec_enc_state *st,
                                            aom_cdf_prob *cdf, int level,
                                            const int allow_update_cdf) {
  const int base_range = level - 1 - NUM_BASE_LEVELS;
  const int k = AOMMIN(base_range, BR_CDF_SIZE - 1);
  write_cdf_state_no_update(w, st, k, cdf, BR_CDF_SIZE);
  if (allow_update_cdf) update_cdf(cdf, (int8_t)k, BR_CDF_SIZE);
  if (base_range >= BR_CDF_SIZE - 1) {
    *st = write_coeff_br_tail(w, *st, cdf, base_range, allow_update_cdf);
  }
}

static AOM_FORCE_INLINE aom_cdf_prob *get_eob_cdf(FRAME_CONTEXT *ec_ctx,
                                                  PLANE_TYPE plane_type,
                                                  int eob_multi_size,
                                                  int eob_multi_ctx,
                                                  int *eob_nsymbs) {
  switch (eob_multi_size) {
    case 0:
      *eob_nsymbs = 5;
      return ec_ctx->eob_flag_cdf16[plane_type][eob_multi_ctx];
    case 1:
      *eob_nsymbs = 6;
      return ec_ctx->eob_flag_cdf32[plane_type][eob_multi_ctx];
    case 2:
      *eob_nsymbs = 7;
      return ec_ctx->eob_flag_cdf64[plane_type][eob_multi_ctx];
    case 3:
      *eob_nsymbs = 8;
      return ec_ctx->eob_flag_cdf128[plane_type][eob_multi_ctx];
    case 4:
      *eob_nsymbs = 9;
      return ec_ctx->eob_flag_cdf256[plane_type][eob_multi_ctx];
    case 5:
      *eob_nsymbs = 10;
      return ec_ctx->eob_flag_cdf512[plane_type][eob_multi_ctx];
    default:
      assert(eob_multi_size == 6);
      *eob_nsymbs = 11;
      return ec_ctx->eob_flag_cdf1024[plane_type][eob_multi_ctx];
  }
}

int av1_get_eob_pos_token(const int eob, int *const extra) {
  if (eob < 3) {
    *extra = 0;
    return eob;
  }
  // For eob >= 3, eob groups double in width starting at 3, so token index is
  // floor(log2(eob - 1)) + 2 and extra is the offset within that group.
  const int d = eob - 1;
  const int k = get_msb(d);
  *extra = d - (1 << k);
  return k + 2;
}

#if CONFIG_ENTROPY_STATS
static void update_eob_context(int cdf_idx, int eob, TX_SIZE tx_size,
                               TX_CLASS tx_class, PLANE_TYPE plane,
                               FRAME_CONTEXT *ec_ctx, FRAME_COUNTS *counts,
                               uint8_t allow_update_cdf) {
#else
static void update_eob_context(int eob, TX_SIZE tx_size, TX_CLASS tx_class,
                               PLANE_TYPE plane, FRAME_CONTEXT *ec_ctx,
                               uint8_t allow_update_cdf) {
#endif
  int eob_extra;
  const int eob_pt = av1_get_eob_pos_token(eob, &eob_extra);
  TX_SIZE txs_ctx = get_txsize_entropy_ctx(tx_size);

  const int eob_multi_size = txsize_log2_minus4[tx_size];
  const int eob_multi_ctx = (tx_class == TX_CLASS_2D) ? 0 : 1;

  switch (eob_multi_size) {
    case 0:
#if CONFIG_ENTROPY_STATS
      ++counts->eob_multi16[cdf_idx][plane][eob_multi_ctx][eob_pt - 1];
#endif
      if (allow_update_cdf) {
        update_cdf(ec_ctx->eob_flag_cdf16[plane][eob_multi_ctx],
                   (int8_t)(eob_pt - 1), 5);
      }
      break;
    case 1:
#if CONFIG_ENTROPY_STATS
      ++counts->eob_multi32[cdf_idx][plane][eob_multi_ctx][eob_pt - 1];
#endif
      if (allow_update_cdf) {
        update_cdf(ec_ctx->eob_flag_cdf32[plane][eob_multi_ctx],
                   (int8_t)(eob_pt - 1), 6);
      }
      break;
    case 2:
#if CONFIG_ENTROPY_STATS
      ++counts->eob_multi64[cdf_idx][plane][eob_multi_ctx][eob_pt - 1];
#endif
      if (allow_update_cdf) {
        update_cdf(ec_ctx->eob_flag_cdf64[plane][eob_multi_ctx],
                   (int8_t)(eob_pt - 1), 7);
      }
      break;
    case 3:
#if CONFIG_ENTROPY_STATS
      ++counts->eob_multi128[cdf_idx][plane][eob_multi_ctx][eob_pt - 1];
#endif
      if (allow_update_cdf) {
        update_cdf(ec_ctx->eob_flag_cdf128[plane][eob_multi_ctx],
                   (int8_t)(eob_pt - 1), 8);
      }
      break;
    case 4:
#if CONFIG_ENTROPY_STATS
      ++counts->eob_multi256[cdf_idx][plane][eob_multi_ctx][eob_pt - 1];
#endif
      if (allow_update_cdf) {
        update_cdf(ec_ctx->eob_flag_cdf256[plane][eob_multi_ctx],
                   (int8_t)(eob_pt - 1), 9);
      }
      break;
    case 5:
#if CONFIG_ENTROPY_STATS
      ++counts->eob_multi512[cdf_idx][plane][eob_multi_ctx][eob_pt - 1];
#endif
      if (allow_update_cdf) {
        update_cdf(ec_ctx->eob_flag_cdf512[plane][eob_multi_ctx],
                   (int8_t)(eob_pt - 1), 10);
      }
      break;
    case 6:
    default: assert(eob_multi_size == 6);
#if CONFIG_ENTROPY_STATS
      ++counts->eob_multi1024[cdf_idx][plane][eob_multi_ctx][eob_pt - 1];
#endif
      if (allow_update_cdf) {
        update_cdf(ec_ctx->eob_flag_cdf1024[plane][eob_multi_ctx],
                   (int8_t)(eob_pt - 1), 11);
      }
      break;
  }

  if (av1_eob_offset_bits[eob_pt] > 0) {
    int eob_ctx = eob_pt - 3;
    int eob_shift = av1_eob_offset_bits[eob_pt] - 1;
    int bit = (eob_extra & (1 << eob_shift)) ? 1 : 0;
#if CONFIG_ENTROPY_STATS
    counts->eob_extra[cdf_idx][txs_ctx][plane][eob_pt][bit]++;
#endif  // CONFIG_ENTROPY_STATS
    if (allow_update_cdf) {
      update_cdf(ec_ctx->eob_extra_cdf[txs_ctx][plane][eob_ctx], (int8_t)bit,
                 2);
    }
  }
}

#if !CONFIG_ENTROPY_STATS
static inline void update_eob_cdf_pt0(FRAME_CONTEXT *ec_ctx, PLANE_TYPE plane,
                                      int eob_multi_size, int eob_multi_ctx) {
  switch (eob_multi_size) {
    case 0:
      update_cdf(ec_ctx->eob_flag_cdf16[plane][eob_multi_ctx], 0, 5);
      break;
    case 1:
      update_cdf(ec_ctx->eob_flag_cdf32[plane][eob_multi_ctx], 0, 6);
      break;
    case 2:
      update_cdf(ec_ctx->eob_flag_cdf64[plane][eob_multi_ctx], 0, 7);
      break;
    case 3:
      update_cdf(ec_ctx->eob_flag_cdf128[plane][eob_multi_ctx], 0, 8);
      break;
    case 4:
      update_cdf(ec_ctx->eob_flag_cdf256[plane][eob_multi_ctx], 0, 9);
      break;
    case 5:
      update_cdf(ec_ctx->eob_flag_cdf512[plane][eob_multi_ctx], 0, 10);
      break;
    case 6:
    default:
      assert(eob_multi_size == 6);
      update_cdf(ec_ctx->eob_flag_cdf1024[plane][eob_multi_ctx], 0, 11);
      break;
  }
}
#endif

static inline int get_nz_map_ctx(const uint8_t *const levels,
                                 const int coeff_idx, const int bhl,
                                 const int width, const int scan_idx,
                                 const int is_eob, const TX_SIZE tx_size,
                                 const TX_CLASS tx_class) {
  if (is_eob) return get_lower_levels_ctx_eob(bhl, width, scan_idx);
  const int stats =
      get_nz_mag(levels + get_padded_idx(coeff_idx, bhl), bhl, tx_class);
  return get_nz_map_ctx_from_stats(stats, coeff_idx, bhl, tx_size, tx_class);
}

void av1_txb_init_levels_c(const tran_low_t *const coeff, const int width,
                           const int height, uint8_t *const levels) {
  const int stride = height + TX_PAD_HOR;
  uint8_t *ls = levels;

  memset(levels + stride * width, 0,
         sizeof(*levels) * (TX_PAD_BOTTOM * stride + TX_PAD_END));

  for (int i = 0; i < width; i++) {
    for (int j = 0; j < height; j++) {
      *ls++ = (uint8_t)clamp(abs(coeff[i * height + j]), 0, INT8_MAX);
    }
    for (int j = 0; j < TX_PAD_HOR; j++) {
      *ls++ = 0;
    }
  }
}

void av1_get_nz_map_contexts_c(const uint8_t *const levels,
                               const int16_t *const scan, const int eob,
                               const TX_SIZE tx_size, const TX_CLASS tx_class,
                               int8_t *const coeff_contexts) {
  const int bhl = get_txb_bhl(tx_size);
  const int width = get_txb_wide(tx_size);
  for (int i = 0; i < eob; ++i) {
    const int pos = scan[i];
    coeff_contexts[pos] = get_nz_map_ctx(levels, pos, bhl, width, i,
                                         i == eob - 1, tx_size, tx_class);
  }
}

// Keep ~7 KB stack buffers (levels_buf, coeff_contexts, nz_coeffs) off
// write_coeffs_txb_nz when handling eob == 1.
static AOM_NOINLINE void write_coeffs_txb_high(FRAME_CONTEXT *ec_ctx,
                                               aom_writer *w,
                                               const tran_low_t *tcoeff,
                                               TX_SIZE tx_size, TX_TYPE tx_type,
                                               PLANE_TYPE plane_type, int eob,
                                               int dc_sign_ctx) {
  const TX_CLASS tx_class = tx_type_to_class[tx_type];
  const int width = get_txb_wide(tx_size);
  const int height = get_txb_high(tx_size);
  assert(width * height <= kMaxCodedTxbSquare);
  const int bhl = get_txb_bhl(tx_size);
  const SCAN_ORDER *const scan_order = get_scan(tx_size, tx_type);
  const int16_t *const scan = scan_order->scan;

  uint8_t levels_buf[TX_PAD_2D];
  uint8_t *const levels = set_levels(levels_buf, height);
  DECLARE_ALIGNED(16, int8_t, coeff_contexts[kMaxCodedTxbSquare]);
  av1_txb_init_levels(tcoeff, width, height, levels);
  av1_get_nz_map_contexts(levels, scan, eob, tx_size, tx_class, coeff_contexts);

  tran_low_t nz_coeffs[kMaxCodedTxbSquare];
  const int allow_update_cdf = w->allow_update_cdf;
  const TX_SIZE txs_ctx = get_txsize_entropy_ctx(tx_size);
  const int eob_multi_size = txsize_log2_minus4[tx_size];
  const int eob_multi_ctx = (tx_class == TX_CLASS_2D) ? 0 : 1;
  int eob_extra;
  const int eob_pt = av1_get_eob_pos_token(eob, &eob_extra);
  int eob_nsymbs;
  aom_cdf_prob *const eob_cdf = get_eob_cdf(ec_ctx, plane_type, eob_multi_size,
                                            eob_multi_ctx, &eob_nsymbs);
  aom_cdf_prob(*const base_cdf)[CDF_SIZE(4)] =
      ec_ctx->coeff_base_cdf[txs_ctx][plane_type];
  aom_cdf_prob(*const br_cdf)[CDF_SIZE(BR_CDF_SIZE)] =
      ec_ctx->coeff_br_cdf[AOMMIN(txs_ctx, TX_32X32)][plane_type];
  assert(eob > 1 && eob <= av1_get_max_eob(tx_size));

  od_ec_enc_state st = od_ec_enc_get_state(&w->ec);
  int num_nz = 0;

  write_cdf_state_no_update(w, &st, eob_pt - 1, eob_cdf, eob_nsymbs);
  if (allow_update_cdf) update_cdf(eob_cdf, (int8_t)(eob_pt - 1), eob_nsymbs);

  const int eob_offset_bits = av1_eob_offset_bits[eob_pt];
  if (eob_offset_bits > 0) {
    const int eob_ctx = eob_pt - 3;
    int eob_shift = eob_offset_bits - 1;
    int bit = (eob_extra & (1 << eob_shift)) ? 1 : 0;
    aom_cdf_prob *const eob_extra_cdf =
        ec_ctx->eob_extra_cdf[txs_ctx][plane_type][eob_ctx];
    write_cdf_state_no_update(w, &st, bit, eob_extra_cdf, 2);
    if (allow_update_cdf) update_cdf(eob_extra_cdf, (int8_t)bit, 2);
    for (int i = 1; i < eob_offset_bits; i++) {
      eob_shift = eob_offset_bits - 1 - i;
      bit = (eob_extra & (1 << eob_shift)) ? 1 : 0;
      aom_write_bit_state(w, &st, bit);
    }
  }

  // The last coefficient is never 0 and has its own cdf.
  {
    const int pos = scan[eob - 1];
    const tran_low_t v = tcoeff[pos];
    assert(v != 0);
    const tran_low_t level = abs(v);
    nz_coeffs[num_nz++] = v;
    aom_cdf_prob *const eob_base_cdf =
        ec_ctx->coeff_base_eob_cdf[txs_ctx][plane_type][coeff_contexts[pos]];
    const int symb = AOMMIN(level, 3) - 1;
    write_cdf_state_no_update(w, &st, symb, eob_base_cdf, 3);
    if (allow_update_cdf) update_cdf(eob_base_cdf, (int8_t)symb, 3);
    if (level > NUM_BASE_LEVELS) {
      write_coeff_br(w, &st, br_cdf[get_br_ctx_eob(pos, bhl, tx_class)], level,
                     allow_update_cdf);
    }
  }

  int c = eob - 1;
  do {
    --c;
    const int pos = scan[c];
    const tran_low_t v = tcoeff[pos];
    const tran_low_t level = abs(v);
    nz_coeffs[num_nz] = v;
    num_nz += (v != 0);
    aom_cdf_prob *const cdf = base_cdf[coeff_contexts[pos]];
    const int symb = AOMMIN(level, 3);
    write_cdf_state_no_update(w, &st, symb, cdf, 4);
    if (allow_update_cdf) update_cdf(cdf, (int8_t)symb, 4);
    if (level > NUM_BASE_LEVELS) {
      write_coeff_br(w, &st, br_cdf[get_br_ctx(levels, pos, bhl, tx_class)],
                     level, allow_update_cdf);
    }
  } while (c != 0);

  // Code all signs in the transform block, starting with the sign of DC (if
  // applicable). nz_coeffs holds them in the reverse order.
  int i = num_nz - 1;
  if (tcoeff[scan[0]] != 0) {
    const tran_low_t v = nz_coeffs[i--];
    const tran_low_t level = abs(v);
    aom_cdf_prob *const dc_cdf = ec_ctx->dc_sign_cdf[plane_type][dc_sign_ctx];
    write_cdf_state_no_update(w, &st, v < 0, dc_cdf, 2);
    if (allow_update_cdf) update_cdf(dc_cdf, (int8_t)(v < 0), 2);
    if (level > COEFF_BASE_RANGE + NUM_BASE_LEVELS)
      st = write_golomb(w, st, level - COEFF_BASE_RANGE - 1 - NUM_BASE_LEVELS);
  }
  for (; i >= 0; --i) {
    const tran_low_t v = nz_coeffs[i];
    const tran_low_t level = abs(v);
    aom_write_bit_state(w, &st, v < 0);
    if (level > COEFF_BASE_RANGE + NUM_BASE_LEVELS)
      st = write_golomb(w, st, level - COEFF_BASE_RANGE - 1 - NUM_BASE_LEVELS);
  }
  od_ec_enc_set_state(&w->ec, &st);
}

static void write_coeffs_txb_1(FRAME_CONTEXT *ec_ctx, aom_writer *w,
                               tran_low_t v0, TX_SIZE txs_ctx,
                               PLANE_TYPE plane_type, int dc_sign_ctx,
                               TX_SIZE tx_size, TX_TYPE tx_type) {
  assert(v0 != 0);
  const TX_CLASS tx_class = tx_type_to_class[tx_type];
  const int eob_multi_size = txsize_log2_minus4[tx_size];
  const int eob_multi_ctx = (tx_class == TX_CLASS_2D) ? 0 : 1;
  int eob_nsymbs;
  aom_cdf_prob *const eob_cdf = get_eob_cdf(ec_ctx, plane_type, eob_multi_size,
                                            eob_multi_ctx, &eob_nsymbs);
  aom_cdf_prob *const eob_base_cdf =
      ec_ctx->coeff_base_eob_cdf[txs_ctx][plane_type][0];
  aom_cdf_prob(*const br_cdf)[CDF_SIZE(BR_CDF_SIZE)] =
      ec_ctx->coeff_br_cdf[AOMMIN(txs_ctx, TX_32X32)][plane_type];
  const uint8_t allow_update_cdf = w->allow_update_cdf;
  const tran_low_t level0 = abs(v0);
  const int symb0 = AOMMIN(level0, 3) - 1;
  od_ec_enc_state st = od_ec_enc_get_state(&w->ec);
  write_cdf_state_no_update(w, &st, 0, eob_cdf, eob_nsymbs);
  if (allow_update_cdf) update_cdf(eob_cdf, 0, eob_nsymbs);
  write_cdf_state_no_update(w, &st, symb0, eob_base_cdf, 3);
  if (allow_update_cdf) update_cdf(eob_base_cdf, (int8_t)symb0, 3);
  if (level0 > NUM_BASE_LEVELS) {
    write_coeff_br(w, &st, br_cdf[0], level0, allow_update_cdf);
  }
  aom_cdf_prob *const dc_cdf = ec_ctx->dc_sign_cdf[plane_type][dc_sign_ctx];
  write_cdf_state_no_update(w, &st, v0 < 0, dc_cdf, 2);
  if (allow_update_cdf) update_cdf(dc_cdf, (int8_t)(v0 < 0), 2);
  if (level0 > COEFF_BASE_RANGE + NUM_BASE_LEVELS) {
    st = write_golomb(w, st, level0 - COEFF_BASE_RANGE - 1 - NUM_BASE_LEVELS);
  }
  od_ec_enc_set_state(&w->ec, &st);
}

static AOM_FORCE_INLINE void write_txb_skip_symbol(aom_writer *w, int is_skip,
                                                   aom_cdf_prob *skip_cdf) {
  od_ec_enc_state st = od_ec_enc_get_state(&w->ec);
  write_cdf_state_no_update(w, &st, is_skip, skip_cdf, 2);
  od_ec_enc_set_state(&w->ec, &st);
  if (w->allow_update_cdf) update_cdf(skip_cdf, (int8_t)is_skip, 2);
}

// Isolate non-zero write setup so frequent eob == 0 skips exit early.
static AOM_NOINLINE void write_coeffs_txb_nz(const AV1_COMMON *const cm,
                                             MACROBLOCK *const x, aom_writer *w,
                                             int blk_row, int blk_col,
                                             int plane, int block,
                                             TX_SIZE tx_size) {
  MACROBLOCKD *const xd = &x->e_mbd;
  const CB_COEFF_BUFFER *const cb_coef_buff = x->cb_coef_buff;
  const PLANE_TYPE plane_type = get_plane_type(plane);
  const int cb_offset = x->mbmi_ext_frame->cb_offset[plane_type];
  const int txb_offset = cb_offset / (TX_SIZE_W_MIN * TX_SIZE_H_MIN);
  const uint16_t eob = (cb_coef_buff->eobs[plane] + txb_offset)[block];
  const uint8_t ent_ctx =
      (cb_coef_buff->entropy_ctx[plane] + txb_offset)[block];
  const int txb_skip_ctx = ent_ctx & TXB_SKIP_CTX_MASK;
  const TX_SIZE txs_ctx = get_txsize_entropy_ctx(tx_size);
  FRAME_CONTEXT *const ec_ctx = xd->tile_ctx;
  aom_cdf_prob *const skip_cdf = ec_ctx->txb_skip_cdf[txs_ctx][txb_skip_ctx];
  write_txb_skip_symbol(w, 0, skip_cdf);

  const TX_TYPE tx_type =
      av1_get_tx_type(xd, plane_type, blk_row, blk_col, tx_size,
                      cm->features.reduced_tx_set_used);
  // Only y plane's tx_type is transmitted
  if (plane == 0) {
    av1_write_tx_type(cm, xd, tx_type, tx_size, w);
  }

  const tran_low_t *const tcoeff =
      cb_coef_buff->tcoeff[plane] + cb_offset + BLOCK_OFFSET(block);
  const int dc_sign_ctx = (ent_ctx >> DC_SIGN_CTX_SHIFT) & DC_SIGN_CTX_MASK;

  if (eob == 1) {
    write_coeffs_txb_1(ec_ctx, w, tcoeff[0], txs_ctx, plane_type, dc_sign_ctx,
                       tx_size, tx_type);
    return;
  }
  write_coeffs_txb_high(ec_ctx, w, tcoeff, tx_size, tx_type, plane_type, eob,
                        dc_sign_ctx);
}

void av1_write_coeffs_txb(const AV1_COMMON *const cm, MACROBLOCK *const x,
                          aom_writer *w, int blk_row, int blk_col, int plane,
                          int block, TX_SIZE tx_size) {
  MACROBLOCKD *const xd = &x->e_mbd;
  const CB_COEFF_BUFFER *const cb_coef_buff = x->cb_coef_buff;
  const PLANE_TYPE plane_type = get_plane_type(plane);
  const int cb_offset = x->mbmi_ext_frame->cb_offset[plane_type];
  const int txb_offset = cb_offset / (TX_SIZE_W_MIN * TX_SIZE_H_MIN);
  const uint16_t eob = (cb_coef_buff->eobs[plane] + txb_offset)[block];
  if (eob == 0) {
    const uint8_t txb_skip_ctx =
        (cb_coef_buff->entropy_ctx[plane] + txb_offset)[block] &
        TXB_SKIP_CTX_MASK;
    const TX_SIZE txs_ctx = get_txsize_entropy_ctx(tx_size);
    FRAME_CONTEXT *const ec_ctx = xd->tile_ctx;
    aom_cdf_prob *const skip_cdf = ec_ctx->txb_skip_cdf[txs_ctx][txb_skip_ctx];
    write_txb_skip_symbol(w, 1, skip_cdf);
    return;
  }
  write_coeffs_txb_nz(cm, x, w, blk_row, blk_col, plane, block, tx_size);
}

void av1_write_intra_coeffs_mb(const AV1_COMMON *const cm, MACROBLOCK *x,
                               aom_writer *w, BLOCK_SIZE bsize) {
  MACROBLOCKD *xd = &x->e_mbd;
  const int num_planes = av1_num_planes(cm);
  int block[MAX_MB_PLANE] = { 0 };
  int row, col;
  assert(bsize == get_plane_block_size(bsize, xd->plane[0].subsampling_x,
                                       xd->plane[0].subsampling_y));
  const int max_blocks_wide = max_block_wide(xd, bsize, 0);
  const int max_blocks_high = max_block_high(xd, bsize, 0);
  const BLOCK_SIZE max_unit_bsize = BLOCK_64X64;
  int mu_blocks_wide = mi_size_wide[max_unit_bsize];
  int mu_blocks_high = mi_size_high[max_unit_bsize];
  mu_blocks_wide = AOMMIN(max_blocks_wide, mu_blocks_wide);
  mu_blocks_high = AOMMIN(max_blocks_high, mu_blocks_high);

  for (row = 0; row < max_blocks_high; row += mu_blocks_high) {
    for (col = 0; col < max_blocks_wide; col += mu_blocks_wide) {
      for (int plane = 0; plane < num_planes; ++plane) {
        if (plane && !xd->is_chroma_ref) break;
        const TX_SIZE tx_size = av1_get_tx_size(plane, xd);
        const int stepr = tx_size_high_unit[tx_size];
        const int stepc = tx_size_wide_unit[tx_size];
        const int step = stepr * stepc;
        const struct macroblockd_plane *const pd = &xd->plane[plane];
        const int unit_height = ROUND_POWER_OF_TWO(
            AOMMIN(mu_blocks_high + row, max_blocks_high), pd->subsampling_y);
        const int unit_width = ROUND_POWER_OF_TWO(
            AOMMIN(mu_blocks_wide + col, max_blocks_wide), pd->subsampling_x);
        for (int blk_row = row >> pd->subsampling_y; blk_row < unit_height;
             blk_row += stepr) {
          for (int blk_col = col >> pd->subsampling_x; blk_col < unit_width;
               blk_col += stepc) {
            av1_write_coeffs_txb(cm, x, w, blk_row, blk_col, plane,
                                 block[plane], tx_size);
            block[plane] += step;
          }
        }
      }
    }
  }
}

static void update_tx_type_count(const AV1_COMP *cpi, const AV1_COMMON *cm,
                                 const MACROBLOCKD *xd, TX_SIZE tx_size,
                                 TX_TYPE tx_type, FRAME_COUNTS *counts,
                                 uint8_t allow_update_cdf) {
  const MB_MODE_INFO *const mbmi = xd->mi[0];
  int is_inter = is_inter_block(mbmi);
  const int reduced_tx_set_used = cm->features.reduced_tx_set_used;
  FRAME_CONTEXT *const fc = xd->tile_ctx;
#if !CONFIG_ENTROPY_STATS
  (void)counts;
#endif  // !CONFIG_ENTROPY_STATS
  assert(tx_type < TX_TYPES);
  if (is_inter) {
    if (cpi->oxcf.txfm_cfg.use_inter_dct_only) {
      assert(tx_type == DCT_DCT);
    }
  } else {
    if (cpi->oxcf.txfm_cfg.use_intra_dct_only) {
      assert(tx_type == DCT_DCT);
    } else if (cpi->oxcf.txfm_cfg.use_intra_default_tx_only) {
      const TX_TYPE default_type = get_default_tx_type(
          PLANE_TYPE_Y, xd, tx_size, cpi->use_screen_content_tools);
      (void)default_type;
      // TODO(kyslov): We don't always respect use_intra_default_tx_only flag in
      // NonRD and REALTIME case. Specifically we ignore it in hybrid inta mode
      // search, when picking up intra mode in nonRD inter mode search and in RD
      // REALTIME mode when we limit TX type usage.
      // We need to fix txfm cfg for these cases. Meanwhile relieving the
      // assert.
      assert(tx_type == default_type || cpi->sf.rt_sf.use_nonrd_pick_mode ||
             cpi->oxcf.mode == REALTIME);
    }
  }

  if (get_ext_tx_types(tx_size, is_inter, reduced_tx_set_used) > 1 &&
      cm->quant_params.base_qindex > 0 && !mbmi->skip_txfm &&
      !segfeature_active(&cm->seg, mbmi->segment_id, SEG_LVL_SKIP)) {
    const int eset = get_ext_tx_set(tx_size, is_inter, reduced_tx_set_used);
    if (eset > 0) {
      const TxSetType tx_set_type =
          av1_get_ext_tx_set_type(tx_size, is_inter, reduced_tx_set_used);
      if (is_inter) {
        if (allow_update_cdf) {
          update_cdf(fc->inter_ext_tx_cdf[eset][txsize_sqr_map[tx_size]],
                     av1_ext_tx_ind[tx_set_type][tx_type],
                     av1_num_ext_tx_set[tx_set_type]);
        }
#if CONFIG_ENTROPY_STATS
        ++counts->inter_ext_tx[eset][txsize_sqr_map[tx_size]]
                              [av1_ext_tx_ind[tx_set_type][tx_type]];
#endif  // CONFIG_ENTROPY_STATS
      } else {
        PREDICTION_MODE intra_dir;
        if (mbmi->filter_intra_mode_info.use_filter_intra)
          intra_dir = fimode_to_intradir[mbmi->filter_intra_mode_info
                                             .filter_intra_mode];
        else
          intra_dir = mbmi->mode;
#if CONFIG_ENTROPY_STATS
        ++counts->intra_ext_tx[eset][txsize_sqr_map[tx_size]][intra_dir]
                              [av1_ext_tx_ind[tx_set_type][tx_type]];
#endif  // CONFIG_ENTROPY_STATS
        if (allow_update_cdf) {
          update_cdf(
              fc->intra_ext_tx_cdf[eset][txsize_sqr_map[tx_size]][intra_dir],
              av1_ext_tx_ind[tx_set_type][tx_type],
              av1_num_ext_tx_set[tx_set_type]);
        }
      }
    }
  }
}

static inline uint8_t get_txb_entropy_context_ac_tail(const tran_low_t *qcoeff,
                                                      const int16_t *scan,
                                                      int eob, int32_t dc_val,
                                                      int abs_dc) {
  assert(eob > 1 && abs_dc < COEFF_CONTEXT_MASK);
  int cul_level = abs_dc;
  int c = 1;
  for (; c + 3 < eob; c += 4) {
    cul_level += abs(qcoeff[scan[c]]) + abs(qcoeff[scan[c + 1]]) +
                 abs(qcoeff[scan[c + 2]]) + abs(qcoeff[scan[c + 3]]);
    if (cul_level >= COEFF_CONTEXT_MASK) {
      cul_level = COEFF_CONTEXT_MASK;
      break;
    }
  }
  if (cul_level < COEFF_CONTEXT_MASK && c < eob) {
    do {
      cul_level += abs(qcoeff[scan[c]]);
    } while (++c != eob);
    cul_level = AOMMIN(COEFF_CONTEXT_MASK, cul_level);
  }
  set_dc_sign(&cul_level, dc_val);
  return (uint8_t)cul_level;
}

#if !CONFIG_ENTROPY_STATS
static inline uint8_t get_txb_entropy_context_fast(const tran_low_t *qcoeff,
                                                   const int16_t *scan,
                                                   int eob) {
  assert(eob > 1);
  const int32_t dc_val = qcoeff[0];
  const int abs_dc = abs(dc_val);
  if (abs_dc >= COEFF_CONTEXT_MASK) {
    int cl = COEFF_CONTEXT_MASK;
    set_dc_sign(&cl, dc_val);
    return (uint8_t)cl;
  }
  return get_txb_entropy_context_ac_tail(qcoeff, scan, eob, dc_val, abs_dc);
}
#endif

static AOM_FORCE_INLINE void fill_ctx_bytes(ENTROPY_CONTEXT *dst, uint8_t val,
                                            int n) {
  assert(n == 1 || n == 2 || n == 4 || n == 8 || n == 16);
  if (n == 1) {
    *dst = (ENTROPY_CONTEXT)val;
    return;
  }
  if (n == 2) {
    const uint16_t v16 = (uint16_t)((uint32_t)val * 0x0101u);
    memcpy(dst, &v16, 2);
    return;
  }
  const uint32_t v32 = (uint32_t)val * 0x01010101u;
  if (n == 4) {
    memcpy(dst, &v32, 4);
    return;
  }
  const uint64_t v64 = ((uint64_t)v32 << 32) | v32;
  memcpy(dst, &v64, 8);
  if (n > 8) memcpy(dst + 8, &v64, 8);
}

static AOM_FORCE_INLINE void set_entropy_contexts_fast(
    const MACROBLOCKD *xd, struct macroblockd_plane *pd, int plane,
    BLOCK_SIZE plane_bsize, TX_SIZE tx_size, uint8_t cul_level, int aoff,
    int loff) {
  if (!cul_level || (xd->mb_to_right_edge >= 0 && xd->mb_to_bottom_edge >= 0)) {
    const int txs_wide = tx_size_wide_unit[tx_size];
    const int txs_high = tx_size_high_unit[tx_size];
    fill_ctx_bytes(pd->above_entropy_context + aoff, cul_level, txs_wide);
    fill_ctx_bytes(pd->left_entropy_context + loff, cul_level, txs_high);
    return;
  }
  av1_set_entropy_contexts(xd, pd, plane, plane_bsize, tx_size, cul_level, aoff,
                           loff);
}

#if CONFIG_ENTROPY_STATS
static inline void update_coeff_br_cdf_stats(aom_cdf_prob *cdf, int level,
                                             ThreadData *const td, int cdf_idx,
                                             TX_SIZE txsize_ctx,
                                             PLANE_TYPE plane_type,
                                             int br_ctx) {
  assert(level > NUM_BASE_LEVELS);
  const int base_range = level - 1 - NUM_BASE_LEVELS;
  const TX_SIZE br_tx_ctx = AOMMIN(txsize_ctx, TX_32X32);
  int idx = 0;
  do {
    const int k = AOMMIN(base_range - idx, BR_CDF_SIZE - 1);
    update_cdf(cdf, (int8_t)k, BR_CDF_SIZE);
    for (int lps = 0; lps < BR_CDF_SIZE - 1; lps++) {
      ++td->counts->coeff_lps[br_tx_ctx][plane_type][lps][br_ctx][lps == k];
      if (lps == k) break;
    }
    ++td->counts->coeff_lps_multi[cdf_idx][br_tx_ctx][plane_type][br_ctx][k];
    if (k < BR_CDF_SIZE - 1) break;
    idx += BR_CDF_SIZE - 1;
  } while (idx != COEFF_BASE_RANGE);
}
#else
// Isolate multi-symbol base-range tail (level >= 6) off context loops.
static AOM_NOINLINE void update_coeff_br_cdf_tail(aom_cdf_prob *cdf,
                                                  int base_range) {
  assert(base_range >= BR_CDF_SIZE - 1);
  int idx = BR_CDF_SIZE - 1;
  do {
    const int k = AOMMIN(base_range - idx, BR_CDF_SIZE - 1);
    update_cdf(cdf, (int8_t)k, BR_CDF_SIZE);
    if (k < BR_CDF_SIZE - 1) break;
    idx += BR_CDF_SIZE - 1;
  } while (idx != COEFF_BASE_RANGE);
}

static inline void update_coeff_br_cdf(aom_cdf_prob *cdf, int level) {
  assert(level > NUM_BASE_LEVELS);
  const int base_range = level - 1 - NUM_BASE_LEVELS;
  const int k = AOMMIN(base_range, BR_CDF_SIZE - 1);
  update_cdf(cdf, (int8_t)k, BR_CDF_SIZE);
  if (base_range >= BR_CDF_SIZE - 1) update_coeff_br_cdf_tail(cdf, base_range);
}

// Keep eob == 1 out of update_and_record_txb_context_output and off
// update_and_record_txb_context_high's ~2.3 KB stack buffers.
static AOM_NOINLINE void update_and_record_txb_context_1(
    int plane, int block, int blk_row, int blk_col, BLOCK_SIZE plane_bsize,
    TX_SIZE tx_size, struct tokenize_b_args *const args, int dc_sign_ctx) {
  assert(args->allow_update_cdf);
  const AV1_COMP *const cpi = args->cpi;
  const AV1_COMMON *const cm = &cpi->common;
  ThreadData *const td = args->td;
  MACROBLOCK *const x = &td->mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  const struct macroblock_plane *const p = &x->plane[plane];
  struct macroblockd_plane *const pd = &xd->plane[plane];
  assert(p->eobs[block] == 1);
  const PLANE_TYPE plane_type = pd->plane_type;
  const TX_TYPE tx_type =
      av1_get_tx_type(xd, plane_type, blk_row, blk_col, tx_size,
                      cm->features.reduced_tx_set_used);
  // Only y plane's tx_type is updated.
  if (plane == 0) {
    update_tx_type_count(cpi, cm, xd, tx_size, tx_type, td->counts, 1);
  }
  // record tx type usage
  td->rd_counts.tx_type_used[tx_size][tx_type]++;

  const TX_SIZE txsize_ctx = get_txsize_entropy_ctx(tx_size);
  FRAME_CONTEXT *const ec_ctx = xd->tile_ctx;
  CB_COEFF_BUFFER *const cb_coef_buff = x->cb_coef_buff;
  const int cb_offset = x->mbmi_ext_frame->cb_offset[plane_type];
  const int txb_offset = cb_offset / (TX_SIZE_W_MIN * TX_SIZE_H_MIN);
  uint8_t *const entropy_ctx = cb_coef_buff->entropy_ctx[plane] + txb_offset;
  const int block_offset = BLOCK_OFFSET(block);
  const tran_low_t *const qcoeff = p->qcoeff + block_offset;
  tran_low_t *const tcoeff =
      cb_coef_buff->tcoeff[plane] + cb_offset + block_offset;
  const TX_CLASS tx_class = tx_type_to_class[tx_type];
  const int eob_multi_size = txsize_log2_minus4[tx_size];
  const int eob_multi_ctx = (tx_class == TX_CLASS_2D) ? 0 : 1;
  const int pack_bs_mt = cpi->mt_info.pack_bs_mt_enabled;
  aom_cdf_prob(*const br_cdf)[CDF_SIZE(BR_CDF_SIZE)] =
      ec_ctx->coeff_br_cdf[AOMMIN(txsize_ctx, TX_32X32)][plane_type];

  const tran_low_t v0 = qcoeff[0];
  assert(v0 != 0);
  const tran_low_t level0 = abs(v0);
  tcoeff[0] = v0;
  update_eob_cdf_pt0(ec_ctx, plane_type, eob_multi_size, eob_multi_ctx);
  /* abs_sum_level is needed to decide the job scheduling order of
   * pack bitstream multi-threading. This data is not needed if
   * multi-threading is disabled. */
  if (pack_bs_mt) td->abs_sum_level += (uint64_t)level0;

  update_cdf(ec_ctx->coeff_base_eob_cdf[txsize_ctx][plane_type][0],
             (int8_t)(AOMMIN(level0, 3) - 1), 3);
  if (level0 > NUM_BASE_LEVELS) {
    update_coeff_br_cdf(br_cdf[0], level0);
  }
  update_cdf(ec_ctx->dc_sign_cdf[plane_type][dc_sign_ctx], (int8_t)(v0 < 0), 2);
  entropy_ctx[block] |= dc_sign_ctx << DC_SIGN_CTX_SHIFT;
  int cul_level = AOMMIN(COEFF_CONTEXT_MASK, level0);
  set_dc_sign(&cul_level, v0);
  set_entropy_contexts_fast(xd, pd, plane, plane_bsize, tx_size,
                            (uint8_t)cul_level, blk_col, blk_row);
}
#endif  // CONFIG_ENTROPY_STATS

// Isolate ~2.3 KB stack buffers (levels_buf, coeff_contexts) from eob == 0
// and eob == 1 updates while keeping 8 args for direct tail-call dispatch.
static AOM_NOINLINE void update_and_record_txb_context_high(
    int plane, int block, int blk_row, int blk_col, BLOCK_SIZE plane_bsize,
    TX_SIZE tx_size, struct tokenize_b_args *const args, int dc_sign_ctx) {
  assert(args->allow_update_cdf);
  const AV1_COMP *const cpi = args->cpi;
  const AV1_COMMON *const cm = &cpi->common;
  ThreadData *const td = args->td;
  MACROBLOCK *const x = &td->mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  const struct macroblock_plane *const p = &x->plane[plane];
  struct macroblockd_plane *const pd = &xd->plane[plane];
  const int eob = p->eobs[block];
  const PLANE_TYPE plane_type = pd->plane_type;
  const TX_TYPE tx_type =
      av1_get_tx_type(xd, plane_type, blk_row, blk_col, tx_size,
                      cm->features.reduced_tx_set_used);
  // Only y plane's tx_type is updated.
  if (plane == 0) {
    update_tx_type_count(cpi, cm, xd, tx_size, tx_type, td->counts, 1);
  }
  // record tx type usage
  td->rd_counts.tx_type_used[tx_size][tx_type]++;

  const MB_MODE_INFO *const mbmi = xd->mi[0];
  const int bhl = get_txb_bhl(tx_size);
  const int width = get_txb_wide(tx_size);
  const int height = get_txb_high(tx_size);
  assert(width * height <= kMaxCodedTxbSquare);
  const TX_SIZE txsize_ctx = get_txsize_entropy_ctx(tx_size);
  FRAME_CONTEXT *const ec_ctx = xd->tile_ctx;
  CB_COEFF_BUFFER *const cb_coef_buff = x->cb_coef_buff;
  const int cb_offset = x->mbmi_ext_frame->cb_offset[plane_type];
  const int txb_offset = cb_offset / (TX_SIZE_W_MIN * TX_SIZE_H_MIN);
  uint8_t *const entropy_ctx = cb_coef_buff->entropy_ctx[plane] + txb_offset;

  const int block_offset = BLOCK_OFFSET(block);
  const tran_low_t *const qcoeff = p->qcoeff + block_offset;
  const SCAN_ORDER *const scan_order = get_scan(tx_size, tx_type);
  const int segment_id = mbmi->segment_id;
  const int seg_eob = av1_get_tx_eob(&cm->seg, segment_id, tx_size);
  tran_low_t *const tcoeff =
      cb_coef_buff->tcoeff[plane] + cb_offset + block_offset;
#if CONFIG_ENTROPY_STATS
  if (eob == 1) {
    tcoeff[0] = qcoeff[0];
  } else
#endif
  {
    assert(eob > 1);
    memcpy(tcoeff, qcoeff, sizeof(*tcoeff) * seg_eob);
  }

  const int pack_bs_mt = cpi->mt_info.pack_bs_mt_enabled;
  uint64_t abs_sum = 0;

  uint8_t levels_buf[TX_PAD_2D];
  uint8_t *const levels = set_levels(levels_buf, height);
  const TX_CLASS tx_class = tx_type_to_class[tx_type];
  const int16_t *const scan = scan_order->scan;

#if CONFIG_ENTROPY_STATS
  int cdf_idx = cm->coef_cdf_category;
  update_eob_context(cdf_idx, eob, tx_size, tx_class, plane_type, ec_ctx,
                     td->counts, 1);
#else
  update_eob_context(eob, tx_size, tx_class, plane_type, ec_ctx, 1);
#endif

  DECLARE_ALIGNED(16, int8_t, coeff_contexts[kMaxCodedTxbSquare]);
#if CONFIG_ENTROPY_STATS
  if (eob == 1) {
    coeff_contexts[0] = 0;
  } else
#endif
  {
    assert(eob > 1);
    av1_txb_init_levels(qcoeff, width, height, levels);
    av1_get_nz_map_contexts(levels, scan, eob, tx_size, tx_class,
                            coeff_contexts);
  }

  aom_cdf_prob(*const base_cdf)[CDF_SIZE(4)] =
      ec_ctx->coeff_base_cdf[txsize_ctx][plane_type];
  aom_cdf_prob(*const br_cdf)[CDF_SIZE(BR_CDF_SIZE)] =
      ec_ctx->coeff_br_cdf[AOMMIN(txsize_ctx, TX_32X32)][plane_type];

  {
    const int pos = scan[eob - 1];
    const int coeff_ctx = coeff_contexts[pos];
    const tran_low_t v = qcoeff[pos];
    assert(v != 0);
    const tran_low_t level = abs(v);
    abs_sum += (uint64_t)level;

    assert(coeff_ctx < 4);
    update_cdf(ec_ctx->coeff_base_eob_cdf[txsize_ctx][plane_type][coeff_ctx],
               (int8_t)(AOMMIN(level, 3) - 1), 3);
#if CONFIG_ENTROPY_STATS
    ++td->counts->coeff_base_eob_multi[cdf_idx][txsize_ctx][plane_type]
                                      [coeff_ctx][AOMMIN(level, 3) - 1];
#endif
    if (level > NUM_BASE_LEVELS) {
      const int br_ctx = get_br_ctx_eob(pos, bhl, tx_class);
#if CONFIG_ENTROPY_STATS
      update_coeff_br_cdf_stats(br_cdf[br_ctx], level, td, cdf_idx, txsize_ctx,
                                plane_type, br_ctx);
#else
      update_coeff_br_cdf(br_cdf[br_ctx], level);
#endif
    }
  }

  for (int c = eob - 2; c >= 0; --c) {
    const int pos = scan[c];
    const int coeff_ctx = coeff_contexts[pos];
    const tran_low_t v = qcoeff[pos];
    const tran_low_t level = abs(v);
    abs_sum += (uint64_t)level;

    update_cdf(base_cdf[coeff_ctx], (int8_t)AOMMIN(level, 3), 4);
#if CONFIG_ENTROPY_STATS
    ++td->counts->coeff_base_multi[cdf_idx][txsize_ctx][plane_type][coeff_ctx]
                                  [AOMMIN(level, 3)];
#endif
    if (level > NUM_BASE_LEVELS) {
      const int br_ctx = get_br_ctx(levels, pos, bhl, tx_class);
#if CONFIG_ENTROPY_STATS
      update_coeff_br_cdf_stats(br_cdf[br_ctx], level, td, cdf_idx, txsize_ctx,
                                plane_type, br_ctx);
#else
      update_coeff_br_cdf(br_cdf[br_ctx], level);
#endif
    }
  }
  /* abs_sum_level is needed to decide the job scheduling order of
   * pack bitstream multi-threading. This data is not needed if
   * multi-threading is disabled. */
  if (pack_bs_mt) td->abs_sum_level += abs_sum;

  // Update the context needed to code the DC sign (if applicable)
  const tran_low_t dc_val = qcoeff[0];
  if (dc_val != 0) {
    const int dc_sign = (dc_val < 0) ? 1 : 0;
#if CONFIG_ENTROPY_STATS
    ++td->counts->dc_sign[plane_type][dc_sign_ctx][dc_sign];
#endif  // CONFIG_ENTROPY_STATS
    update_cdf(ec_ctx->dc_sign_cdf[plane_type][dc_sign_ctx], (int8_t)dc_sign,
               2);
    entropy_ctx[block] |= dc_sign_ctx << DC_SIGN_CTX_SHIFT;
  }
  int cul_level = (int)AOMMIN((uint64_t)COEFF_CONTEXT_MASK, abs_sum);
  set_dc_sign(&cul_level, dc_val);
  set_entropy_contexts_fast(xd, pd, plane, plane_bsize, tx_size,
                            (uint8_t)cul_level, blk_col, blk_row);
}

static void update_and_record_txb_context_output(
    int plane, int block, int blk_row, int blk_col, BLOCK_SIZE plane_bsize,
    TX_SIZE tx_size, struct tokenize_b_args *const args) {
  assert(args->allow_update_cdf);
  ThreadData *const td = args->td;
  MACROBLOCK *const x = &td->mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  const struct macroblock_plane *const p = &x->plane[plane];
  struct macroblockd_plane *const pd = &xd->plane[plane];
  const int eob = p->eobs[block];
  const PLANE_TYPE plane_type = pd->plane_type;
  int txb_skip_ctx;
  int dc_sign_ctx;
  {
    TXB_CTX txb_ctx;
    get_txb_ctx(plane_bsize, tx_size, plane,
                pd->above_entropy_context + blk_col,
                pd->left_entropy_context + blk_row, &txb_ctx);
    txb_skip_ctx = txb_ctx.txb_skip_ctx;
    dc_sign_ctx = txb_ctx.dc_sign_ctx;
  }
  const TX_SIZE txsize_ctx = get_txsize_entropy_ctx(tx_size);
  FRAME_CONTEXT *const ec_ctx = xd->tile_ctx;
#if CONFIG_ENTROPY_STATS
  const AV1_COMP *const cpi = args->cpi;
  const AV1_COMMON *const cm = &cpi->common;
  int cdf_idx = cm->coef_cdf_category;
  ++td->counts->txb_skip[cdf_idx][txsize_ctx][txb_skip_ctx][eob == 0];
#endif  // CONFIG_ENTROPY_STATS
  update_cdf(ec_ctx->txb_skip_cdf[txsize_ctx][txb_skip_ctx], (int8_t)(eob == 0),
             2);

  CB_COEFF_BUFFER *const cb_coef_buff = x->cb_coef_buff;
  const int cb_offset = x->mbmi_ext_frame->cb_offset[plane_type];
  const int txb_offset = cb_offset / (TX_SIZE_W_MIN * TX_SIZE_H_MIN);
  uint16_t *const eob_txb = cb_coef_buff->eobs[plane] + txb_offset;
  uint8_t *const entropy_ctx = cb_coef_buff->entropy_ctx[plane] + txb_offset;
  entropy_ctx[block] = (uint8_t)txb_skip_ctx;
  eob_txb[block] = eob;

  if (eob == 0) {
    fill_ctx_bytes(pd->above_entropy_context + blk_col, 0,
                   tx_size_wide_unit[tx_size]);
    fill_ctx_bytes(pd->left_entropy_context + blk_row, 0,
                   tx_size_high_unit[tx_size]);
    return;
  }

#if !CONFIG_ENTROPY_STATS
  if (eob == 1) {
    update_and_record_txb_context_1(plane, block, blk_row, blk_col, plane_bsize,
                                    tx_size, args, dc_sign_ctx);
    return;
  }
#endif

  update_and_record_txb_context_high(plane, block, blk_row, blk_col,
                                     plane_bsize, tx_size, args, dc_sign_ctx);
}

// Pre-existing noinline boundary; keeps dry-run recording compact.
static AOM_NOINLINE void record_txb_context_output(
    int plane, int block, int blk_row, int blk_col, BLOCK_SIZE plane_bsize,
    TX_SIZE tx_size, struct tokenize_b_args *const args) {
  const AV1_COMP *const cpi = args->cpi;
  const AV1_COMMON *const cm = &cpi->common;
  ThreadData *const td = args->td;
  MACROBLOCK *const x = &td->mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  const struct macroblock_plane *const p = &x->plane[plane];
  struct macroblockd_plane *const pd = &xd->plane[plane];
  const int eob = p->eobs[block];
  const PLANE_TYPE plane_type = pd->plane_type;
  TXB_CTX txb_ctx;
  get_txb_ctx(plane_bsize, tx_size, plane, pd->above_entropy_context + blk_col,
              pd->left_entropy_context + blk_row, &txb_ctx);
#if CONFIG_ENTROPY_STATS
  const TX_SIZE txsize_ctx = get_txsize_entropy_ctx(tx_size);
  const int bhl = get_txb_bhl(tx_size);
  const int width = get_txb_wide(tx_size);
  const int height = get_txb_high(tx_size);
  assert(width * height <= kMaxCodedTxbSquare);
  int cdf_idx = cm->coef_cdf_category;
  ++td->counts->txb_skip[cdf_idx][txsize_ctx][txb_ctx.txb_skip_ctx][eob == 0];
#endif  // CONFIG_ENTROPY_STATS

  CB_COEFF_BUFFER *const cb_coef_buff = x->cb_coef_buff;
  const int cb_offset = x->mbmi_ext_frame->cb_offset[plane_type];
  const int txb_offset = cb_offset / (TX_SIZE_W_MIN * TX_SIZE_H_MIN);
  uint16_t *const eob_txb = cb_coef_buff->eobs[plane] + txb_offset;
  uint8_t *const entropy_ctx = cb_coef_buff->entropy_ctx[plane] + txb_offset;
  entropy_ctx[block] = txb_ctx.txb_skip_ctx;
  eob_txb[block] = eob;

  if (eob == 0) {
    fill_ctx_bytes(pd->above_entropy_context + blk_col, 0,
                   tx_size_wide_unit[tx_size]);
    fill_ctx_bytes(pd->left_entropy_context + blk_row, 0,
                   tx_size_high_unit[tx_size]);
    return;
  }
  const int block_offset = BLOCK_OFFSET(block);
  const tran_low_t *const qcoeff = p->qcoeff + block_offset;
  const TX_TYPE tx_type =
      av1_get_tx_type(xd, plane_type, blk_row, blk_col, tx_size,
                      cm->features.reduced_tx_set_used);
  const SCAN_ORDER *const scan_order = get_scan(tx_size, tx_type);
  const int16_t *const scan = scan_order->scan;
  tran_low_t *const tcoeff =
      cb_coef_buff->tcoeff[plane] + cb_offset + block_offset;
  const int pack_bs_mt = cpi->mt_info.pack_bs_mt_enabled;

#if !CONFIG_ENTROPY_STATS
  // record tx type usage
  td->rd_counts.tx_type_used[tx_size][tx_type]++;

  if (eob == 1) {
    const tran_low_t v0 = qcoeff[0];
    assert(v0 != 0);
    tcoeff[0] = v0;
    /* abs_sum_level is needed to decide the job scheduling order of
     * pack bitstream multi-threading. This data is not needed if
     * multi-threading is disabled. */
    if (pack_bs_mt) td->abs_sum_level += (uint64_t)abs(v0);
    entropy_ctx[block] |= txb_ctx.dc_sign_ctx << DC_SIGN_CTX_SHIFT;
    int cul_level = AOMMIN(COEFF_CONTEXT_MASK, abs(v0));
    set_dc_sign(&cul_level, v0);
    set_entropy_contexts_fast(xd, pd, plane, plane_bsize, tx_size,
                              (uint8_t)cul_level, blk_col, blk_row);
    return;
  }

  assert(eob > 1);
  const MB_MODE_INFO *const mbmi = xd->mi[0];
  const int segment_id = mbmi->segment_id;
  const int seg_eob = av1_get_tx_eob(&cm->seg, segment_id, tx_size);
  memcpy(tcoeff, qcoeff, sizeof(*tcoeff) * seg_eob);

  // Update the context needed to code the DC sign (if applicable)
  if (qcoeff[0] != 0) {
    entropy_ctx[block] |= txb_ctx.dc_sign_ctx << DC_SIGN_CTX_SHIFT;
  }
  uint8_t cul_level;
  if (pack_bs_mt) {
    uint64_t abs_sum = 0;
    int c = eob;
    do {
      --c;
      abs_sum += (uint64_t)abs(qcoeff[scan[c]]);
    } while (c != 0);
    /* abs_sum_level is needed to decide the job scheduling order of
     * pack bitstream multi-threading. This data is not needed if
     * multi-threading is disabled. */
    td->abs_sum_level += abs_sum;
    int cl = (int)AOMMIN((uint64_t)COEFF_CONTEXT_MASK, abs_sum);
    set_dc_sign(&cl, qcoeff[0]);
    cul_level = (uint8_t)cl;
  } else {
    cul_level = get_txb_entropy_context_fast(qcoeff, scan, eob);
  }
  set_entropy_contexts_fast(xd, pd, plane, plane_bsize, tx_size, cul_level,
                            blk_col, blk_row);
#else
  const MB_MODE_INFO *const mbmi = xd->mi[0];
  const int segment_id = mbmi->segment_id;
  const int seg_eob = av1_get_tx_eob(&cm->seg, segment_id, tx_size);
  memcpy(tcoeff, qcoeff, sizeof(*tcoeff) * seg_eob);

  uint8_t levels_buf[TX_PAD_2D];
  uint8_t *const levels = set_levels(levels_buf, height);
  av1_txb_init_levels(qcoeff, width, height, levels);
  // Only y plane's tx_type is updated.
  if (plane == 0) {
    update_tx_type_count(cpi, cm, xd, tx_size, tx_type, td->counts,
                         0 /*allow_update_cdf*/);
  }

  const TX_CLASS tx_class = tx_type_to_class[tx_type];

  // record tx type usage
  td->rd_counts.tx_type_used[tx_size][tx_type]++;

  FRAME_CONTEXT *ec_ctx = xd->tile_ctx;
  update_eob_context(cdf_idx, eob, tx_size, tx_class, plane_type, ec_ctx,
                     td->counts, 0 /*allow_update_cdf*/);

  DECLARE_ALIGNED(16, int8_t, coeff_contexts[kMaxCodedTxbSquare]);
  av1_get_nz_map_contexts(levels, scan, eob, tx_size, tx_class, coeff_contexts);

  uint64_t abs_sum = 0;
  assert(eob > 0);
  int c = eob;
  do {
    --c;
    const int pos = scan[c];
    const tran_low_t v = qcoeff[pos];
    const tran_low_t level = abs(v);
    abs_sum += (uint64_t)level;

    const int coeff_ctx = coeff_contexts[pos];
    if (c == eob - 1) {
      assert(coeff_ctx < 4);
      ++td->counts->coeff_base_eob_multi[cdf_idx][txsize_ctx][plane_type]
                                        [coeff_ctx][AOMMIN(level, 3) - 1];
    } else {
      ++td->counts->coeff_base_multi[cdf_idx][txsize_ctx][plane_type][coeff_ctx]
                                    [AOMMIN(level, 3)];
    }
    if (level > NUM_BASE_LEVELS) {
      const int base_range = level - 1 - NUM_BASE_LEVELS;
      const int br_ctx = get_br_ctx(levels, pos, bhl, tx_class);
      int idx = 0;
      do {
        const int k = AOMMIN(base_range - idx, BR_CDF_SIZE - 1);
        for (int lps = 0; lps < BR_CDF_SIZE - 1; lps++) {
          ++td->counts->coeff_lps[AOMMIN(txsize_ctx, TX_32X32)][plane_type][lps]
                                 [br_ctx][lps == k];
          if (lps == k) break;
        }
        ++td->counts->coeff_lps_multi[cdf_idx][AOMMIN(txsize_ctx, TX_32X32)]
                                     [plane_type][br_ctx][k];
        if (k < BR_CDF_SIZE - 1) break;
        idx += BR_CDF_SIZE - 1;
      } while (idx != COEFF_BASE_RANGE);
    }
  } while (c != 0);
  if (pack_bs_mt) td->abs_sum_level += abs_sum;

  // Update the context needed to code the DC sign (if applicable)
  if (qcoeff[0] != 0) {
    const int dc_sign_ctx = txb_ctx.dc_sign_ctx;
    const int dc_sign = (qcoeff[0] < 0) ? 1 : 0;
    ++td->counts->dc_sign[plane_type][dc_sign_ctx][dc_sign];
    entropy_ctx[block] |= dc_sign_ctx << DC_SIGN_CTX_SHIFT;
  }
  const uint8_t cul_level =
      av1_get_txb_entropy_context(qcoeff, scan_order, eob);
  av1_set_entropy_contexts(xd, pd, plane, plane_bsize, tx_size, cul_level,
                           blk_col, blk_row);
#endif
}

static AOM_FORCE_INLINE void record_txb_context_dry_run_fast(
    const AV1_COMMON *cm, MACROBLOCK *const x, int plane, int block,
    int blk_row, int blk_col, BLOCK_SIZE plane_bsize, TX_SIZE tx_size) {
  MACROBLOCKD *const xd = &x->e_mbd;
  const struct macroblock_plane *const p = &x->plane[plane];
  struct macroblockd_plane *const pd = &xd->plane[plane];
  const int eob = p->eobs[block];
  uint8_t cul_level = 0;
  if (eob > 0) {
    const tran_low_t *const tcoeff = p->qcoeff + BLOCK_OFFSET(block);
    const int32_t dc_val = tcoeff[0];
    const int abs_dc = abs(dc_val);
    if (eob == 1 || abs_dc >= COEFF_CONTEXT_MASK) {
      int cl = AOMMIN(COEFF_CONTEXT_MASK, abs_dc);
      set_dc_sign(&cl, dc_val);
      cul_level = (uint8_t)cl;
    } else {
      const TX_TYPE tx_type =
          av1_get_tx_type(xd, pd->plane_type, blk_row, blk_col, tx_size,
                          cm->features.reduced_tx_set_used);
      const SCAN_ORDER *const scan_order = get_scan(tx_size, tx_type);
      cul_level = get_txb_entropy_context_ac_tail(tcoeff, scan_order->scan, eob,
                                                  dc_val, abs_dc);
    }
  }
  set_entropy_contexts_fast(xd, pd, plane, plane_bsize, tx_size, cul_level,
                            blk_col, blk_row);
}

static inline void record_txb_context_dry_run(
    int plane, int block, int blk_row, int blk_col, BLOCK_SIZE plane_bsize,
    TX_SIZE tx_size, const struct tokenize_b_args *args) {
  assert(args->dry_run != DRY_RUN_COSTCOEFFS);
  MACROBLOCK *const x = &args->td->mb;
  record_txb_context_dry_run_fast(&args->cpi->common, x, plane, block, blk_row,
                                  blk_col, plane_bsize, tx_size);
}

void av1_update_and_record_txb_context(int plane, int block, int blk_row,
                                       int blk_col, BLOCK_SIZE plane_bsize,
                                       TX_SIZE tx_size, void *arg) {
  struct tokenize_b_args *const args = arg;
  if (args->dry_run == OUTPUT_ENABLED) {
    update_and_record_txb_context_output(plane, block, blk_row, blk_col,
                                         plane_bsize, tx_size, args);
    return;
  }
  record_txb_context_dry_run(plane, block, blk_row, blk_col, plane_bsize,
                             tx_size, args);
}

void av1_record_txb_context(int plane, int block, int blk_row, int blk_col,
                            BLOCK_SIZE plane_bsize, TX_SIZE tx_size,
                            void *arg) {
  struct tokenize_b_args *const args = arg;
  if (args->dry_run == OUTPUT_ENABLED) {
    record_txb_context_output(plane, block, blk_row, blk_col, plane_bsize,
                              tx_size, args);
    return;
  }
  record_txb_context_dry_run(plane, block, blk_row, blk_col, plane_bsize,
                             tx_size, args);
}

static void update_intra_mb_txb_context_output_blocks(
    int plane, BLOCK_SIZE plane_bsize, TX_SIZE tx_size, int max_blocks_wide,
    int max_blocks_high, int mu_blocks_wide, int mu_blocks_high, int txh_unit,
    int txw_unit, int step, struct tokenize_b_args *const arg,
    const int update_cdf) {
  int block = 0;
  for (int r = 0; r < max_blocks_high; r += mu_blocks_high) {
    const int unit_height = AOMMIN(mu_blocks_high + r, max_blocks_high);
    for (int c = 0; c < max_blocks_wide; c += mu_blocks_wide) {
      const int unit_width = AOMMIN(mu_blocks_wide + c, max_blocks_wide);
      for (int blk_row = r; blk_row < unit_height; blk_row += txh_unit) {
        for (int blk_col = c; blk_col < unit_width; blk_col += txw_unit) {
          if (update_cdf) {
            update_and_record_txb_context_output(plane, block, blk_row, blk_col,
                                                 plane_bsize, tx_size, arg);
          } else {
            record_txb_context_output(plane, block, blk_row, blk_col,
                                      plane_bsize, tx_size, arg);
          }
          block += step;
        }
      }
    }
  }
  assert(block >= 1);
}

// Isolate OUTPUT_ENABLED intra MB loop so dry-run mode-search stays fast.
static AOM_NOINLINE void update_intra_mb_txb_context_output(
    const AV1_COMP *cpi, ThreadData *td, RUN_TYPE dry_run, BLOCK_SIZE bsize,
    uint8_t allow_update_cdf) {
  assert(dry_run == OUTPUT_ENABLED);
  const AV1_COMMON *const cm = &cpi->common;
  const int num_planes = av1_num_planes(cm);
  MACROBLOCK *const x = &td->mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  struct tokenize_b_args arg = { cpi, td, 0, allow_update_cdf, dry_run };
  for (int plane = 0; plane < num_planes; ++plane) {
    if (plane && !xd->is_chroma_ref) break;
    const struct macroblockd_plane *const pd = &xd->plane[plane];
    const int ss_x = pd->subsampling_x;
    const int ss_y = pd->subsampling_y;
    const BLOCK_SIZE plane_bsize = get_plane_block_size(bsize, ss_x, ss_y);
    const TX_SIZE tx_size = av1_get_tx_size(plane, xd);
    const BLOCK_SIZE tx_bsize = txsize_to_bsize[tx_size];
    if (plane_bsize == tx_bsize) {
      if (allow_update_cdf) {
        update_and_record_txb_context_output(plane, 0, 0, 0, plane_bsize,
                                             tx_size, &arg);
      } else {
        record_txb_context_output(plane, 0, 0, 0, plane_bsize, tx_size, &arg);
      }
      continue;
    }
    const uint8_t txw_unit = tx_size_wide_unit[tx_size];
    const uint8_t txh_unit = tx_size_high_unit[tx_size];
    const int step = txw_unit * txh_unit;
    const int max_blocks_wide = max_block_wide(xd, plane_bsize, plane);
    const int max_blocks_high = max_block_high(xd, plane_bsize, plane);
    const BLOCK_SIZE max_unit_bsize =
        get_plane_block_size(BLOCK_64X64, ss_x, ss_y);
    const int mu_blocks_wide =
        AOMMIN(mi_size_wide[max_unit_bsize], max_blocks_wide);
    const int mu_blocks_high =
        AOMMIN(mi_size_high[max_unit_bsize], max_blocks_high);
    update_intra_mb_txb_context_output_blocks(
        plane, plane_bsize, tx_size, max_blocks_wide, max_blocks_high,
        mu_blocks_wide, mu_blocks_high, txh_unit, txw_unit, step, &arg,
        allow_update_cdf != 0);
  }
}

// Isolate border/SB128 fallback from the interior dry-run fast path.
static AOM_NOINLINE void update_intra_mb_txb_context_dry_slow(
    const AV1_COMMON *cm, MACROBLOCK *x, MACROBLOCKD *xd, int plane,
    BLOCK_SIZE plane_bsize, TX_SIZE tx_size, int ss_x, int ss_y) {
  const uint8_t txw_unit = tx_size_wide_unit[tx_size];
  const uint8_t txh_unit = tx_size_high_unit[tx_size];
  const int step = txw_unit * txh_unit;
  const int max_blocks_wide = max_block_wide(xd, plane_bsize, plane);
  const int max_blocks_high = max_block_high(xd, plane_bsize, plane);
  const BLOCK_SIZE max_unit_bsize =
      get_plane_block_size(BLOCK_64X64, ss_x, ss_y);
  const int mu_blocks_wide =
      AOMMIN(mi_size_wide[max_unit_bsize], max_blocks_wide);
  const int mu_blocks_high =
      AOMMIN(mi_size_high[max_unit_bsize], max_blocks_high);
  int block = 0;
  for (int r = 0; r < max_blocks_high; r += mu_blocks_high) {
    const int unit_height = AOMMIN(mu_blocks_high + r, max_blocks_high);
    for (int c = 0; c < max_blocks_wide; c += mu_blocks_wide) {
      const int unit_width = AOMMIN(mu_blocks_wide + c, max_blocks_wide);
      for (int blk_row = r; blk_row < unit_height; blk_row += txh_unit) {
        for (int blk_col = c; blk_col < unit_width; blk_col += txw_unit) {
          if (blk_row + txh_unit >= max_blocks_high ||
              blk_col + txw_unit >= max_blocks_wide) {
            record_txb_context_dry_run_fast(cm, x, plane, block, blk_row,
                                            blk_col, plane_bsize, tx_size);
          }
          block += step;
        }
      }
    }
  }
  assert(block >= 1);
}

static inline uint8_t compute_cul_level_dry(const MACROBLOCKD *xd,
                                            const tran_low_t *qcoeff, int eob,
                                            int blk_row, int blk_col,
                                            TX_SIZE tx_size,
                                            const int16_t *dct_scan) {
  if (eob == 0) return 0;
  const int32_t dc_val = qcoeff[0];
  const int abs_dc = abs(dc_val);
  if (eob == 1 || abs_dc >= COEFF_CONTEXT_MASK) {
    int cl = AOMMIN(COEFF_CONTEXT_MASK, abs_dc);
    set_dc_sign(&cl, dc_val);
    return (uint8_t)cl;
  }
  const int16_t *scan;
  if (dct_scan != NULL) {
    scan = dct_scan;
  } else {
    const TX_TYPE tx_type =
        xd->tx_type_map[blk_row * xd->tx_type_map_stride + blk_col];
    assert(tx_type < TX_TYPES);
    scan = get_scan(tx_size, tx_type)->scan;
  }
  return get_txb_entropy_context_ac_tail(qcoeff, scan, eob, dc_val, abs_dc);
}

// Isolate dry-run MB loops so skip_txfm and OUTPUT_ENABLED early exits in
// av1_update_intra_mb_txb_context dispatch as zero-prologue tail calls.
static AOM_NOINLINE void update_intra_mb_txb_context_dry(const AV1_COMMON *cm,
                                                         MACROBLOCK *x,
                                                         MACROBLOCKD *xd,
                                                         BLOCK_SIZE bsize,
                                                         int num_planes) {
  const MB_MODE_INFO *const mbmi = xd->mi[0];
  const int interior_mb =
      (xd->mb_to_right_edge >= 0 && xd->mb_to_bottom_edge >= 0);
  const int lossless = xd->lossless[mbmi->segment_id];
  for (int plane = 0; plane < num_planes; ++plane) {
    if (plane && !xd->is_chroma_ref) break;
    struct macroblockd_plane *const pd = &xd->plane[plane];
    const struct macroblock_plane *const p = &x->plane[plane];
    const int ss_x = pd->subsampling_x;
    const int ss_y = pd->subsampling_y;
    const BLOCK_SIZE plane_bsize = get_plane_block_size(bsize, ss_x, ss_y);
    const TX_SIZE tx_size = av1_get_tx_size(plane, xd);
    assert(plane <= 1 || tx_size == av1_get_tx_size(1, xd));
    const BLOCK_SIZE tx_bsize = txsize_to_bsize[tx_size];
    if (plane_bsize == tx_bsize) {
      record_txb_context_dry_run_fast(cm, x, plane, 0, 0, 0, plane_bsize,
                                      tx_size);
      continue;
    }
    // Border-only context update is exact here because:
    // 1. This function handles intra blocks (!is_inter_block(mbmi)), so tx_size
    //    is uniform across the plane.
    // 2. Non-OUTPUT_ENABLED dry runs only consume pd->above_entropy_context and
    //    pd->left_entropy_context (set by bottom-row and right-col TX blocks);
    //    earlier intra TX blocks within the plane do not read them.
    // 3. interior_mb guarantees no right/bottom image border clamping.
    // 4. Blocks <= 64x64 form a single transform unit, so block index follows
    //    flat raster order (row_idx * n_cols + col_idx) * step.
    if (interior_mb && mi_size_wide[bsize] <= mi_size_wide[BLOCK_64X64] &&
        mi_size_high[bsize] <= mi_size_high[BLOCK_64X64]) {
      const int txw_unit = tx_size_wide_unit[tx_size];
      const int txh_unit = tx_size_high_unit[tx_size];
      const int step = txw_unit * txh_unit;
      const int txw_log2 = tx_size_wide_log2[tx_size] - MI_SIZE_LOG2;
      const int txh_log2 = tx_size_high_log2[tx_size] - MI_SIZE_LOG2;
      const int n_cols = mi_size_wide[plane_bsize] >> txw_log2;
      const int n_rows = mi_size_high[plane_bsize] >> txh_log2;
      assert(n_cols >= 1 && n_rows >= 1);
      const uint16_t *const eobs = p->eobs;
      const tran_low_t *const qcoeff = p->qcoeff;
      ENTROPY_CONTEXT *const above_ctx = pd->above_entropy_context;
      ENTROPY_CONTEXT *const left_ctx = pd->left_entropy_context;
      // Intra !is_inter_block restricts >= TX_32X32 to EXT_TX_SET_DCTONLY.
      const int dct_only = lossless || txsize_sqr_up_map[tx_size] >= TX_32X32;
      assert(plane == 0 || dct_only);
      const int16_t *const dct_scan =
          dct_only ? get_scan(tx_size, DCT_DCT)->scan : NULL;
      const int last_blk_row = (n_rows - 1) << txh_log2;
      int block = (n_rows - 1) * n_cols * step;
      for (int col_idx = 0; col_idx < n_cols - 1; ++col_idx) {
        const int blk_col = col_idx << txw_log2;
        const uint8_t cul_level =
            compute_cul_level_dry(xd, qcoeff + BLOCK_OFFSET(block), eobs[block],
                                  last_blk_row, blk_col, tx_size, dct_scan);
        fill_ctx_bytes(above_ctx + blk_col, cul_level, txw_unit);
        block += step;
      }
      const int last_blk_col = (n_cols - 1) << txw_log2;
      block = (n_cols - 1) * step;
      for (int row_idx = 0; row_idx < n_rows - 1; ++row_idx) {
        const int blk_row = row_idx << txh_log2;
        const uint8_t cul_level =
            compute_cul_level_dry(xd, qcoeff + BLOCK_OFFSET(block), eobs[block],
                                  blk_row, last_blk_col, tx_size, dct_scan);
        fill_ctx_bytes(left_ctx + blk_row, cul_level, txh_unit);
        block += n_cols * step;
      }
      {
        const int corner_block = (n_rows * n_cols - 1) * step;
        const uint8_t cul_level = compute_cul_level_dry(
            xd, qcoeff + BLOCK_OFFSET(corner_block), eobs[corner_block],
            last_blk_row, last_blk_col, tx_size, dct_scan);
        fill_ctx_bytes(above_ctx + last_blk_col, cul_level, txw_unit);
        fill_ctx_bytes(left_ctx + last_blk_row, cul_level, txh_unit);
      }
      continue;
    }
    update_intra_mb_txb_context_dry_slow(cm, x, xd, plane, plane_bsize, tx_size,
                                         ss_x, ss_y);
  }
}

void av1_update_intra_mb_txb_context(const AV1_COMP *cpi, ThreadData *td,
                                     RUN_TYPE dry_run, BLOCK_SIZE bsize,
                                     uint8_t allow_update_cdf) {
  assert((unsigned int)bsize < BLOCK_SIZES_ALL);
  const AV1_COMMON *const cm = &cpi->common;
  const int num_planes = av1_num_planes(cm);
  MACROBLOCK *const x = &td->mb;
  MACROBLOCKD *const xd = &x->e_mbd;
  MB_MODE_INFO *const mbmi = xd->mi[0];
  assert(!is_inter_block(mbmi));
  if (mbmi->skip_txfm) {
    av1_reset_entropy_context(xd, bsize, num_planes);
    return;
  }

  if (dry_run == OUTPUT_ENABLED) {
    update_intra_mb_txb_context_output(cpi, td, dry_run, bsize,
                                       allow_update_cdf);
    return;
  }

  assert(dry_run != DRY_RUN_COSTCOEFFS);
  update_intra_mb_txb_context_dry(cm, x, xd, bsize, num_planes);
}

CB_COEFF_BUFFER *av1_get_cb_coeff_buffer(const struct AV1_COMP *cpi, int mi_row,
                                         int mi_col) {
  const AV1_COMMON *const cm = &cpi->common;
  const int mib_size_log2 = cm->seq_params->mib_size_log2;
  const int offset = (mi_row >> mib_size_log2) * cpi->coeff_buffer_stride +
                     (mi_col >> mib_size_log2);
  return cpi->coeff_buffer_base + offset;
}
