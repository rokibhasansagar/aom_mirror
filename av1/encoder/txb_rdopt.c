/*
 * Copyright (c) 2021, Alliance for Open Media. All rights reserved.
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

#if HAVE_NEON && AOM_ARCH_AARCH64 && !CONFIG_BIG_ENDIAN &&        \
    !defined(__BIG_ENDIAN__) && !defined(__ARM_BIG_ENDIAN) &&     \
    !defined(__AARCH64EB__) &&                                    \
    !(defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
      (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__))
#define TXB_RDOPT_HAS_NEON 1
#else
#define TXB_RDOPT_HAS_NEON 0
#endif

#if TXB_RDOPT_HAS_NEON
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif
#include <arm_neon.h>
#endif

#include "av1/encoder/txb_rdopt.h"
#include "av1/encoder/txb_rdopt_utils.h"
#include "av1/encoder/rdopt_utils.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_ports/mem.h"
#include "av1/common/idct.h"

#if defined(__OPTIMIZE__) || defined(_MSC_VER)
#define TXB_INLINE AOM_FORCE_INLINE
#else
#define TXB_INLINE inline
#endif

static AOM_FORCE_INLINE void update_coeff_general(
    int *accu_rate, int64_t *accu_dist, int si, int eob, TX_SIZE tx_size,
    TX_CLASS tx_class, int bhl, int width, int64_t rdmult, int shift,
    int dc_sign_ctx, const int16_t *dequant, const int16_t *scan,
    const LV_MAP_COEFF_COST *txb_costs, const tran_low_t *tcoeff,
    tran_low_t *qcoeff, tran_low_t *dqcoeff, uint8_t *levels,
    const qm_val_t *iqmatrix, const qm_val_t *qmatrix) {
  const int ci = scan[si];
  const tran_low_t qc = qcoeff[ci];
  const int is_last = si == (eob - 1);
  const int coeff_ctx = get_lower_levels_ctx_general(
      is_last, si, bhl, width, levels, ci, tx_size, tx_class);
  if (qc == 0) {
    *accu_rate += txb_costs->base_cost[coeff_ctx][0];
  } else {
    const int sign = (qc < 0) ? 1 : 0;
    const tran_low_t abs_qc = abs(qc);
    const tran_low_t tqc = tcoeff[ci];
    const tran_low_t dqc = dqcoeff[ci];
    const int rate =
        get_coeff_cost_general(is_last, ci, abs_qc, sign, coeff_ctx,
                               dc_sign_ctx, txb_costs, bhl, tx_class, levels);

    tran_low_t qc_low = 0, dqc_low = 0;
    tran_low_t abs_qc_low = 0;
    int rate_low;
    if (abs_qc == 1) {
      rate_low = txb_costs->base_cost[coeff_ctx][0];
    } else {
      const int dqv = get_dqv(dequant, ci, iqmatrix);
      get_qc_dqc_low(abs_qc, sign, dqv, shift, &qc_low, &dqc_low);
      abs_qc_low = abs_qc - 1;
      rate_low =
          get_coeff_cost_general(is_last, ci, abs_qc_low, sign, coeff_ctx,
                                 dc_sign_ctx, txb_costs, bhl, tx_class, levels);
    }

    int64_t dist_diff_0, dist_diff_low_0;
    if (qmatrix == NULL) {
      const int64_t tqc2 = (int64_t)tqc * 2;
      dist_diff_0 = ((int64_t)dqc * (dqc - tqc2)) * (1LL << (2 * shift));
      dist_diff_low_0 =
          (abs_qc == 1)
              ? 0
              : (((int64_t)dqc_low * (dqc_low - tqc2)) * (1LL << (2 * shift)));
    } else {
      const int64_t qm_val = qmatrix[ci];
      const int64_t dist0 = get_coeff_dist_qm(tqc, 0, shift, qm_val);
      dist_diff_0 = get_coeff_dist_qm(tqc, dqc, shift, qm_val) - dist0;
      dist_diff_low_0 =
          (abs_qc == 1)
              ? 0
              : (get_coeff_dist_qm(tqc, dqc_low, shift, qm_val) - dist0);
    }

    const int64_t rd = RDCOST(rdmult, rate, dist_diff_0);
    const int64_t rd_low = RDCOST(rdmult, rate_low, dist_diff_low_0);

    if (rd_low < rd) {
      qcoeff[ci] = qc_low;
      dqcoeff[ci] = dqc_low;
      levels[get_padded_idx(ci, bhl)] = AOMMIN(abs_qc_low, INT8_MAX);
      *accu_rate += rate_low;
      *accu_dist += dist_diff_low_0;
    } else {
      *accu_rate += rate;
      *accu_dist += dist_diff_0;
    }
  }
}

/*!\cond */
typedef struct {
  int64_t rdmult;
  const LV_MAP_COEFF_COST *txb_costs;
  const tran_low_t *tcoeff;
  tran_low_t *qcoeff;
  tran_low_t *dqcoeff;
  uint8_t *levels;
  const qm_val_t *iqmatrix;
  const qm_val_t *qmatrix;
  int bhl;
  int shift;
  int dequant_ac;
  int sharpness;
} TxbSimpleCtx;
/*!\endcond */

/*!\cond */
typedef struct {
  int64_t rdmult;
  int64_t accu_dist;
  const LV_MAP_EOB_COST *txb_eob_costs;
  const LV_MAP_COEFF_COST *txb_costs;
  const int16_t *dequant;
  const tran_low_t *tcoeff;
  tran_low_t *qcoeff;
  tran_low_t *dqcoeff;
  uint8_t *levels;
  const qm_val_t *iqmatrix;
  const qm_val_t *qmatrix;
  int *nz_ci;
  int eob;
  int nz_num;
  int accu_rate;
  int bhl;
  int width;
  int dc_sign_ctx;
  int shift;
  int sharpness;
  int is_noise_pattern;
} TxbEobCtx;
/*!\endcond */

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static int update_coeff_simple_nz(int ci, tran_low_t qc, int coeff_ctx,
                                  TX_CLASS tx_class, const TxbSimpleCtx *ctx) {
  assert(ci > 0);
  const LV_MAP_COEFF_COST *txb_costs = ctx->txb_costs;
  const tran_low_t abs_qc = abs(qc);
  const tran_low_t abs_tqc = abs(ctx->tcoeff[ci]);
  const tran_low_t abs_dqc = abs(ctx->dqcoeff[ci]);
  if (abs_qc == 1) {
    const int *const base_cost = txb_costs->base_cost[coeff_ctx];
    const int rate = base_cost[1] + av1_cost_literal(1);
    if (ctx->sharpness || abs_dqc < abs_tqc) {
      return rate;
    }

    const qm_val_t *qmatrix = ctx->qmatrix;
    const int shift = ctx->shift;
    int64_t dist_diff_0;
    if (qmatrix == NULL) {
      dist_diff_0 = ((int64_t)abs_dqc * (abs_dqc - ((int64_t)abs_tqc * 2))) *
                    (1LL << (2 * shift));
    } else {
      const int64_t qm_val = qmatrix[ci];
      const int64_t dist0 = get_coeff_dist_qm(abs_tqc, 0, shift, qm_val);
      dist_diff_0 = get_coeff_dist_qm(abs_tqc, abs_dqc, shift, qm_val) - dist0;
    }
    const int rate_low = base_cost[0];
    const int64_t rdmult = ctx->rdmult;
    const int64_t rd = RDCOST(rdmult, rate, dist_diff_0);
    const int64_t rd_low = RDCOST(rdmult, rate_low, 0);
    if (rd_low < rd) {
      ctx->qcoeff[ci] = 0;
      ctx->dqcoeff[ci] = 0;
      ctx->levels[get_padded_idx(ci, ctx->bhl)] = 0;
      return rate_low;
    }
    return rate;
  } else {
    const int bhl = ctx->bhl;
    uint8_t *levels = ctx->levels;
    int rate, rate_low;
    if (abs_qc == 2) {
      const int *const base_cost = txb_costs->base_cost[coeff_ctx];
      rate = base_cost[2] + av1_cost_literal(1);
      if (abs_dqc < abs_tqc) return rate;
      rate_low = base_cost[1] + av1_cost_literal(1);
    } else {
      const int br_ctx = get_br_ctx_simple(levels, ci, bhl, tx_class);
      const int *const lps_cost = txb_costs->lps_cost[br_ctx];
      const int *const base_cost = txb_costs->base_cost[coeff_ctx];
      const int base_rate = base_cost[3] + av1_cost_literal(1);
      rate = base_rate + get_br_cost(abs_qc, lps_cost);
      if (abs_dqc < abs_tqc) return rate;
      rate_low = (abs_qc == 3)
                     ? (base_cost[2] + av1_cost_literal(1))
                     : (base_rate + get_br_cost(abs_qc - 1, lps_cost));
    }

    // update_coeff_simple_nz is only invoked for AC coefficients (si > 0), so
    // dequant_ac (dequant[1]) can be used directly without a (ci > 0) branch.
    int dqv = ctx->dequant_ac;
    if (ctx->iqmatrix != NULL) {
      dqv =
          ((ctx->iqmatrix[ci] * dqv) + (1 << (AOM_QM_BITS - 1))) >> AOM_QM_BITS;
    }
    const int shift = ctx->shift;
    const tran_low_t abs_qc_low = abs_qc - 1;
    const tran_low_t abs_dqc_low = (abs_qc_low * dqv) >> shift;
    const qm_val_t *qmatrix = ctx->qmatrix;
    int64_t dist_diff_0, dist_diff_low_0;
    if (qmatrix == NULL) {
      const int64_t abs_tqc2 = (int64_t)abs_tqc << 1;
      dist_diff_0 =
          ((int64_t)abs_dqc * (abs_dqc - abs_tqc2)) * (1LL << (2 * shift));
      dist_diff_low_0 = ((int64_t)abs_dqc_low * (abs_dqc_low - abs_tqc2)) *
                        (1LL << (2 * shift));
    } else {
      const int64_t qm_val = qmatrix[ci];
      dist_diff_0 = get_coeff_dist_qm(abs_tqc, abs_dqc, shift, qm_val);
      dist_diff_low_0 = get_coeff_dist_qm(abs_tqc, abs_dqc_low, shift, qm_val);
    }
    const int64_t rdmult = ctx->rdmult;
    const int64_t rd = RDCOST(rdmult, rate, dist_diff_0);
    const int64_t rd_low = RDCOST(rdmult, rate_low, dist_diff_low_0);
    if (rd_low < rd) {
      const int sign = (qc < 0) ? 1 : 0;
      ctx->qcoeff[ci] = (-sign ^ abs_qc_low) + sign;
      ctx->dqcoeff[ci] = (-sign ^ abs_dqc_low) + sign;
      levels[get_padded_idx(ci, bhl)] = AOMMIN(abs_qc_low, INT8_MAX);
      return rate_low;
    }
    return rate;
  }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static int update_coeff_eob_nz(int si, int ci, tran_low_t qc, int coeff_ctx,
                               TX_CLASS tx_class, TxbEobCtx *ctx) {
  const LV_MAP_COEFF_COST *txb_costs = ctx->txb_costs;
  const int bhl = ctx->bhl;
  const int dc_sign_ctx = ctx->dc_sign_ctx;
  uint8_t *levels = ctx->levels;
  const tran_low_t abs_qc = abs(qc);
  const tran_low_t tqc = ctx->tcoeff[ci];
  const tran_low_t dqc = ctx->dqcoeff[ci];
  const int sign = (qc < 0) ? 1 : 0;
  const int shift = ctx->shift;
  const qm_val_t *qmatrix = ctx->qmatrix;

  const int new_eob = si + 1;
  const int min_eob_cutoff = ctx->is_noise_pattern ? 8 : 5;
  const int qc_threshold = (si <= min_eob_cutoff) ? 2 : 1;
  const int sharpness = ctx->sharpness;
  const int allow_lower_qc = sharpness ? (abs_qc > qc_threshold) : 1;
  const int allow_new_eob = (sharpness == 0 || new_eob >= min_eob_cutoff);

  const int sign_cost = (ci == 0) ? txb_costs->dc_sign_cost[dc_sign_ctx][sign]
                                  : av1_cost_literal(1);
  const int *const base_cost = txb_costs->base_cost[coeff_ctx];
  const int *lps_cost = txb_costs->lps_cost[0];
  int rate = base_cost[AOMMIN(abs_qc, 3)] + sign_cost;
  if (abs_qc > NUM_BASE_LEVELS) {
    const int br_ctx = get_br_ctx(levels, ci, bhl, tx_class);
    lps_cost = txb_costs->lps_cost[br_ctx];
    rate += get_br_cost(abs_qc, lps_cost);
  }
  int64_t dist;
  int64_t dist0 = 0;
  int64_t qm_val = 0;
  if (qmatrix == NULL) {
    const int64_t tqc2 = (int64_t)tqc * 2;
    dist = ((int64_t)dqc * (dqc - tqc2)) * (1LL << (2 * shift));
  } else {
    qm_val = qmatrix[ci];
    dist0 = get_coeff_dist_qm(tqc, 0, shift, qm_val);
    dist = get_coeff_dist_qm(tqc, dqc, shift, qm_val) - dist0;
  }

  if (!allow_lower_qc && !allow_new_eob) {
    ctx->accu_dist += dist;
    ctx->nz_ci[ctx->nz_num] = ci;
    ++ctx->nz_num;
    return ctx->accu_rate + rate;
  }

  const int64_t dist_orig = dist;
  tran_low_t qc_low = 0, dqc_low = 0;
  tran_low_t abs_qc_low = 0;
  int64_t dist_low = 0;
  if (abs_qc > 1) {
    const int dqv = get_dqv(ctx->dequant, ci, ctx->iqmatrix);
    get_qc_dqc_low(abs_qc, sign, dqv, shift, &qc_low, &dqc_low);
    abs_qc_low = abs_qc - 1;
    if (qmatrix == NULL) {
      const int64_t tqc2 = (int64_t)tqc * 2;
      dist_low = ((int64_t)dqc_low * (dqc_low - tqc2)) * (1LL << (2 * shift));
    } else {
      dist_low = get_coeff_dist_qm(tqc, dqc_low, shift, qm_val) - dist0;
    }
  }

  const int64_t rdmult = ctx->rdmult;
  int accu_rate = ctx->accu_rate;
  int64_t accu_dist = ctx->accu_dist;
  int64_t rd = RDCOST(rdmult, accu_rate + rate, accu_dist + dist);
  int lower_level = 0;

  if (allow_lower_qc) {
    int rate_low;
    if (abs_qc == 1) {
      rate_low = base_cost[0];
    } else {
      rate_low = base_cost[AOMMIN(abs_qc_low, 3)] + sign_cost;
      if (abs_qc_low > NUM_BASE_LEVELS) {
        rate_low += get_br_cost(abs_qc_low, lps_cost);
      }
    }
    const int64_t rd_low =
        RDCOST(rdmult, accu_rate + rate_low, accu_dist + dist_low);
    if (rd_low < rd) {
      lower_level = 1;
      rd = rd_low;
      rate = rate_low;
      dist = dist_low;
    }
  }

  if (allow_new_eob) {
    int lower_level_new_eob = 0;
    const int coeff_ctx_new_eob = get_lower_levels_ctx_eob(bhl, ctx->width, si);
    const int new_eob_cost =
        get_eob_cost(new_eob, ctx->txb_eob_costs, txb_costs, tx_class);
    const int *const base_eob_cost =
        txb_costs->base_eob_cost[coeff_ctx_new_eob];
    const int *lps_cost_eob = txb_costs->lps_cost[0];
    int rate_coeff_eob =
        new_eob_cost + base_eob_cost[AOMMIN(abs_qc, 3) - 1] + sign_cost;
    if (abs_qc > NUM_BASE_LEVELS) {
      const int br_ctx_eob = get_br_ctx_eob(ci, bhl, tx_class);
      lps_cost_eob = txb_costs->lps_cost[br_ctx_eob];
      rate_coeff_eob += get_br_cost(abs_qc, lps_cost_eob);
    }
    int64_t dist_new_eob = dist_orig;
    int64_t rd_new_eob = RDCOST(rdmult, rate_coeff_eob, dist_new_eob);

    if (abs_qc_low > 0) {
      int rate_coeff_eob_low =
          new_eob_cost + base_eob_cost[AOMMIN(abs_qc_low, 3) - 1] + sign_cost;
      if (abs_qc_low > NUM_BASE_LEVELS) {
        rate_coeff_eob_low += get_br_cost(abs_qc_low, lps_cost_eob);
      }
      const int64_t dist_new_eob_low = dist_low;
      const int64_t rd_new_eob_low =
          RDCOST(rdmult, rate_coeff_eob_low, dist_new_eob_low);
      if (rd_new_eob_low < rd_new_eob) {
        lower_level_new_eob = 1;
        rd_new_eob = rd_new_eob_low;
        rate_coeff_eob = rate_coeff_eob_low;
        dist_new_eob = dist_new_eob_low;
      }
    }

    if (rd_new_eob < rd) {
      tran_low_t *qcoeff = ctx->qcoeff;
      tran_low_t *dqcoeff = ctx->dqcoeff;
      const int *nz_ci = ctx->nz_ci;
      const int nz_num = ctx->nz_num;
      for (int ni = 0; ni < nz_num; ++ni) {
        int last_ci = nz_ci[ni];
        levels[get_padded_idx(last_ci, bhl)] = 0;
        qcoeff[last_ci] = 0;
        dqcoeff[last_ci] = 0;
      }
      ctx->eob = new_eob;
      ctx->nz_num = 0;
      accu_rate = rate_coeff_eob;
      ctx->accu_dist = dist_new_eob;
      lower_level = lower_level_new_eob;
    } else {
      accu_rate += rate;
      ctx->accu_dist = accu_dist + dist;
    }
  } else {
    accu_rate += rate;
    ctx->accu_dist = accu_dist + dist;
  }

  tran_low_t *qcoeff = ctx->qcoeff;
  if (lower_level) {
    qcoeff[ci] = qc_low;
    ctx->dqcoeff[ci] = dqc_low;
    levels[get_padded_idx(ci, bhl)] = AOMMIN(abs_qc_low, INT8_MAX);
  }
  if (qcoeff[ci]) {
    ctx->nz_ci[ctx->nz_num] = ci;
    ++ctx->nz_num;
  }
  return accu_rate;
}

static inline void update_skip(int *accu_rate, int64_t accu_dist, int *eob,
                               int nz_num, int *nz_ci, int64_t rdmult,
                               int skip_cost, int non_skip_cost,
                               tran_low_t *qcoeff, tran_low_t *dqcoeff) {
  const int64_t rd = RDCOST(rdmult, *accu_rate + non_skip_cost, accu_dist);
  const int64_t rd_new_eob = RDCOST(rdmult, skip_cost, 0);
  if (rd_new_eob < rd) {
    for (int i = 0; i < nz_num; ++i) {
      const int ci = nz_ci[i];
      qcoeff[ci] = 0;
      dqcoeff[ci] = 0;
      // no need to set up levels because this is the last step
      // levels[get_padded_idx(ci, bhl)] = 0;
    }
    *accu_rate = 0;
    *eob = 0;
  }
}

// TODO(angiebird): use this function whenever it's possible
static inline int get_tx_type_cost(const MACROBLOCK *x, const MACROBLOCKD *xd,
                                   int plane, TX_SIZE tx_size, TX_TYPE tx_type,
                                   int reduced_tx_set_used) {
  if (plane > 0) return 0;

  const MB_MODE_INFO *mbmi = xd->mi[0];
  const int is_inter = is_inter_block(mbmi);
  const int ext_tx_set = get_ext_tx_set(tx_size, is_inter, reduced_tx_set_used);
  if (ext_tx_set > 0 && !xd->lossless[mbmi->segment_id]) {
    const TX_SIZE square_tx_size = txsize_sqr_map[tx_size];
    if (is_inter) {
      return x->mode_costs
          .inter_tx_type_costs[ext_tx_set][square_tx_size][tx_type];
    } else {
      PREDICTION_MODE intra_dir;
      if (mbmi->filter_intra_mode_info.use_filter_intra)
        intra_dir =
            fimode_to_intradir[mbmi->filter_intra_mode_info.filter_intra_mode];
      else
        intra_dir = mbmi->mode;
      return x->mode_costs
          .intra_tx_type_costs[ext_tx_set][square_tx_size][intra_dir][tx_type];
    }
  }
  return 0;
}

static AOM_FORCE_INLINE void update_coeff_eob_facade(
    int *accu_rate, int64_t *accu_dist, int *eob, int *nz_num, int *nz_ci,
    int *si, TX_SIZE tx_size, TX_CLASS tx_class, int bhl, int width,
    int dc_sign_ctx, int64_t rdmult, int shift, const int16_t *dequant,
    const int16_t *__restrict scan,
    const LV_MAP_EOB_COST *__restrict txb_eob_costs,
    const LV_MAP_COEFF_COST *__restrict txb_costs,
    const tran_low_t *__restrict tcoeff, tran_low_t *__restrict qcoeff,
    tran_low_t *__restrict dqcoeff, uint8_t *__restrict levels, int sharpness,
    const qm_val_t *iqmatrix, const qm_val_t *qmatrix, int max_nz_num,
    int is_noise_pattern) {
  int s = *si;
  if (s < 0) return;
  int local_rate = *accu_rate;
  TxbEobCtx ctx = {
    rdmult, *accu_dist, txb_eob_costs,   txb_costs, dequant, tcoeff,
    qcoeff, dqcoeff,    levels,          iqmatrix,  qmatrix, nz_ci,
    *eob,   *nz_num,    local_rate,      bhl,       width,   dc_sign_ctx,
    shift,  sharpness,  is_noise_pattern
  };
  const intptr_t stride = (1 << bhl) + TX_PAD_HOR;
  const int8_t *const nz_map_ctx =
      (tx_class == TX_CLASS_2D) ? av1_nz_map_ctx_offset[tx_size] : NULL;
  const int (*base_cost)[8] = txb_costs->base_cost;
  while (s >= 0 && ctx.nz_num <= max_nz_num) {
    int ci;
    tran_low_t qc;
    int coeff_ctx;
    do {
      ci = scan[s];
      coeff_ctx = get_lower_levels_ctx_fast(levels, ci, bhl, stride, nz_map_ctx,
                                            tx_class);
      qc = qcoeff[ci];
      if (qc != 0) break;
      local_rate += base_cost[coeff_ctx][0];
    } while (--s >= 0);
    if (s < 0) break;
    ctx.accu_rate = local_rate;
    local_rate = update_coeff_eob_nz(s, ci, qc, coeff_ctx, tx_class, &ctx);
    --s;
  }
  *accu_rate = local_rate;
  *accu_dist = ctx.accu_dist;
  *eob = ctx.eob;
  *nz_num = ctx.nz_num;
  *si = s;
}

static AOM_FORCE_INLINE void update_coeff_simple_facade(
    int *accu_rate, int *si, int eob, TX_SIZE tx_size, TX_CLASS tx_class,
    int bhl, int64_t rdmult, int shift, const int16_t *dequant,
    const int16_t *__restrict scan,
    const LV_MAP_COEFF_COST *__restrict txb_costs,
    const tran_low_t *__restrict tcoeff, tran_low_t *__restrict qcoeff,
    tran_low_t *__restrict dqcoeff, uint8_t *__restrict levels, int sharpness,
    const qm_val_t *iqmatrix, const qm_val_t *qmatrix) {
  (void)eob;
  int s = *si;
  if (s < 1) return;
  int local_rate = *accu_rate;
  const TxbSimpleCtx ctx = { rdmult,  txb_costs, tcoeff,     qcoeff,
                             dqcoeff, levels,    iqmatrix,   qmatrix,
                             bhl,     shift,     dequant[1], sharpness };
  const intptr_t stride = (1 << bhl) + TX_PAD_HOR;
  const int8_t *const nz_map_ctx =
      (tx_class == TX_CLASS_2D) ? av1_nz_map_ctx_offset[tx_size] : NULL;
  const int (*base_cost)[8] = txb_costs->base_cost;
  while (s >= 1) {
    int ci;
    tran_low_t qc;
    int coeff_ctx;
    do {
      ci = scan[s];
      assert(ci > 0);
      coeff_ctx = get_lower_levels_ctx_simple_fast(levels, ci, bhl, stride,
                                                   nz_map_ctx, tx_class);
      qc = qcoeff[ci];
      if (qc != 0) break;
      local_rate += base_cost[coeff_ctx][0];
    } while (--s >= 1);
    if (s < 1) break;
    if (sharpness != 0 && (unsigned int)(qc + 1) <= 2) {
      local_rate += base_cost[coeff_ctx][1] + av1_cost_literal(1);
      --s;
      continue;
    }
    local_rate += update_coeff_simple_nz(ci, qc, coeff_ctx, tx_class, &ctx);
    --s;
  }
  *accu_rate = local_rate;
  *si = 0;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static int av1_optimize_txb_multi(const struct AV1_COMP *cpi, MACROBLOCK *x,
                                  int plane, int block, TX_SIZE tx_size,
                                  TX_TYPE tx_type, const TXB_CTX *const txb_ctx,
                                  int *rate_cost, int sharpness, int eob,
                                  int64_t rdmult, int is_noise_pattern) {
  MACROBLOCKD *xd = &x->e_mbd;
  const struct macroblock_plane *p = &x->plane[plane];
  const SCAN_ORDER *scan_order = get_scan(tx_size, tx_type);
  const int16_t *scan = scan_order->scan;
  const int shift = av1_get_tx_scale(tx_size);
  const int16_t *dequant = p->dequant_QTX;
  const qm_val_t *iqmatrix =
      tx_type < IDTX
          ? xd->plane[plane].seg_iqmatrix[xd->mi[0]->segment_id][tx_size]
          : NULL;
  const qm_val_t *qmatrix =
      (cpi->oxcf.tune_cfg.dist_metric == AOM_DIST_METRIC_QM_PSNR &&
       tx_type < IDTX)
          ? xd->plane[plane].seg_qmatrix[xd->mi[0]->segment_id][tx_size]
          : NULL;
  const int block_offset = BLOCK_OFFSET(block);
  tran_low_t *qcoeff = p->qcoeff + block_offset;
  tran_low_t *dqcoeff = p->dqcoeff + block_offset;
  const tran_low_t *tcoeff = p->coeff + block_offset;
  const CoeffCosts *coeff_costs = &x->coeff_costs;

  const AV1_COMMON *cm = &cpi->common;
  const PLANE_TYPE plane_type = get_plane_type(plane);
  const TX_SIZE txs_ctx = get_txsize_entropy_ctx(tx_size);
  const TX_CLASS tx_class = tx_type_to_class[tx_type];
  const int bhl = get_txb_bhl(tx_size);
  const int width = get_txb_wide(tx_size);
  const int height = get_txb_high(tx_size);
  assert(height == (1 << bhl));
  const LV_MAP_COEFF_COST *txb_costs =
      &coeff_costs->coeff_costs[txs_ctx][plane_type];
  const int eob_multi_size = txsize_log2_minus4[tx_size];
  const LV_MAP_EOB_COST *txb_eob_costs =
      &coeff_costs->eob_costs[eob_multi_size][plane_type];

  uint8_t levels_buf[TX_PAD_2D];
  uint8_t *const levels = set_levels(levels_buf, height);

  av1_txb_init_levels(qcoeff, width, height, levels);

  const int non_skip_cost = txb_costs->txb_skip_cost[txb_ctx->txb_skip_ctx][0];
  const int skip_cost = txb_costs->txb_skip_cost[txb_ctx->txb_skip_ctx][1];
  const int eob_cost = get_eob_cost(eob, txb_eob_costs, txb_costs, tx_class);
  int accu_rate = eob_cost;
  int64_t accu_dist = 0;
  int si = eob - 1;
  const int ci = scan[si];
  const tran_low_t qc = qcoeff[ci];
  const tran_low_t abs_qc = abs(qc);
  const int sign = qc < 0;
  const int max_nz_num = 2;
  int nz_num = 1;
  int nz_ci[3] = { ci, 0, 0 };
  if (abs_qc >= 2) {
    update_coeff_general(&accu_rate, &accu_dist, si, eob, tx_size, tx_class,
                         bhl, width, rdmult, shift, txb_ctx->dc_sign_ctx,
                         dequant, scan, txb_costs, tcoeff, qcoeff, dqcoeff,
                         levels, iqmatrix, qmatrix);
    --si;
  } else {
    assert(abs_qc == 1);
    const int coeff_ctx = get_lower_levels_ctx_eob(bhl, width, si);
    accu_rate +=
        get_coeff_cost_eob(ci, abs_qc, sign, coeff_ctx, txb_ctx->dc_sign_ctx,
                           txb_costs, bhl, tx_class);
    const tran_low_t tqc = tcoeff[ci];
    const tran_low_t dqc = dqcoeff[ci];
    if (qmatrix == NULL) {
      accu_dist +=
          ((int64_t)dqc * (dqc - (int64_t)tqc * 2)) * (1LL << (2 * shift));
    } else {
      const int64_t dist = get_coeff_dist(tqc, dqc, shift, qmatrix, ci);
      const int64_t dist0 = get_coeff_dist(tqc, 0, shift, qmatrix, ci);
      accu_dist += dist - dist0;
    }
    --si;
  }

#define UPDATE_COEFF_EOB_CASE(tx_class_literal)                              \
  case tx_class_literal:                                                     \
    update_coeff_eob_facade(                                                 \
        &accu_rate, &accu_dist, &eob, &nz_num, nz_ci, &si, tx_size,          \
        tx_class_literal, bhl, width, txb_ctx->dc_sign_ctx, rdmult, shift,   \
        dequant, scan, txb_eob_costs, txb_costs, tcoeff, qcoeff, dqcoeff,    \
        levels, sharpness, iqmatrix, qmatrix, max_nz_num, is_noise_pattern); \
    break
  if (si >= 0) {
    switch (tx_class) {
      UPDATE_COEFF_EOB_CASE(TX_CLASS_2D);
      UPDATE_COEFF_EOB_CASE(TX_CLASS_HORIZ);
      UPDATE_COEFF_EOB_CASE(TX_CLASS_VERT);
#undef UPDATE_COEFF_EOB_CASE
      default: assert(false);
    }
  }

  if (si == -1 && nz_num <= max_nz_num && sharpness == 0) {
    update_skip(&accu_rate, accu_dist, &eob, nz_num, nz_ci, rdmult, skip_cost,
                non_skip_cost, qcoeff, dqcoeff);
  } else if (si >= 1) {
#define UPDATE_COEFF_SIMPLE_CASE(tx_class_literal)                            \
  case tx_class_literal:                                                      \
    update_coeff_simple_facade(&accu_rate, &si, eob, tx_size,                 \
                               tx_class_literal, bhl, rdmult, shift, dequant, \
                               scan, txb_costs, tcoeff, qcoeff, dqcoeff,      \
                               levels, sharpness, iqmatrix, qmatrix);         \
    break
    switch (tx_class) {
      UPDATE_COEFF_SIMPLE_CASE(TX_CLASS_2D);
      UPDATE_COEFF_SIMPLE_CASE(TX_CLASS_HORIZ);
      UPDATE_COEFF_SIMPLE_CASE(TX_CLASS_VERT);
#undef UPDATE_COEFF_SIMPLE_CASE
      default: assert(false);
    }
  }

  // DC position
  if (si == 0) {
    // no need to update accu_dist because it's not used after this point
    int64_t dummy_dist = 0;
    update_coeff_general(&accu_rate, &dummy_dist, si, eob, tx_size, tx_class,
                         bhl, width, rdmult, shift, txb_ctx->dc_sign_ctx,
                         dequant, scan, txb_costs, tcoeff, qcoeff, dqcoeff,
                         levels, iqmatrix, qmatrix);
  }

  p->eobs[block] = eob;
  if (eob == 0) {
    accu_rate += skip_cost;
    p->txb_entropy_ctx[block] = 0;
  } else {
    const int tx_type_cost = get_tx_type_cost(x, xd, plane, tx_size, tx_type,
                                              cm->features.reduced_tx_set_used);
    accu_rate += non_skip_cost + tx_type_cost;
    p->txb_entropy_ctx[block] =
        av1_get_txb_entropy_context(qcoeff, scan_order, eob);
  }

  *rate_cost = accu_rate;
  return eob;
}

int av1_optimize_txb(const struct AV1_COMP *cpi, MACROBLOCK *x, int plane,
                     int block, TX_SIZE tx_size, TX_TYPE tx_type,
                     const TXB_CTX *const txb_ctx, int *rate_cost,
                     int sharpness) {
  MACROBLOCKD *xd = &x->e_mbd;
  const struct macroblock_plane *p = &x->plane[plane];
  const int eob = p->eobs[block];
  assert(eob > 0);

  const PLANE_TYPE plane_type = get_plane_type(plane);
  const MB_MODE_INFO *mbmi = xd->mi[0];
  const int is_inter = is_inter_block(mbmi);

  int is_noise_pattern = 0;
#if CONFIG_AV1_HIGHBITDEPTH
  if (xd->bd > 8 && sharpness == 3 && plane == AOM_PLANE_Y) {
    int64_t src_var, rec_var;
    av1_get_variance_stats(x, &src_var, &rec_var);
    if (src_var > rec_var) {
      const int num_pixels =
          block_size_wide[mbmi->bsize] * block_size_high[mbmi->bsize];
      const int64_t src_var_per_px = src_var / num_pixels;
      if (src_var_per_px < 64) {
        is_noise_pattern = 1;
      }
    }
  }
#endif

  const int rshift = (cpi->oxcf.tune_cfg.tuning == AOM_TUNE_IQ ||
                      cpi->oxcf.tune_cfg.tuning == AOM_TUNE_SSIMULACRA2)
                         ? 7
                         : (is_noise_pattern ? 6 : 5);

  const int (*trellis_rd_mult)[2] = cpi->sf.tx_sf.use_chroma_trellis_rd_mult
                                        ? plane_rd_mult_chroma
                                        : plane_rd_mult;
  const int64_t rdmult = ROUND_POWER_OF_TWO(
      (int64_t)x->rdmult * (8 - sharpness) *
          (trellis_rd_mult[is_inter][plane_type] << (2 * (xd->bd - 8))),
      rshift);

  if (eob > 1) {
    return av1_optimize_txb_multi(cpi, x, plane, block, tx_size, tx_type,
                                  txb_ctx, rate_cost, sharpness, eob, rdmult,
                                  is_noise_pattern);
  }

  // Fast path for DC-only blocks (eob == 1): evaluate DC level reduction
  // without initializing the 2D padded levels buffer.
  const int block_offset = BLOCK_OFFSET(block);
  tran_low_t *qcoeff = p->qcoeff + block_offset;
  tran_low_t *dqcoeff = p->dqcoeff + block_offset;
  const CoeffCosts *coeff_costs = &x->coeff_costs;
  const TX_SIZE txs_ctx = get_txsize_entropy_ctx(tx_size);
  const TX_CLASS tx_class = tx_type_to_class[tx_type];
  const LV_MAP_COEFF_COST *txb_costs =
      &coeff_costs->coeff_costs[txs_ctx][plane_type];
  const int eob_multi_size = txsize_log2_minus4[tx_size];
  const LV_MAP_EOB_COST *txb_eob_costs =
      &coeff_costs->eob_costs[eob_multi_size][plane_type];

  const int non_skip_cost = txb_costs->txb_skip_cost[txb_ctx->txb_skip_ctx][0];
  const int skip_cost = txb_costs->txb_skip_cost[txb_ctx->txb_skip_ctx][1];
  const int eob_cost = txb_eob_costs->eob_cost[tx_class != TX_CLASS_2D][0];
  const tran_low_t qc = qcoeff[0];
  const tran_low_t abs_qc = abs(qc);
  const int sign = qc < 0;
  int accu_rate = eob_cost;

  if (abs_qc == 1) {
    accu_rate += txb_costs->base_eob_cost[0][0] +
                 txb_costs->dc_sign_cost[txb_ctx->dc_sign_ctx][sign];
    if (sharpness == 0) {
      const tran_low_t tqc = p->coeff[block_offset];
      const tran_low_t dqc = dqcoeff[0];
      const int shift = av1_get_tx_scale(tx_size);
      const qm_val_t *qmatrix =
          (cpi->oxcf.tune_cfg.dist_metric == AOM_DIST_METRIC_QM_PSNR &&
           tx_type < IDTX)
              ? xd->plane[plane].seg_qmatrix[mbmi->segment_id][tx_size]
              : NULL;
      const int64_t dist = get_coeff_dist(tqc, dqc, shift, qmatrix, 0);
      const int64_t dist0 = get_coeff_dist(tqc, 0, shift, qmatrix, 0);
      const int64_t accu_dist = dist - dist0;
      if (RDCOST(rdmult, skip_cost, 0) <
          RDCOST(rdmult, accu_rate + non_skip_cost, accu_dist)) {
        qcoeff[0] = 0;
        dqcoeff[0] = 0;
        p->eobs[block] = 0;
        p->txb_entropy_ctx[block] = 0;
        *rate_cost = skip_cost;
        return 0;
      }
    }
  } else {
    const tran_low_t tqc = p->coeff[block_offset];
    const tran_low_t dqc = dqcoeff[0];
    const int shift = av1_get_tx_scale(tx_size);
    const qm_val_t *iqmatrix =
        tx_type < IDTX
            ? xd->plane[plane].seg_iqmatrix[mbmi->segment_id][tx_size]
            : NULL;
    const qm_val_t *qmatrix =
        (cpi->oxcf.tune_cfg.dist_metric == AOM_DIST_METRIC_QM_PSNR &&
         tx_type < IDTX)
            ? xd->plane[plane].seg_qmatrix[mbmi->segment_id][tx_size]
            : NULL;
    const int dc_sign_cost =
        txb_costs->dc_sign_cost[txb_ctx->dc_sign_ctx][sign];
    int rate =
        txb_costs->base_eob_cost[0][AOMMIN(abs_qc, 3) - 1] + dc_sign_cost;
    if (abs_qc > NUM_BASE_LEVELS) {
      rate += get_br_cost(abs_qc, txb_costs->lps_cost[0]);
    }
    const int dqv = get_dqv(p->dequant_QTX, 0, iqmatrix);
    tran_low_t qc_low, dqc_low;
    get_qc_dqc_low(abs_qc, sign, dqv, shift, &qc_low, &dqc_low);
    const tran_low_t abs_qc_low = abs_qc - 1;
    int rate_low =
        txb_costs->base_eob_cost[0][AOMMIN(abs_qc_low, 3) - 1] + dc_sign_cost;
    if (abs_qc_low > NUM_BASE_LEVELS) {
      rate_low += get_br_cost(abs_qc_low, txb_costs->lps_cost[0]);
    }
    int64_t dist_diff_0, dist_diff_low_0;
    if (qmatrix == NULL) {
      const int64_t tqc2 = (int64_t)tqc * 2;
      dist_diff_0 = ((int64_t)dqc * (dqc - tqc2)) * (1LL << (2 * shift));
      dist_diff_low_0 =
          ((int64_t)dqc_low * (dqc_low - tqc2)) * (1LL << (2 * shift));
    } else {
      const int64_t qm_val = qmatrix[0];
      const int64_t dist0 = get_coeff_dist_qm(tqc, 0, shift, qm_val);
      dist_diff_0 = get_coeff_dist_qm(tqc, dqc, shift, qm_val) - dist0;
      dist_diff_low_0 = get_coeff_dist_qm(tqc, dqc_low, shift, qm_val) - dist0;
    }
    const int64_t rd = RDCOST(rdmult, rate, dist_diff_0);
    const int64_t rd_low = RDCOST(rdmult, rate_low, dist_diff_low_0);
    int64_t accu_dist;
    if (rd_low < rd) {
      qcoeff[0] = qc_low;
      dqcoeff[0] = dqc_low;
      accu_rate += rate_low;
      accu_dist = dist_diff_low_0;
    } else {
      accu_rate += rate;
      accu_dist = dist_diff_0;
    }
    if (sharpness == 0) {
      if (RDCOST(rdmult, skip_cost, 0) <
          RDCOST(rdmult, accu_rate + non_skip_cost, accu_dist)) {
        qcoeff[0] = 0;
        dqcoeff[0] = 0;
        p->eobs[block] = 0;
        p->txb_entropy_ctx[block] = 0;
        *rate_cost = skip_cost;
        return 0;
      }
    }
  }

  const int tx_type_cost = get_tx_type_cost(
      x, xd, plane, tx_size, tx_type, cpi->common.features.reduced_tx_set_used);
  *rate_cost = accu_rate + non_skip_cost + tx_type_cost;
  p->eobs[block] = 1;
  p->txb_entropy_ctx[block] = av1_get_txb_entropy_context(qcoeff, NULL, 1);
  return 1;
}

#if TXB_RDOPT_HAS_NEON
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
#endif  // TXB_RDOPT_HAS_NEON

static TXB_INLINE int get_padded_idx_arith(const int pos, const int bhl) {
  return pos + ((pos >> bhl) << TX_PAD_HOR_LOG2);
}

// Local specialization of get_lower_levels_ctx_simple_fast (txb_common.h)
// using arithmetic index calculation in place of get_padded_idx. Keeping it
// local avoids altering common header helpers in this single-file change.
static TXB_INLINE int get_lower_levels_ctx_simple_arith(const uint8_t *levels,
                                                        int coeff_idx, int bhl,
                                                        intptr_t stride,
                                                        TX_SIZE tx_size,
                                                        TX_CLASS tx_class) {
  assert(coeff_idx > 0);
  assert(bhl >= MIN_TX_SIZE_LOG2 && bhl <= MAX_TX_SIZE_LOG2 - 1);
  assert(stride == ((intptr_t)1 << bhl) + TX_PAD_HOR);
  const uint8_t *const nb = levels + get_padded_idx_arith(coeff_idx, bhl);
  const uint8_t *const lvs = nb + stride;
  if (tx_class == TX_CLASS_2D) {
    const int8_t *const nz_map_ctx_offset = av1_nz_map_ctx_offset[tx_size];
    assert(nz_map_ctx_offset != NULL);
    const int offset = nz_map_ctx_offset[coeff_idx];
    if ((nb[1] | nb[2] | lvs[0] | lvs[1] | lvs[stride]) == 0) return offset;
    const int mag = clip_max3[lvs[0]] + clip_max3[nb[1]] + clip_max3[lvs[1]] +
                    clip_max3[lvs[stride]] + clip_max3[nb[2]];
    return offset + AOMMIN((mag + 1) >> 1, 4);
  } else if (tx_class == TX_CLASS_VERT) {
    const int offset = nz_map_ctx_offset_1d[coeff_idx & ((1 << bhl) - 1)];
    if ((lvs[0] | nb[1] | nb[2] | nb[3] | nb[4]) == 0) return offset;
    const int mag = clip_max3[lvs[0]] + clip_max3[nb[1]] + clip_max3[nb[2]] +
                    clip_max3[nb[3]] + clip_max3[nb[4]];
    return offset + AOMMIN((mag + 1) >> 1, 4);
  } else {
    assert(tx_class == TX_CLASS_HORIZ);
    const uint8_t *const lvs2 = lvs + stride;
    const int offset = nz_map_ctx_offset_1d[coeff_idx >> bhl];
    if ((lvs[0] | nb[1] | lvs2[0] | lvs2[stride] | lvs2[stride * 2]) == 0)
      return offset;
    const int mag = clip_max3[lvs[0]] + clip_max3[nb[1]] + clip_max3[lvs2[0]] +
                    clip_max3[lvs2[stride]] + clip_max3[lvs2[stride * 2]];
    return offset + AOMMIN((mag + 1) >> 1, 4);
  }
}

static TXB_INLINE int get_lower_levels_ctx_dc(const uint8_t *levels,
                                              intptr_t stride,
                                              TX_CLASS tx_class) {
  if (tx_class == TX_CLASS_2D) return 0;
  const uint8_t *const lvs = levels + stride;
  if (tx_class == TX_CLASS_VERT) {
    if ((lvs[0] | levels[1] | levels[2] | levels[3] | levels[4]) == 0)
      return nz_map_ctx_offset_1d[0];
    const int mag = clip_max3[lvs[0]] + clip_max3[levels[1]] +
                    clip_max3[levels[2]] + clip_max3[levels[3]] +
                    clip_max3[levels[4]];
    return nz_map_ctx_offset_1d[0] + AOMMIN((mag + 1) >> 1, 4);
  }
  assert(tx_class == TX_CLASS_HORIZ);
  const uint8_t *const lvs2 = lvs + stride;
  if ((lvs[0] | levels[1] | lvs2[0] | lvs2[stride] | lvs2[stride * 2]) == 0)
    return nz_map_ctx_offset_1d[0];
  const int mag = clip_max3[lvs[0]] + clip_max3[levels[1]] +
                  clip_max3[lvs2[0]] + clip_max3[lvs2[stride]] +
                  clip_max3[lvs2[stride * 2]];
  return nz_map_ctx_offset_1d[0] + AOMMIN((mag + 1) >> 1, 4);
}

static TXB_INLINE int warehouse_efficients_txb_high_eob(
    const tran_low_t *const __restrict qcoeff,
    const int16_t *const __restrict scan, const int eob,
    const uint8_t *const __restrict levels, const int bhl,
    const TXB_CTX *const txb_ctx, const LV_MAP_COEFF_COST *const coeff_costs,
    const TX_CLASS tx_class, const int8_t *const __restrict coeff_contexts,
    int cost) {
  assert(eob > 3);
  const int (*lps_cost)[COEFF_BASE_RANGE + 1 + COEFF_BASE_RANGE + 1] =
      coeff_costs->lps_cost;
  const int (*base_cost)[8] = coeff_costs->base_cost;
  int lit_count = 0;
  int c = eob - 2;
  do {
    const int pos = scan[c];
    const int coeff_ctx = (uint8_t)coeff_contexts[pos];
    const int level = abs(qcoeff[pos]);
    const int min_lvl = AOMMIN(level, 3);
    lit_count += (level != 0);
    cost += base_cost[coeff_ctx][min_lvl];
    if (level > NUM_BASE_LEVELS) {
      const int ctx = get_br_ctx_simple(levels, pos, bhl, tx_class);
      cost += get_br_cost(level, lps_cost[ctx]);
    }
  } while (--c != 0);
  cost += lit_count << AV1_PROB_COST_SHIFT;
  {
    const tran_low_t v = qcoeff[0];
    const int coeff_ctx =
        (tx_class == TX_CLASS_2D) ? 0 : (uint8_t)coeff_contexts[0];
    const int level = abs(v);
    cost += base_cost[coeff_ctx][AOMMIN(level, 3)];
    cost +=
        (v != 0) ? coeff_costs->dc_sign_cost[txb_ctx->dc_sign_ctx][v < 0] : 0;
    if (level > NUM_BASE_LEVELS) {
      const int ctx = get_br_ctx(levels, 0, bhl, tx_class);
      cost += get_br_cost(level, lps_cost[ctx]);
    }
  }
  return cost;
}

#if TXB_RDOPT_HAS_NEON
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

static TXB_INLINE uint64_t txb_neon_lookup16_raw(
    const uint8x16_t min_lvl, const uint8x16_t count, const uint8x16_t po_x4,
    const int16_t *const __restrict iscan, const int16x8_t v_eob_m1,
    const uint8x16_t dc_mask, const uint8x16_t v3,
    const uint8x16x4_t *const tbl_lo, const uint8x16x4_t *const tbl_hi,
    const int pos, uint8x16_t *const lo_out, uint8x16_t *const hi_out) {
  const int16x8_t is0 = vld1q_s16(&iscan[pos]);
  const int16x8_t is1 = vld1q_s16(&iscan[pos + 8]);
  const uint16x8_t m0 = vcgtq_s16(v_eob_m1, is0);
  const uint16x8_t m1 = vcgtq_s16(v_eob_m1, is1);
  const uint8x16_t active_mask = vandq_u8(
      vuzp1q_u8(vreinterpretq_u8_u16(m0), vreinterpretq_u8_u16(m1)), dc_mask);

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

static TXB_INLINE uint64_t txb_neon_lookup16(
    const uint8x16_t min_lvl, const uint8x16_t count, const uint8x16_t po_x4,
    const int16_t *const __restrict iscan, const int16x8_t v_eob_m1,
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

static TXB_INLINE int txb_neon_add_br16(
    uint64_t mask, const int pos, const tran_low_t *const __restrict qcoeff,
    const uint8_t *const __restrict levels, const int bhl,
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
  } else if (tx_class == TX_CLASS_HORIZ) {
    min_eob = (tx_size == TX_8X8) ? 20 : 16;
    mult = (tx_size == TX_8X8) ? 2 : 4;
  } else {
    min_eob = (bhl <= 3) ? 24 : 48;
    mult = 3;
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
  // any entry overflows uint16 or incoming cost is negative (Callers check >=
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

// Outlined to keep register pressure low in
// warehouse_efficients_txb_high_eob_neon.
static AOM_NOINLINE int warehouse_efficients_txb_high_eob_neon_1d(
    const tran_low_t *const __restrict qcoeff,
    const SCAN_ORDER *const __restrict scan_order, const int eob,
    const uint8_t *const __restrict levels, const uint32_t tx_info,
    const TXB_CTX *const txb_ctx, const LV_MAP_COEFF_COST *const coeff_costs,
    int cost) {
  const int bhl = txb_info_bhl(tx_info);
  const TX_CLASS tx_class = txb_info_tx_class(tx_info);
  const int n_cols = txb_info_n_cols(tx_info);
  // 1D tx types exist only up to 16x16 (av1_ext_tx_set_lookup, blockd.h).
  assert(tx_class != TX_CLASS_2D);
  assert(bhl >= 2 && bhl <= 4);
  assert(n_cols >= 1 && n_cols <= 16);
  const int16_t *const __restrict iscan = scan_order->iscan;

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
  const uint8x16_t v_ff = vdupq_n_u8(0xFF);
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
              txb_neon_lookup16(v_c0, cnt, po, iscan, v_eob_m1, v_ff, v3,
                                &tbl_lo, &tbl_hi, pos, &acc_lo, &acc_hi);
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
              txb_neon_lookup16(v01, cnt, po, iscan, v_eob_m1, v_ff, v3,
                                &tbl_lo, &tbl_hi, pos, &acc_lo, &acc_hi);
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
              txb_neon_lookup16(v01, cnt, po, iscan, v_eob_m1, v_ff, v3,
                                &tbl_lo, &tbl_hi, pos, &acc_lo, &acc_hi);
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
    const int stride = (1 << bhl) + TX_PAD_HOR;
    const int coeff_ctx = get_lower_levels_ctx_dc(levels, stride, tx_class);
    const int level = abs(v);
    cost += base_cost[coeff_ctx][AOMMIN(level, 3)];
    cost +=
        (v != 0) ? coeff_costs->dc_sign_cost[txb_ctx->dc_sign_ctx][v < 0] : 0;
    if (level > NUM_BASE_LEVELS) {
      const int br_ctx = get_br_ctx(levels, 0, bhl, tx_class);
      cost += get_br_cost(level, lps_cost[br_ctx]);
    }
  }

  return cost;
}

// Outlined to avoid register spills in warehouse_efficients_txb_high_eob_neon.
static AOM_NOINLINE int warehouse_efficients_txb_high_eob_neon_bhl5(
    const tran_low_t *const __restrict qcoeff,
    const SCAN_ORDER *const __restrict scan_order, const int eob,
    const uint8_t *const __restrict levels, const uint32_t tx_info,
    const TXB_CTX *const txb_ctx, const LV_MAP_COEFF_COST *const coeff_costs,
    int cost) {
  const TX_SIZE tx_size = txb_info_tx_size(tx_info);
  const int bhl = txb_info_bhl(tx_info);
  const int n_cols = txb_info_n_cols(tx_info);
  const int top_half_only = txb_info_top_half_only(tx_info);
  assert(txb_info_tx_class(tx_info) == TX_CLASS_2D);
  assert(bhl == 5);
  assert(n_cols >= 1 && n_cols <= 32);
  (void)bhl;
  const int16_t *const __restrict iscan = scan_order->iscan;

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
  const uint8x16_t v_ff = vdupq_n_u8(0xFF);
  const int16x8_t v_eob_m1 = vdupq_n_s16((int16_t)(eob - 1));
  uint8x16_t dc_mask = vld1q_u8(kTxbNeonDcMask);

  // min_eob = 24 guarantees >= 7 active columns; keeping pos = 0 in-loop
  // avoids duplicating both the top_half_only and full-column 32-row paths.
  uint16x8_t acc_lo = vdupq_n_u16(0);
  uint16x8_t acc_hi = vdupq_n_u16(0);

  const int total = n_cols << 5;
  assert(total > 0);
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

    int pos = 0;
    do {
      const uint8x16_t v_c2 = vminq_u8(vld1q_u8(lv + 72), v3);
      const uint8x16_t v_c2_r1 = vminq_u8(vld1q_u8(lv + 73), v3);
      const uint8x16_t v_c2_r2 = vminq_u8(vld1q_u8(lv + 74), v3);
      const uint8x16_t sum = vaddq_u8(s12_c0, vaddq_u8(s01_c1, v_c2));
      const uint8x16_t cnt = vminq_u8(vrshrq_n_u8(sum, 1), v4);
      const uint64_t m = txb_neon_lookup16(v_c0, cnt, vld1q_u8(*p_po), iscan,
                                           v_eob_m1, dc_mask, v3, &tbl_lo,
                                           &tbl_hi, pos, &acc_lo, &acc_hi);
      dc_mask = v_ff;
      if (m != 0) {
        cost += txb_neon_add_br16(m, pos, qcoeff, levels, 5, TX_CLASS_2D,
                                  lps_cost, pos < (2 << 5));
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
    int pos = 0;
    do {
      const uint8x16_t v0_c2 = vminq_u8(vld1q_u8(lv + 72), v3);
      const uint8x16_t v1_c2 = vminq_u8(vld1q_u8(lv + 88), v3);
      const uint8x16_t sum_lo = vaddq_u8(s12_lo_c0, vaddq_u8(s01_lo_c1, v0_c2));
      const uint8x16_t sum_hi = vaddq_u8(s12_hi_c0, vaddq_u8(s01_hi_c1, v1_c2));
      const uint8x16_t cnt_lo = vminq_u8(vrshrq_n_u8(sum_lo, 1), v4);
      const uint8x16_t cnt_hi = vminq_u8(vrshrq_n_u8(sum_hi, 1), v4);
      const uint64_t m0 = txb_neon_lookup16(
          v0_c0, cnt_lo, vld1q_u8(*p_po), iscan, v_eob_m1, dc_mask, v3, &tbl_lo,
          &tbl_hi, pos, &acc_lo, &acc_hi);
      dc_mask = v_ff;
      const uint64_t m1 = txb_neon_lookup16(
          v1_c0, cnt_hi, vld1q_u8(*p_po_hi), iscan, v_eob_m1, v_ff, v3, &tbl_lo,
          &tbl_hi, pos + 16, &acc_lo, &acc_hi);
      if ((m0 | m1) != 0) {
        if (m0 != 0)
          cost += txb_neon_add_br16(m0, pos, qcoeff, levels, 5, TX_CLASS_2D,
                                    lps_cost, pos < (2 << 5));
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
    cost +=
        (v != 0) ? coeff_costs->dc_sign_cost[txb_ctx->dc_sign_ctx][v < 0] : 0;
    if (level > NUM_BASE_LEVELS) {
      const int br_ctx = get_br_ctx(levels, 0, 5, TX_CLASS_2D);
      cost += get_br_cost(level, lps_cost[br_ctx]);
    }
  }
  return cost;
}

// Outlined to keep stack frame and I-cache footprint small in scalar callers.
static AOM_NOINLINE int warehouse_efficients_txb_high_eob_neon_2d(
    const tran_low_t *const __restrict qcoeff,
    const SCAN_ORDER *const __restrict scan_order, const int eob,
    const uint8_t *const __restrict levels, const uint32_t tx_info,
    const TXB_CTX *const txb_ctx, const LV_MAP_COEFF_COST *const coeff_costs,
    int cost) {
  const TX_SIZE tx_size = txb_info_tx_size(tx_info);
  const int bhl = txb_info_bhl(tx_info);
  const int n_cols = txb_info_n_cols(tx_info);
  assert(txb_info_tx_class(tx_info) == TX_CLASS_2D);
  assert(bhl >= 2 && bhl <= 4);
  assert(n_cols >= 1 && n_cols <= 32);
  const int16_t *const __restrict iscan = scan_order->iscan;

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
  const uint8x16_t v_ff = vdupq_n_u8(0xFF);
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
            txb_neon_lookup16(v_c0, cnt, vld1q_u8(*p_po), iscan, v_eob_m1, v_ff,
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
            txb_neon_lookup16(v01, cnt, po, iscan, v_eob_m1, v_ff, v3, &tbl_lo,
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
      // TX_4X4 dispatches to warehouse_efficients_txb_4x4_*_neon.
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
            txb_neon_lookup16(v01, cnt, po_40, iscan, v_eob_m1, v_ff, v3,
                              &tbl_lo, &tbl_hi, pos, &acc_lo, &acc_hi);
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
    cost +=
        (v != 0) ? coeff_costs->dc_sign_cost[txb_ctx->dc_sign_ctx][v < 0] : 0;
    if (level > NUM_BASE_LEVELS) {
      const int br_ctx = get_br_ctx(levels, 0, bhl, TX_CLASS_2D);
      cost += get_br_cost(level, lps_cost[br_ctx]);
    }
  }

  return cost;
}
#endif  // TXB_RDOPT_HAS_NEON

#if TXB_RDOPT_HAS_NEON
static TXB_INLINE uint8x16_t
txb_load_4x4_levels_neon(const tran_low_t *const __restrict qcoeff) {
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
static AOM_NOINLINE int warehouse_efficients_txb_4x4_direct_neon(
    const tran_low_t *const __restrict qcoeff, const TX_TYPE tx_type,
    const TX_CLASS tx_class, const TXB_CTX *const txb_ctx,
    const LV_MAP_COEFF_COST *const coeff_costs, const int eob, int cost) {
  assert(eob > 3 && eob <= 16);
  const int16_t *const __restrict scan = get_scan(TX_4X4, tx_type)->scan;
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
  cost += (v != 0) ? coeff_costs->dc_sign_cost[txb_ctx->dc_sign_ctx][v < 0] : 0;
  if (level > NUM_BASE_LEVELS) {
    const int ctx = (int)(br_lo & 0xFFU);
    cost += get_br_cost(level, lps_cost[ctx]);
  }
  return cost;
}

static TXB_INLINE int txb_neon_add_br16_4x4(
    uint64_t mask, const tran_low_t *const __restrict qcoeff,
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
static AOM_NOINLINE int warehouse_efficients_txb_4x4_vqtbl_1d_neon(
    const tran_low_t *const __restrict qcoeff, const TX_TYPE tx_type,
    const TX_CLASS tx_class, const TXB_CTX *const txb_ctx,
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
  const int16_t *const __restrict scan = scan_order->scan;
  const int16_t *const __restrict iscan = scan_order->iscan;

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
  cost += (v != 0) ? coeff_costs->dc_sign_cost[txb_ctx->dc_sign_ctx][v < 0] : 0;
  if (level > NUM_BASE_LEVELS) {
    const int ctx = txb_4x4_dc_br_ctx(lv_raw, tx_class);
    cost += get_br_cost(level, lps_cost[ctx]);
  }
  return cost;
}

// Outlined to keep 4x4 table setup and vqtbl costing out of
// av1_cost_coeffs_txb.
static AOM_NOINLINE int warehouse_efficients_txb_4x4_vqtbl_neon(
    const tran_low_t *const __restrict qcoeff, const TX_TYPE tx_type,
    const TXB_CTX *const txb_ctx, const LV_MAP_COEFF_COST *const coeff_costs,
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
  const int16_t *const __restrict scan = scan_order->scan;
  const int16_t *const __restrict iscan = scan_order->iscan;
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
  cost += (v != 0) ? coeff_costs->dc_sign_cost[txb_ctx->dc_sign_ctx][v < 0] : 0;
  if (level > NUM_BASE_LEVELS) {
    const int ctx = txb_4x4_dc_br_ctx(lv_raw, TX_CLASS_2D);
    cost += get_br_cost(level, lps_cost[ctx]);
  }
  return cost;
}
#endif  // TXB_RDOPT_HAS_NEON

// Outlined to keep high-eob scalar context map off the low-eob hot path.
static AOM_NOINLINE int warehouse_efficients_txb_high_eob_dispatch(
    const tran_low_t *const __restrict qcoeff,
    const int16_t *const __restrict scan, const int eob,
    const uint8_t *const __restrict levels, const TX_SIZE tx_size,
    const TX_CLASS tx_class, const TXB_CTX *const txb_ctx,
    const LV_MAP_COEFF_COST *const coeff_costs, int cost) {
  const int bhl = get_txb_bhl(tx_size);
  // Coded transform block dimensions are capped at 32x32 via
  // av1_get_adjusted_tx_size.
  DECLARE_ALIGNED(16, int8_t, coeff_contexts[32 * 32]);
  av1_get_nz_map_contexts(levels, scan, eob, tx_size, tx_class, coeff_contexts);
  switch (tx_class) {
    case TX_CLASS_2D:
      return warehouse_efficients_txb_high_eob(
          qcoeff, scan, eob, levels, bhl, txb_ctx, coeff_costs, TX_CLASS_2D,
          coeff_contexts, cost);
    case TX_CLASS_VERT:
      return warehouse_efficients_txb_high_eob(
          qcoeff, scan, eob, levels, bhl, txb_ctx, coeff_costs, TX_CLASS_VERT,
          coeff_contexts, cost);
    case TX_CLASS_HORIZ:
    default:
      return warehouse_efficients_txb_high_eob(
          qcoeff, scan, eob, levels, bhl, txb_ctx, coeff_costs, TX_CLASS_HORIZ,
          coeff_contexts, cost);
  }
}

static TXB_INLINE int warehouse_efficients_txb_low_eob(
    const tran_low_t *const __restrict qcoeff,
    const int16_t *const __restrict scan, const int eob,
    const uint8_t *const __restrict levels, const TX_SIZE tx_size,
    const int bhl, const TXB_CTX *const txb_ctx,
    const LV_MAP_COEFF_COST *const coeff_costs, const TX_CLASS tx_class,
    int cost) {
  assert(eob > 3);
  const int (*lps_cost)[COEFF_BASE_RANGE + 1 + COEFF_BASE_RANGE + 1] =
      coeff_costs->lps_cost;
  const int (*base_cost)[8] = coeff_costs->base_cost;
  const intptr_t stride = (1 << bhl) + TX_PAD_HOR;
  int lit_count = 0;
  int c = eob - 2;
  do {
    const int pos = scan[c];
    const int coeff_ctx = get_lower_levels_ctx_simple_arith(
        levels, pos, bhl, stride, tx_size, tx_class);
    const int level = abs(qcoeff[pos]);
    const int min_lvl = AOMMIN(level, 3);
    lit_count += (level != 0);
    cost += base_cost[coeff_ctx][min_lvl];
    if (level > NUM_BASE_LEVELS) {
      const int ctx = get_br_ctx_simple(levels, pos, bhl, tx_class);
      cost += get_br_cost(level, lps_cost[ctx]);
    }
  } while (--c != 0);
  cost += lit_count << AV1_PROB_COST_SHIFT;
  const tran_low_t v = qcoeff[0];
  const int coeff_ctx = get_lower_levels_ctx_dc(levels, stride, tx_class);
  const int level = abs(v);
  cost += base_cost[coeff_ctx][AOMMIN(level, 3)];
  cost += (v != 0) ? coeff_costs->dc_sign_cost[txb_ctx->dc_sign_ctx][v < 0] : 0;
  if (level > NUM_BASE_LEVELS) {
    const int ctx = get_br_ctx(levels, 0, bhl, tx_class);
    cost += get_br_cost(level, lps_cost[ctx]);
  }
  return cost;
}

// Outlined to keep av1_cost_coeffs_txb compact for the common eob <= 3 cases.
static AOM_NOINLINE int warehouse_efficients_txb_multi(
    const tran_low_t *const qcoeff, const TX_SIZE tx_size,
    const TXB_CTX *const txb_ctx, const int eob,
    const LV_MAP_COEFF_COST *const coeff_costs, const TX_TYPE tx_type,
    const TX_CLASS tx_class, int cost) {
  const int bhl = get_txb_bhl(tx_size);
  const int width = get_txb_wide(tx_size);
  const int height = get_txb_high(tx_size);
  const SCAN_ORDER *const scan_order = get_scan(tx_size, tx_type);
  const int16_t *const scan = scan_order->scan;
  uint8_t levels_buf[TX_PAD_2D];
  uint8_t *const levels = set_levels(levels_buf, height);

  av1_txb_init_levels(qcoeff, width, height, levels);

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

#if TXB_RDOPT_HAS_NEON
  // Try the NEON high-eob path before choosing between the scalar low-eob
  // loop and the full-block av1_get_nz_map_contexts fallback.
  if (eob > 15) {
    uint32_t meta;
    if (txb_neon_high_eob_meta(tx_size, bhl, tx_class, width, eob, &meta)) {
      const int neon_cost =
          (tx_class != TX_CLASS_2D) ? warehouse_efficients_txb_high_eob_neon_1d(
                                          qcoeff, scan_order, eob, levels, meta,
                                          txb_ctx, coeff_costs, cost)
          : (bhl == 5) ? warehouse_efficients_txb_high_eob_neon_bhl5(
                             qcoeff, scan_order, eob, levels, meta, txb_ctx,
                             coeff_costs, cost)
                       : warehouse_efficients_txb_high_eob_neon_2d(
                             qcoeff, scan_order, eob, levels, meta, txb_ctx,
                             coeff_costs, cost);
      if (neon_cost >= 0) return neon_cost;
    }
  }
#endif  // TXB_RDOPT_HAS_NEON

  const int orig_thresh = ((width << bhl) >> 4) + 3;
  if (eob <= orig_thresh) {
    switch (tx_class) {
      case TX_CLASS_2D:
        return warehouse_efficients_txb_low_eob(qcoeff, scan, eob, levels,
                                                tx_size, bhl, txb_ctx,
                                                coeff_costs, TX_CLASS_2D, cost);
      case TX_CLASS_VERT:
        return warehouse_efficients_txb_low_eob(
            qcoeff, scan, eob, levels, tx_size, bhl, txb_ctx, coeff_costs,
            TX_CLASS_VERT, cost);
      case TX_CLASS_HORIZ:
      default:
        return warehouse_efficients_txb_low_eob(
            qcoeff, scan, eob, levels, tx_size, bhl, txb_ctx, coeff_costs,
            TX_CLASS_HORIZ, cost);
    }
  }

  return warehouse_efficients_txb_high_eob_dispatch(
      qcoeff, scan, eob, levels, tx_size, tx_class, txb_ctx, coeff_costs, cost);
}

/*!\brief Estimate the entropy cost of transform coefficients using Laplacian
 * distribution.
 *
 * \ingroup coefficient_coding
 *
 * This function assumes each transform coefficient is of its own Laplacian
 * distribution and the coefficient is the only observation of the Laplacian
 * distribution.
 *
 * Based on that, each coefficient's coding cost can be estimated by computing
 * the entropy of the corresponding Laplacian distribution.
 *
 * This function then return the sum of the estimated entropy cost for all
 * coefficients in the transform block.
 *
 * Note that the entropy cost of end of block (eob) and transform type (tx_type)
 * are not included.
 *
 * \param[in]    x              Pointer to structure holding the data for the
                                current encoding macroblock
 * \param[in]    plane          The index of the current plane
 * \param[in]    block          The index of the current transform block in the
 * macroblock. It's defined by number of 4x4 units that have been coded before
 * the currernt transform block
 * \param[in]    tx_size        The transform size
 * \param[in]    tx_type        The transform type
 * \return       int            Estimated entropy cost of coefficients in the
 * transform block.
 */
static int av1_cost_coeffs_txb_estimate(const MACROBLOCK *x, const int plane,
                                        const int block, const TX_SIZE tx_size,
                                        const TX_TYPE tx_type) {
  assert(plane == 0);

  int cost = 0;
  const struct macroblock_plane *p = &x->plane[plane];
  const SCAN_ORDER *scan_order = get_scan(tx_size, tx_type);
  const int16_t *scan = scan_order->scan;
  tran_low_t *qcoeff = p->qcoeff + BLOCK_OFFSET(block);

  int eob = p->eobs[block];

  // coeffs
  int c = eob - 1;
  // eob
  {
    const int pos = scan[c];
    const tran_low_t v = abs(qcoeff[pos]) - 1;
    cost += (v << (AV1_PROB_COST_SHIFT + 2));
  }
  // other coeffs
  for (c = eob - 2; c >= 0; c--) {
    const int pos = scan[c];
    const tran_low_t v = abs(qcoeff[pos]);
    const int idx = AOMMIN(v, 14);

    cost += costLUT[idx];
  }

  // const_term does not contain DC, and log(e) does not contain eob, so both
  // (eob-1)
  cost += (const_term + loge_par) * (eob - 1);

  return cost;
}

static AOM_FORCE_INLINE int warehouse_efficients_txb_laplacian(
    const MACROBLOCK *x, const int plane, const int block,
    const TX_SIZE tx_size, const TXB_CTX *const txb_ctx, const int eob,
    const PLANE_TYPE plane_type, const LV_MAP_COEFF_COST *const coeff_costs,
    const MACROBLOCKD *const xd, const TX_TYPE tx_type, const TX_CLASS tx_class,
    int reduced_tx_set_used) {
  const int txb_skip_ctx = txb_ctx->txb_skip_ctx;

  const int eob_multi_size = txsize_log2_minus4[tx_size];
  const LV_MAP_EOB_COST *const eob_costs =
      &x->coeff_costs.eob_costs[eob_multi_size][plane_type];
  int cost = coeff_costs->txb_skip_cost[txb_skip_ctx][0];

  cost += get_tx_type_cost(x, xd, plane, tx_size, tx_type, reduced_tx_set_used);

  cost += get_eob_cost(eob, eob_costs, coeff_costs, tx_class);

  cost += av1_cost_coeffs_txb_estimate(x, plane, block, tx_size, tx_type);
  return cost;
}

// Outlined to isolate eob == 3 state from the eob <= 2 fast paths.
static AOM_NOINLINE int cost_coeffs_eob3(
    const tran_low_t *const __restrict qcoeff, const TX_SIZE tx_size,
    const TX_TYPE tx_type, const TX_CLASS tx_class,
    const TXB_CTX *const txb_ctx, const LV_MAP_COEFF_COST *const coeff_costs,
    int cost) {
  assert(tx_size < TX_SIZES_ALL);
  const int16_t *const scan = get_scan(tx_size, tx_type)->scan;
  const int (*lps_cost)[COEFF_BASE_RANGE + 1 + COEFF_BASE_RANGE + 1] =
      coeff_costs->lps_cost;
  const int (*base_cost)[8] = coeff_costs->base_cost;

  const int pos2 = scan[2];
  assert(pos2 == 1 || pos2 == (1 << get_txb_bhl(tx_size)) || pos2 == 2 ||
         pos2 == (2 << get_txb_bhl(tx_size)));
  const tran_low_t v2 = qcoeff[pos2];
  int lvl2_8 = 0;
  if (v2) {
    const int sign2 = AOMSIGN(v2);
    const int level2 = (v2 ^ sign2) - sign2;
    lvl2_8 = AOMMIN(level2, INT8_MAX);
    // Across all TX_SIZES_ALL x TX_TYPES, width >= 4 gives coeff_ctx2 == 1 and
    // pos2 in {1, 1<<bhl, 2, 2<<bhl} gives br_ctx2 == 7.
    cost += coeff_costs->base_eob_cost[1][AOMMIN(level2, 3) - 1];
    if (level2 > NUM_BASE_LEVELS) {
      cost += get_br_cost(level2, lps_cost[7]);
    }
    cost += av1_cost_literal(1);
  }

  static const uint8_t kEob3Ctx1_2d[TX_SIZES_ALL] = {
    1, 1, 1, 1, 1, 11, 16, 11, 16, 11, 16, 11, 16, 11, 16, 11, 16, 11, 16,
  };
  const int coeff_ctx1 =
      (tx_class == TX_CLASS_2D)
          ? kEob3Ctx1_2d[tx_size]
          : SIG_COEF_CONTEXTS_2D + ((AOMMIN(lvl2_8, 3) + 1) >> 1);

  const int pos1 = scan[1];
  assert(pos1 == 1 || pos1 == (1 << get_txb_bhl(tx_size)));
  const tran_low_t v1 = qcoeff[pos1];
  int lvl1_8 = 0;
  if (!v1) {
    cost += base_cost[coeff_ctx1][0];
  } else {
    const int sign1 = AOMSIGN(v1);
    const int level1 = (v1 ^ sign1) - sign1;
    lvl1_8 = AOMMIN(level1, INT8_MAX);
    if (level1 <= NUM_BASE_LEVELS) {
      cost += base_cost[coeff_ctx1][level1] + av1_cost_literal(1);
    } else {
      cost += base_cost[coeff_ctx1][3] + av1_cost_literal(1);
      const int ctx1 =
          (tx_class == TX_CLASS_2D) ? 7 : AOMMIN((lvl2_8 + 1) >> 1, 6) + 7;
      cost += get_br_cost(level1, lps_cost[ctx1]);
    }
  }

  const int coeff_ctx0 =
      (tx_class == TX_CLASS_2D)
          ? 0
          : SIG_COEF_CONTEXTS_2D + ((AOMMIN(lvl1_8, 3) + 1) >> 1);
  const tran_low_t v0 = qcoeff[0];
  if (!v0) {
    cost += base_cost[coeff_ctx0][0];
  } else {
    const int sign0 = AOMSIGN(v0);
    const int level0 = (v0 ^ sign0) - sign0;
    cost += base_cost[coeff_ctx0][AOMMIN(level0, 3)];
    const int sign01 = -sign0;
    cost += coeff_costs->dc_sign_cost[txb_ctx->dc_sign_ctx][sign01];
    if (level0 > NUM_BASE_LEVELS) {
      const int br_mag0 =
          (tx_class == TX_CLASS_2D) ? (lvl1_8 + lvl2_8) : lvl1_8;
      const int ctx0 = AOMMIN((br_mag0 + 1) >> 1, 6);
      cost += get_br_cost(level0, lps_cost[ctx0]);
    }
  }
  return cost;
}

int av1_cost_coeffs_txb(const MACROBLOCK *x, const int plane, const int block,
                        const TX_SIZE tx_size, const TX_TYPE tx_type,
                        const TXB_CTX *const txb_ctx, int reduced_tx_set_used) {
  const struct macroblock_plane *p = &x->plane[plane];
  const int eob = p->eobs[block];
  const TX_SIZE txs_ctx = get_txsize_entropy_ctx(tx_size);
  const PLANE_TYPE plane_type = get_plane_type(plane);
  const LV_MAP_COEFF_COST *const coeff_costs =
      &x->coeff_costs.coeff_costs[txs_ctx][plane_type];
  if (eob == 0) {
    return coeff_costs->txb_skip_cost[txb_ctx->txb_skip_ctx][1];
  }

  const MACROBLOCKD *const xd = &x->e_mbd;
  const TX_CLASS tx_class = tx_type_to_class[tx_type];
  const tran_low_t *const __restrict qcoeff = p->qcoeff + BLOCK_OFFSET(block);
  const int txb_skip_ctx = txb_ctx->txb_skip_ctx;
  const int eob_multi_size = txsize_log2_minus4[tx_size];
  const LV_MAP_EOB_COST *const eob_costs =
      &x->coeff_costs.eob_costs[eob_multi_size][plane_type];
  int cost = coeff_costs->txb_skip_cost[txb_skip_ctx][0];
  cost += get_tx_type_cost(x, xd, plane, tx_size, tx_type, reduced_tx_set_used);
  cost += get_eob_cost(eob, eob_costs, coeff_costs, tx_class);

  if (eob == 1) {
    const tran_low_t v = qcoeff[0];
    if (v) {
      const int sign = AOMSIGN(v);
      const int level = (v ^ sign) - sign;
      cost += coeff_costs->base_eob_cost[0][AOMMIN(level, 3) - 1];
      if (level > NUM_BASE_LEVELS) {
        cost += get_br_cost(level, coeff_costs->lps_cost[0]);
      }
      const int sign01 = -sign;
      cost += coeff_costs->dc_sign_cost[txb_ctx->dc_sign_ctx][sign01];
    }
    return cost;
  }

  if (eob == 2) {
    const int (*lps_cost)[COEFF_BASE_RANGE + 1 + COEFF_BASE_RANGE + 1] =
        coeff_costs->lps_cost;
    const int (*base_cost)[8] = coeff_costs->base_cost;
    const int pos1 = get_scan(tx_size, tx_type)->scan[1];
    assert(pos1 == 1 || pos1 == (1 << get_txb_bhl(tx_size)));
    const tran_low_t v1 = qcoeff[pos1];
    int level1 = 0;
    if (v1) {
      const int sign1 = AOMSIGN(v1);
      level1 = (v1 ^ sign1) - sign1;
      cost += coeff_costs->base_eob_cost[1][AOMMIN(level1, 3) - 1];
      if (level1 > NUM_BASE_LEVELS) {
        cost += get_br_cost(level1, lps_cost[7]);
      }
      cost += av1_cost_literal(1);
    }
    const tran_low_t v0 = qcoeff[0];
    const int coeff_ctx0 =
        (tx_class == TX_CLASS_2D)
            ? 0
            : SIG_COEF_CONTEXTS_2D + ((AOMMIN(level1, 3) + 1) >> 1);
    if (!v0) {
      cost += base_cost[coeff_ctx0][0];
    } else {
      const int sign0 = AOMSIGN(v0);
      const int level0 = (v0 ^ sign0) - sign0;
      cost += base_cost[coeff_ctx0][AOMMIN(level0, 3)];
      const int sign01 = -sign0;
      cost += coeff_costs->dc_sign_cost[txb_ctx->dc_sign_ctx][sign01];
      if (level0 > NUM_BASE_LEVELS) {
        const int ctx0 = (AOMMIN(level1, 11) + 1) >> 1;
        cost += get_br_cost(level0, lps_cost[ctx0]);
      }
    }
    return cost;
  }

  if (eob == 3) {
    return cost_coeffs_eob3(qcoeff, tx_size, tx_type, tx_class, txb_ctx,
                            coeff_costs, cost);
  }

#if TXB_RDOPT_HAS_NEON
  if (tx_size == TX_4X4) {
    if (eob >= 10) {
      const int neon_cost =
          (tx_class != TX_CLASS_2D)
              ? warehouse_efficients_txb_4x4_vqtbl_1d_neon(
                    qcoeff, tx_type, tx_class, txb_ctx, coeff_costs, eob, cost)
              : warehouse_efficients_txb_4x4_vqtbl_neon(
                    qcoeff, tx_type, txb_ctx, coeff_costs, eob, cost);
      if (neon_cost >= 0) return neon_cost;
    }
    return warehouse_efficients_txb_4x4_direct_neon(
        qcoeff, tx_type, tx_class, txb_ctx, coeff_costs, eob, cost);
  }
#endif  // TXB_RDOPT_HAS_NEON

  return warehouse_efficients_txb_multi(qcoeff, tx_size, txb_ctx, eob,
                                        coeff_costs, tx_type, tx_class, cost);
}

int av1_cost_coeffs_txb_laplacian(const MACROBLOCK *x, const int plane,
                                  const int block, const TX_SIZE tx_size,
                                  const TX_TYPE tx_type,
                                  const TXB_CTX *const txb_ctx,
                                  const int reduced_tx_set_used,
                                  const int adjust_eob) {
  const struct macroblock_plane *p = &x->plane[plane];
  int eob = p->eobs[block];

  if (adjust_eob) {
    const SCAN_ORDER *scan_order = get_scan(tx_size, tx_type);
    const int16_t *scan = scan_order->scan;
    tran_low_t *tcoeff = p->coeff + BLOCK_OFFSET(block);
    tran_low_t *qcoeff = p->qcoeff + BLOCK_OFFSET(block);
    tran_low_t *dqcoeff = p->dqcoeff + BLOCK_OFFSET(block);
    update_coeff_eob_fast(&eob, av1_get_tx_scale(tx_size), p->dequant_QTX, scan,
                          tcoeff, qcoeff, dqcoeff);
    p->eobs[block] = eob;
  }

  const TX_SIZE txs_ctx = get_txsize_entropy_ctx(tx_size);
  const PLANE_TYPE plane_type = get_plane_type(plane);
  const LV_MAP_COEFF_COST *const coeff_costs =
      &x->coeff_costs.coeff_costs[txs_ctx][plane_type];
  if (eob == 0) {
    return coeff_costs->txb_skip_cost[txb_ctx->txb_skip_ctx][1];
  }

  const MACROBLOCKD *const xd = &x->e_mbd;
  const TX_CLASS tx_class = tx_type_to_class[tx_type];

  return warehouse_efficients_txb_laplacian(
      x, plane, block, tx_size, txb_ctx, eob, plane_type, coeff_costs, xd,
      tx_type, tx_class, reduced_tx_set_used);
}
