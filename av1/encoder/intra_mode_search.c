/*
 * Copyright (c) 2020, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include <assert.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_ports/bitops.h"

#include "av1/common/av1_common_int.h"
#include "av1/common/cfl.h"
#include "av1/common/reconintra.h"

#include "av1/encoder/intra_mode_search.h"
#include "av1/encoder/intra_mode_search_utils.h"
#include "av1/encoder/palette.h"
#include "av1/encoder/speed_features.h"
#include "av1/encoder/tx_search.h"

// Even though there are 7 delta angles, this macro is set to 9 to facilitate
// the rd threshold check to prune -3 and 3 delta angles.
#define SIZE_OF_ANGLE_DELTA_RD_COST_ARRAY (2 * MAX_ANGLE_DELTA + 3)

/*!\cond */
// Split 7-bit lookup tables mapping allowed-mode enum bitmasks directly into
// search-order index bitmasks (uv_rd_search_mode_order for UV and
// y_idx_to_mode_angle for Y): lo covers bits [0..6], hi covers bits
// [7..13] / [7..12], and table[x] ORs (1u << search_idx(m)) for each set enum
// bit m. dir_mode_nibble_to_angle_mask maps a 4-bit directional mode nibble
// (V_PRED..D135_PRED or D113_PRED..D67_PRED) to 6-bit delta-angle groups.
static_assert(INTRA_MODES == 13, "LUTs assume 13 base intra modes");
static_assert(UV_INTRA_MODES == 14, "UV LUTs assume 14 UV intra modes");
static_assert(LUMA_MODE_COUNT == 61, "Y LUTs assume 61 luma intra modes");
static_assert(INTRA_MODE_END == 13, "Directional offset assumes 13 base modes");
static_assert(V_PRED == 1 && D67_PRED == 8,
              "Directional mask assumes V_PRED..D67_PRED in bits 1..8");
static_assert((int)UV_V_PRED == (int)V_PRED &&
                  (int)UV_D67_PRED == (int)D67_PRED,
              "UV directional modes must match V_PRED..D67_PRED");
static_assert(MAX_ANGLE_DELTA == 3,
              "Angle LUTs assume 6 non-zero delta angles per directional mode");

static const uint16_t uv_mode_to_idx_lo[128] = {
  0x0000u, 0x0001u, 0x0008u, 0x0009u, 0x0004u, 0x0005u, 0x000cu, 0x000du,
  0x2000u, 0x2001u, 0x2008u, 0x2009u, 0x2004u, 0x2005u, 0x200cu, 0x200du,
  0x0100u, 0x0101u, 0x0108u, 0x0109u, 0x0104u, 0x0105u, 0x010cu, 0x010du,
  0x2100u, 0x2101u, 0x2108u, 0x2109u, 0x2104u, 0x2105u, 0x210cu, 0x210du,
  0x1000u, 0x1001u, 0x1008u, 0x1009u, 0x1004u, 0x1005u, 0x100cu, 0x100du,
  0x3000u, 0x3001u, 0x3008u, 0x3009u, 0x3004u, 0x3005u, 0x300cu, 0x300du,
  0x1100u, 0x1101u, 0x1108u, 0x1109u, 0x1104u, 0x1105u, 0x110cu, 0x110du,
  0x3100u, 0x3101u, 0x3108u, 0x3109u, 0x3104u, 0x3105u, 0x310cu, 0x310du,
  0x0400u, 0x0401u, 0x0408u, 0x0409u, 0x0404u, 0x0405u, 0x040cu, 0x040du,
  0x2400u, 0x2401u, 0x2408u, 0x2409u, 0x2404u, 0x2405u, 0x240cu, 0x240du,
  0x0500u, 0x0501u, 0x0508u, 0x0509u, 0x0504u, 0x0505u, 0x050cu, 0x050du,
  0x2500u, 0x2501u, 0x2508u, 0x2509u, 0x2504u, 0x2505u, 0x250cu, 0x250du,
  0x1400u, 0x1401u, 0x1408u, 0x1409u, 0x1404u, 0x1405u, 0x140cu, 0x140du,
  0x3400u, 0x3401u, 0x3408u, 0x3409u, 0x3404u, 0x3405u, 0x340cu, 0x340du,
  0x1500u, 0x1501u, 0x1508u, 0x1509u, 0x1504u, 0x1505u, 0x150cu, 0x150du,
  0x3500u, 0x3501u, 0x3508u, 0x3509u, 0x3504u, 0x3505u, 0x350cu, 0x350du,
};

static const uint16_t uv_mode_to_idx_hi[128] = {
  0x0000u, 0x0200u, 0x0800u, 0x0a00u, 0x0010u, 0x0210u, 0x0810u, 0x0a10u,
  0x0040u, 0x0240u, 0x0840u, 0x0a40u, 0x0050u, 0x0250u, 0x0850u, 0x0a50u,
  0x0080u, 0x0280u, 0x0880u, 0x0a80u, 0x0090u, 0x0290u, 0x0890u, 0x0a90u,
  0x00c0u, 0x02c0u, 0x08c0u, 0x0ac0u, 0x00d0u, 0x02d0u, 0x08d0u, 0x0ad0u,
  0x0020u, 0x0220u, 0x0820u, 0x0a20u, 0x0030u, 0x0230u, 0x0830u, 0x0a30u,
  0x0060u, 0x0260u, 0x0860u, 0x0a60u, 0x0070u, 0x0270u, 0x0870u, 0x0a70u,
  0x00a0u, 0x02a0u, 0x08a0u, 0x0aa0u, 0x00b0u, 0x02b0u, 0x08b0u, 0x0ab0u,
  0x00e0u, 0x02e0u, 0x08e0u, 0x0ae0u, 0x00f0u, 0x02f0u, 0x08f0u, 0x0af0u,
  0x0002u, 0x0202u, 0x0802u, 0x0a02u, 0x0012u, 0x0212u, 0x0812u, 0x0a12u,
  0x0042u, 0x0242u, 0x0842u, 0x0a42u, 0x0052u, 0x0252u, 0x0852u, 0x0a52u,
  0x0082u, 0x0282u, 0x0882u, 0x0a82u, 0x0092u, 0x0292u, 0x0892u, 0x0a92u,
  0x00c2u, 0x02c2u, 0x08c2u, 0x0ac2u, 0x00d2u, 0x02d2u, 0x08d2u, 0x0ad2u,
  0x0022u, 0x0222u, 0x0822u, 0x0a22u, 0x0032u, 0x0232u, 0x0832u, 0x0a32u,
  0x0062u, 0x0262u, 0x0862u, 0x0a62u, 0x0072u, 0x0272u, 0x0872u, 0x0a72u,
  0x00a2u, 0x02a2u, 0x08a2u, 0x0aa2u, 0x00b2u, 0x02b2u, 0x08b2u, 0x0ab2u,
  0x00e2u, 0x02e2u, 0x08e2u, 0x0ae2u, 0x00f2u, 0x02f2u, 0x08f2u, 0x0af2u,
};

static const uint16_t y_mode_to_idx_lo[128] = {
  0x0000u, 0x0001u, 0x0004u, 0x0005u, 0x0002u, 0x0003u, 0x0006u, 0x0007u,
  0x1000u, 0x1001u, 0x1004u, 0x1005u, 0x1002u, 0x1003u, 0x1006u, 0x1007u,
  0x0080u, 0x0081u, 0x0084u, 0x0085u, 0x0082u, 0x0083u, 0x0086u, 0x0087u,
  0x1080u, 0x1081u, 0x1084u, 0x1085u, 0x1082u, 0x1083u, 0x1086u, 0x1087u,
  0x0800u, 0x0801u, 0x0804u, 0x0805u, 0x0802u, 0x0803u, 0x0806u, 0x0807u,
  0x1800u, 0x1801u, 0x1804u, 0x1805u, 0x1802u, 0x1803u, 0x1806u, 0x1807u,
  0x0880u, 0x0881u, 0x0884u, 0x0885u, 0x0882u, 0x0883u, 0x0886u, 0x0887u,
  0x1880u, 0x1881u, 0x1884u, 0x1885u, 0x1882u, 0x1883u, 0x1886u, 0x1887u,
  0x0200u, 0x0201u, 0x0204u, 0x0205u, 0x0202u, 0x0203u, 0x0206u, 0x0207u,
  0x1200u, 0x1201u, 0x1204u, 0x1205u, 0x1202u, 0x1203u, 0x1206u, 0x1207u,
  0x0280u, 0x0281u, 0x0284u, 0x0285u, 0x0282u, 0x0283u, 0x0286u, 0x0287u,
  0x1280u, 0x1281u, 0x1284u, 0x1285u, 0x1282u, 0x1283u, 0x1286u, 0x1287u,
  0x0a00u, 0x0a01u, 0x0a04u, 0x0a05u, 0x0a02u, 0x0a03u, 0x0a06u, 0x0a07u,
  0x1a00u, 0x1a01u, 0x1a04u, 0x1a05u, 0x1a02u, 0x1a03u, 0x1a06u, 0x1a07u,
  0x0a80u, 0x0a81u, 0x0a84u, 0x0a85u, 0x0a82u, 0x0a83u, 0x0a86u, 0x0a87u,
  0x1a80u, 0x1a81u, 0x1a84u, 0x1a85u, 0x1a82u, 0x1a83u, 0x1a86u, 0x1a87u,
};

static const uint16_t y_mode_to_idx_hi[64] = {
  0x0000u, 0x0100u, 0x0400u, 0x0500u, 0x0008u, 0x0108u, 0x0408u, 0x0508u,
  0x0020u, 0x0120u, 0x0420u, 0x0520u, 0x0028u, 0x0128u, 0x0428u, 0x0528u,
  0x0040u, 0x0140u, 0x0440u, 0x0540u, 0x0048u, 0x0148u, 0x0448u, 0x0548u,
  0x0060u, 0x0160u, 0x0460u, 0x0560u, 0x0068u, 0x0168u, 0x0468u, 0x0568u,
  0x0010u, 0x0110u, 0x0410u, 0x0510u, 0x0018u, 0x0118u, 0x0418u, 0x0518u,
  0x0030u, 0x0130u, 0x0430u, 0x0530u, 0x0038u, 0x0138u, 0x0438u, 0x0538u,
  0x0050u, 0x0150u, 0x0450u, 0x0550u, 0x0058u, 0x0158u, 0x0458u, 0x0558u,
  0x0070u, 0x0170u, 0x0470u, 0x0570u, 0x0078u, 0x0178u, 0x0478u, 0x0578u,
};

static const uint32_t dir_mode_nibble_to_angle_mask[16] = {
  0x00000000u, 0x0000003fu, 0x00000fc0u, 0x00000fffu, 0x0003f000u, 0x0003f03fu,
  0x0003ffc0u, 0x0003ffffu, 0x00fc0000u, 0x00fc003fu, 0x00fc0fc0u, 0x00fc0fffu,
  0x00fff000u, 0x00fff03fu, 0x00ffffc0u, 0x00ffffffu,
};

static const UV_PREDICTION_MODE uv_rd_search_mode_order[UV_INTRA_MODES] = {
  UV_DC_PRED,     UV_CFL_PRED,   UV_H_PRED,        UV_V_PRED,
  UV_SMOOTH_PRED, UV_PAETH_PRED, UV_SMOOTH_V_PRED, UV_SMOOTH_H_PRED,
  UV_D135_PRED,   UV_D203_PRED,  UV_D157_PRED,     UV_D67_PRED,
  UV_D113_PRED,   UV_D45_PRED,
};

// The bitmask corresponds to the filter intra modes as defined in enums.h
// FILTER_INTRA_MODE enumeration type. Setting a bit to 0 in the mask means to
// disable the evaluation of corresponding filter intra mode. The table
// av1_derived_filter_intra_mode_used_flag is used when speed feature
// prune_filter_intra_level is 1. The evaluated filter intra modes are union
// of the following:
// 1) FILTER_DC_PRED
// 2) mode that corresponds to best mode so far of DC_PRED, V_PRED, H_PRED,
// D157_PRED and PAETH_PRED. (Eg: FILTER_V_PRED if best mode so far is V_PRED).
static const uint8_t av1_derived_filter_intra_mode_used_flag[INTRA_MODES] = {
  0x01,  // DC_PRED:           0000 0001
  0x03,  // V_PRED:            0000 0011
  0x05,  // H_PRED:            0000 0101
  0x01,  // D45_PRED:          0000 0001
  0x01,  // D135_PRED:         0000 0001
  0x01,  // D113_PRED:         0000 0001
  0x09,  // D157_PRED:         0000 1001
  0x01,  // D203_PRED:         0000 0001
  0x01,  // D67_PRED:          0000 0001
  0x01,  // SMOOTH_PRED:       0000 0001
  0x01,  // SMOOTH_V_PRED:     0000 0001
  0x01,  // SMOOTH_H_PRED:     0000 0001
  0x11   // PAETH_PRED:        0001 0001
};

// The bitmask corresponds to the chroma intra modes as defined in enums.h
// UV_PREDICTION_MODE enumeration type. Setting a bit to 0 in the mask means to
// disable the evaluation of corresponding chroma intra mode. The table
// av1_derived_chroma_intra_mode_used_flag is used when speed feature
// prune_chroma_modes_using_luma_winner is enabled. The evaluated chroma
// intra modes are union of the following:
// 1) UV_DC_PRED
// 2) UV_SMOOTH_PRED
// 3) UV_CFL_PRED
// 4) mode that corresponds to luma intra mode winner (Eg : UV_V_PRED if luma
// intra mode winner is V_PRED).
static const uint16_t av1_derived_chroma_intra_mode_used_flag[INTRA_MODES] = {
  0x2201,  // DC_PRED:           0010 0010 0000 0001
  0x2203,  // V_PRED:            0010 0010 0000 0011
  0x2205,  // H_PRED:            0010 0010 0000 0101
  0x2209,  // D45_PRED:          0010 0010 0000 1001
  0x2211,  // D135_PRED:         0010 0010 0001 0001
  0x2221,  // D113_PRED:         0010 0010 0010 0001
  0x2241,  // D157_PRED:         0010 0010 0100 0001
  0x2281,  // D203_PRED:         0010 0010 1000 0001
  0x2301,  // D67_PRED:          0010 0011 0000 0001
  0x2201,  // SMOOTH_PRED:       0010 0010 0000 0001
  0x2601,  // SMOOTH_V_PRED:     0010 0110 0000 0001
  0x2a01,  // SMOOTH_H_PRED:     0010 1010 0000 0001
  0x3201   // PAETH_PRED:        0011 0010 0000 0001
};

DECLARE_ALIGNED(16, static const uint8_t, all_zeros[MAX_SB_SIZE]) = { 0 };
DECLARE_ALIGNED(16, static const uint16_t,
                highbd_all_zeros[MAX_SB_SIZE]) = { 0 };

int av1_calc_normalized_variance(aom_variance_fn_t vf, const uint8_t *const buf,
                                 const int stride, const int is_hbd) {
  unsigned int sse;

  if (is_hbd)
    return vf(buf, stride, CONVERT_TO_BYTEPTR(highbd_all_zeros), 0, &sse);
  else
    return vf(buf, stride, all_zeros, 0, &sse);
}

// Computes average of log(1 + variance) across 4x4 sub-blocks for source and
// reconstructed blocks.
static void compute_avg_log_variance(const AV1_COMP *const cpi, MACROBLOCK *x,
                                     const BLOCK_SIZE bs,
                                     double *avg_log_src_variance,
                                     double *avg_log_recon_variance) {
  const MACROBLOCKD *const xd = &x->e_mbd;
  const BLOCK_SIZE sb_size = cpi->common.seq_params->sb_size;
  const int mi_row_in_sb = x->e_mbd.mi_row & (mi_size_high[sb_size] - 1);
  const int mi_col_in_sb = x->e_mbd.mi_col & (mi_size_wide[sb_size] - 1);
  const int right_overflow =
      (xd->mb_to_right_edge < 0) ? ((-xd->mb_to_right_edge) >> 3) : 0;
  const int bottom_overflow =
      (xd->mb_to_bottom_edge < 0) ? ((-xd->mb_to_bottom_edge) >> 3) : 0;
  const int bw = (MI_SIZE * mi_size_wide[bs] - right_overflow);
  const int bh = (MI_SIZE * mi_size_high[bs] - bottom_overflow);
  const int is_hbd = is_cur_buf_hbd(xd);

  aom_variance_fn_t vf = cpi->ppi->fn_ptr[BLOCK_4X4].vf;
  for (int i = 0; i < bh; i += MI_SIZE) {
    const int r = mi_row_in_sb + (i >> MI_SIZE_LOG2);
    for (int j = 0; j < bw; j += MI_SIZE) {
      const int c = mi_col_in_sb + (j >> MI_SIZE_LOG2);
      const int mi_offset = r * mi_size_wide[sb_size] + c;
      Block4x4VarInfo *block_4x4_var_info =
          &x->src_var_info_of_4x4_sub_blocks[mi_offset];
      int src_var = block_4x4_var_info->var;
      double log_src_var = block_4x4_var_info->log_var;
      // Compute average of log(1 + variance) for the source block from 4x4
      // sub-block variance values. Calculate and store 4x4 sub-block variance
      // and log(1 + variance), if the values present in
      // src_var_of_4x4_sub_blocks are invalid. Reuse the same if it is readily
      // available with valid values.
      if (src_var < 0) {
        src_var = av1_calc_normalized_variance(
            vf, x->plane[0].src.buf + i * x->plane[0].src.stride + j,
            x->plane[0].src.stride, is_hbd);
        block_4x4_var_info->var = src_var;
        log_src_var = log1p(src_var / 16.0);
        block_4x4_var_info->log_var = log_src_var;
      } else {
        // When source variance is already calculated and available for
        // retrieval, check if log(1 + variance) is also available. If it is
        // available, then retrieve from buffer. Else, calculate the same and
        // store to the buffer.
        if (log_src_var < 0) {
          log_src_var = log1p(src_var / 16.0);
          block_4x4_var_info->log_var = log_src_var;
        }
      }
      *avg_log_src_variance += log_src_var;

      const int recon_var = av1_calc_normalized_variance(
          vf, xd->plane[0].dst.buf + i * xd->plane[0].dst.stride + j,
          xd->plane[0].dst.stride, is_hbd);
      *avg_log_recon_variance += log1p(recon_var / 16.0);
    }
  }

  const int blocks = (bw * bh) / 16;
  *avg_log_src_variance /= (double)blocks;
  *avg_log_recon_variance /= (double)blocks;
}

// Returns a factor to be applied to the RD value based on how well the
// reconstructed block variance matches the source variance.
static double intra_rd_variance_factor(const AV1_COMP *cpi, MACROBLOCK *x,
                                       BLOCK_SIZE bs) {
  double threshold = INTRA_RD_VAR_THRESH(cpi->oxcf.speed);
  // For non-positive threshold values, the comparison of source and
  // reconstructed variances with threshold evaluates to false
  // (src_var < threshold/rec_var < threshold) as these metrics are greater than
  // than 0. Hence further calculations are skipped.
  if (threshold <= 0) return 1.0;

  double variance_rd_factor = 1.0;
  double avg_log_src_variance = 0.0;
  double avg_log_recon_variance = 0.0;
  double var_diff = 0.0;

  compute_avg_log_variance(cpi, x, bs, &avg_log_src_variance,
                           &avg_log_recon_variance);

  // Dont allow 0 to prevent / 0 below.
  avg_log_src_variance += 0.000001;
  avg_log_recon_variance += 0.000001;

  if (avg_log_src_variance >= avg_log_recon_variance) {
    var_diff = (avg_log_src_variance - avg_log_recon_variance);
    if ((var_diff > 0.5) && (avg_log_recon_variance < threshold)) {
      variance_rd_factor = 1.0 + ((var_diff * 2) / avg_log_src_variance);
    }
  } else {
    var_diff = (avg_log_recon_variance - avg_log_src_variance);
    if ((var_diff > 0.5) && (avg_log_src_variance < threshold)) {
      variance_rd_factor = 1.0 + (var_diff / (2 * avg_log_src_variance));
    }
  }

  // Limit adjustment;
  variance_rd_factor = AOMMIN(3.0, variance_rd_factor);

  return variance_rd_factor;
}

// Helper for ALLINTRA variance RD adjustment.
static inline int64_t apply_allintra_variance_factor(const AV1_COMP *const cpi,
                                                     MACROBLOCK *const x,
                                                     BLOCK_SIZE bsize,
                                                     int64_t this_rd) {
  return (int64_t)(this_rd * intra_rd_variance_factor(cpi, x, bsize));
}
/*!\endcond */

// Outlined with AOM_NOINLINE to reduce caller stack frame and code size.
/*!\brief Search for the best filter_intra mode when coding intra frame.
 *
 * \ingroup intra_mode_search
 * \callergraph
 * This function loops through all filter_intra modes to find the best one.
 *
 * \return Returns 1 if a new filter_intra mode is selected; 0 otherwise.
 */
static AOM_NOINLINE int rd_pick_filter_intra_sby(
    const AV1_COMP *const cpi, MACROBLOCK *x, int *rate, int *rate_tokenonly,
    int64_t *distortion, uint8_t *skippable, BLOCK_SIZE bsize, int mode_cost,
    PREDICTION_MODE best_mode_so_far, int64_t *best_rd, int64_t *best_model_rd,
    PICK_MODE_CONTEXT *ctx) {
  const int prune_level = cpi->sf.intra_sf.prune_filter_intra_level;
  assert(prune_level != 2);

  MACROBLOCKD *const xd = &x->e_mbd;
  MB_MODE_INFO *const mbmi = xd->mi[0];
  int filter_intra_selected_flag = 0;
  TX_SIZE best_tx_size = TX_8X8;
  FILTER_INTRA_MODE_INFO filter_intra_mode_info;
  // Filter intra is only allowed for width <= 32 && height <= 32 (<= 64 4x4s).
  enum { kMaxFilterIntra4x4Blocks = (32 / MI_SIZE) * (32 / MI_SIZE) };
  assert(ctx->num_4x4_blk <= kMaxFilterIntra4x4Blocks);
  assert(best_mode_so_far < INTRA_MODES);
  uint8_t best_tx_type_map[kMaxFilterIntra4x4Blocks];
  av1_zero(filter_intra_mode_info);
  mbmi->filter_intra_mode_info.use_filter_intra = 1;
  mbmi->mode = DC_PRED;
  mbmi->palette_mode_info.palette_size[0] = 0;

  // Skip the evaluation of filter-intra if cached MB_MODE_INFO does not have
  // filter-intra as winner.
  if (x->use_mb_mode_cache &&
      !x->mb_mode_cache->filter_intra_mode_info.use_filter_intra)
    return 0;

  uint32_t active_mask =
      (prune_level == 1)
          ? (uint32_t)av1_derived_filter_intra_mode_used_flag[best_mode_so_far]
          : ((1u << FILTER_INTRA_MODES) - 1u);
  if (x->use_mb_mode_cache) {
    assert(x->mb_mode_cache->filter_intra_mode_info.filter_intra_mode <
           FILTER_INTRA_MODES);
    active_mask &=
        (1u << x->mb_mode_cache->filter_intra_mode_info.filter_intra_mode);
  }

  const int is_allintra = (cpi->oxcf.mode == ALLINTRA) &&
                          (INTRA_RD_VAR_THRESH(cpi->oxcf.speed) > 0);
  const int multi_winner_mode_type =
      cpi->sf.winner_mode_sf.multi_winner_mode_type;
  int64_t cur_best_rd = *best_rd;
  int64_t cur_best_model_rd = *best_model_rd;

  while (active_mask != 0u) {
    const FILTER_INTRA_MODE mode = (FILTER_INTRA_MODE)aom_ctz(active_mask);
    active_mask &= active_mask - 1u;
    int64_t this_rd;
    RD_STATS tokenonly_rd_stats;
    mbmi->filter_intra_mode_info.filter_intra_mode = mode;

    if (model_intra_yrd_and_prune(cpi, x, bsize, &cur_best_model_rd)) continue;

    av1_pick_uniform_tx_size_type_yrd(cpi, x, &tokenonly_rd_stats, bsize,
                                      cur_best_rd);
    if (tokenonly_rd_stats.rate == INT_MAX) continue;
    const int this_rate =
        tokenonly_rd_stats.rate +
        intra_mode_info_cost_y(cpi, x, mbmi, bsize, mode_cost, 0);
    this_rd = RDCOST(x->rdmult, this_rate, tokenonly_rd_stats.dist);

    // Visual quality adjustment based on recon vs source variance.
    if (is_allintra && (this_rd != INT64_MAX)) {
      this_rd = apply_allintra_variance_factor(cpi, x, bsize, this_rd);
    }

    // Collect mode stats for multiwinner mode processing
    const int txfm_search_done = 1;
    store_winner_mode_stats(cpi, x, mbmi, NULL, NULL, NULL, 0, NULL, bsize,
                            this_rd, multi_winner_mode_type, txfm_search_done);
    if (this_rd < cur_best_rd) {
      cur_best_rd = this_rd;
      best_tx_size = mbmi->tx_size;
      filter_intra_mode_info = mbmi->filter_intra_mode_info;
      av1_copy_array(best_tx_type_map, xd->tx_type_map, ctx->num_4x4_blk);
      *rate = this_rate;
      *rate_tokenonly = tokenonly_rd_stats.rate;
      *distortion = tokenonly_rd_stats.dist;
      *skippable = tokenonly_rd_stats.skip_txfm;
      filter_intra_selected_flag = 1;
    }
  }

  *best_model_rd = cur_best_model_rd;
  if (filter_intra_selected_flag) {
    *best_rd = cur_best_rd;
    mbmi->mode = DC_PRED;
    mbmi->tx_size = best_tx_size;
    mbmi->filter_intra_mode_info = filter_intra_mode_info;
    av1_copy_array(ctx->tx_type_map, best_tx_type_map, ctx->num_4x4_blk);
    return 1;
  }
  return 0;
}

void av1_count_colors(const uint8_t *src, int stride, int rows, int cols,
                      int *val_count, int *num_colors) {
  const int max_pix_val = 1 << 8;
  memset(val_count, 0, max_pix_val * sizeof(val_count[0]));
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const int this_val = src[r * stride + c];
      assert(this_val < max_pix_val);
      ++val_count[this_val];
    }
  }
  int n = 0;
  for (int i = 0; i < max_pix_val; ++i) {
    if (val_count[i]) ++n;
  }
  *num_colors = n;
}

void av1_count_colors_highbd(const uint8_t *src8, int stride, int rows,
                             int cols, int bit_depth, int *val_count,
                             int *bin_val_count, int *num_color_bins,
                             int *num_colors) {
  assert(bit_depth <= 12);
  const int max_bin_val = 1 << 8;
  const int max_pix_val = 1 << bit_depth;
  const uint16_t *src = CONVERT_TO_SHORTPTR(src8);
  memset(bin_val_count, 0, max_bin_val * sizeof(val_count[0]));
  if (val_count != NULL)
    memset(val_count, 0, max_pix_val * sizeof(val_count[0]));
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      /*
       * Down-convert the pixels to 8-bit domain before counting.
       * This provides consistency of behavior for palette search
       * between lbd and hbd encodes. This down-converted pixels
       * are only used for calculating the threshold (n).
       */
      const int this_val = ((src[r * stride + c]) >> (bit_depth - 8));
      assert(this_val < max_bin_val);
      if (this_val >= max_bin_val) continue;
      ++bin_val_count[this_val];
      if (val_count != NULL) ++val_count[(src[r * stride + c])];
    }
  }
  int n = 0;
  // Count the colors based on 8-bit domain used to gate the palette path
  for (int i = 0; i < max_bin_val; ++i) {
    if (bin_val_count[i]) ++n;
  }
  *num_color_bins = n;

  // Count the actual hbd colors used to create top_colors
  n = 0;
  if (val_count != NULL) {
    for (int i = 0; i < max_pix_val; ++i) {
      if (val_count[i]) ++n;
    }
    *num_colors = n;
  }
}

bool av1_count_colors_with_threshold(const uint8_t *src, int stride, int rows,
                                     int cols, int num_colors_threshold,
                                     int *num_colors) {
  bool has_color[1 << 8] = { false };
  *num_colors = 0;

  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const int this_val = src[r * stride + c];
      if (!has_color[this_val]) {
        has_color[this_val] = true;
        (*num_colors)++;
        if (*num_colors > num_colors_threshold) {
          // We're over the threshold, so we can exit early
          return false;
        }
      }
    }
  }
  return true;
}

/*!\cond */
#define PACK_Y_MODE_ANGLE(m, a) \
  ((uint16_t)((uint8_t)(m) | ((uint16_t)(uint8_t)(int8_t)(a) << 8)))
static const uint16_t y_idx_to_mode_angle[2][LUMA_MODE_COUNT] = {
  {
      PACK_Y_MODE_ANGLE(DC_PRED, 0),       PACK_Y_MODE_ANGLE(H_PRED, 0),
      PACK_Y_MODE_ANGLE(V_PRED, 0),        PACK_Y_MODE_ANGLE(SMOOTH_PRED, 0),
      PACK_Y_MODE_ANGLE(PAETH_PRED, 0),    PACK_Y_MODE_ANGLE(SMOOTH_V_PRED, 0),
      PACK_Y_MODE_ANGLE(SMOOTH_H_PRED, 0), PACK_Y_MODE_ANGLE(D135_PRED, 0),
      PACK_Y_MODE_ANGLE(D203_PRED, 0),     PACK_Y_MODE_ANGLE(D157_PRED, 0),
      PACK_Y_MODE_ANGLE(D67_PRED, 0),      PACK_Y_MODE_ANGLE(D113_PRED, 0),
      PACK_Y_MODE_ANGLE(D45_PRED, 0),      PACK_Y_MODE_ANGLE(V_PRED, -3),
      PACK_Y_MODE_ANGLE(V_PRED, -2),       PACK_Y_MODE_ANGLE(V_PRED, -1),
      PACK_Y_MODE_ANGLE(V_PRED, 1),        PACK_Y_MODE_ANGLE(V_PRED, 2),
      PACK_Y_MODE_ANGLE(V_PRED, 3),        PACK_Y_MODE_ANGLE(H_PRED, -3),
      PACK_Y_MODE_ANGLE(H_PRED, -2),       PACK_Y_MODE_ANGLE(H_PRED, -1),
      PACK_Y_MODE_ANGLE(H_PRED, 1),        PACK_Y_MODE_ANGLE(H_PRED, 2),
      PACK_Y_MODE_ANGLE(H_PRED, 3),        PACK_Y_MODE_ANGLE(D45_PRED, -3),
      PACK_Y_MODE_ANGLE(D45_PRED, -2),     PACK_Y_MODE_ANGLE(D45_PRED, -1),
      PACK_Y_MODE_ANGLE(D45_PRED, 1),      PACK_Y_MODE_ANGLE(D45_PRED, 2),
      PACK_Y_MODE_ANGLE(D45_PRED, 3),      PACK_Y_MODE_ANGLE(D135_PRED, -3),
      PACK_Y_MODE_ANGLE(D135_PRED, -2),    PACK_Y_MODE_ANGLE(D135_PRED, -1),
      PACK_Y_MODE_ANGLE(D135_PRED, 1),     PACK_Y_MODE_ANGLE(D135_PRED, 2),
      PACK_Y_MODE_ANGLE(D135_PRED, 3),     PACK_Y_MODE_ANGLE(D113_PRED, -3),
      PACK_Y_MODE_ANGLE(D113_PRED, -2),    PACK_Y_MODE_ANGLE(D113_PRED, -1),
      PACK_Y_MODE_ANGLE(D113_PRED, 1),     PACK_Y_MODE_ANGLE(D113_PRED, 2),
      PACK_Y_MODE_ANGLE(D113_PRED, 3),     PACK_Y_MODE_ANGLE(D157_PRED, -3),
      PACK_Y_MODE_ANGLE(D157_PRED, -2),    PACK_Y_MODE_ANGLE(D157_PRED, -1),
      PACK_Y_MODE_ANGLE(D157_PRED, 1),     PACK_Y_MODE_ANGLE(D157_PRED, 2),
      PACK_Y_MODE_ANGLE(D157_PRED, 3),     PACK_Y_MODE_ANGLE(D203_PRED, -3),
      PACK_Y_MODE_ANGLE(D203_PRED, -2),    PACK_Y_MODE_ANGLE(D203_PRED, -1),
      PACK_Y_MODE_ANGLE(D203_PRED, 1),     PACK_Y_MODE_ANGLE(D203_PRED, 2),
      PACK_Y_MODE_ANGLE(D203_PRED, 3),     PACK_Y_MODE_ANGLE(D67_PRED, -3),
      PACK_Y_MODE_ANGLE(D67_PRED, -2),     PACK_Y_MODE_ANGLE(D67_PRED, -1),
      PACK_Y_MODE_ANGLE(D67_PRED, 1),      PACK_Y_MODE_ANGLE(D67_PRED, 2),
      PACK_Y_MODE_ANGLE(D67_PRED, 3),
  },
  {
      PACK_Y_MODE_ANGLE(DC_PRED, 0),       PACK_Y_MODE_ANGLE(H_PRED, 0),
      PACK_Y_MODE_ANGLE(V_PRED, 0),        PACK_Y_MODE_ANGLE(SMOOTH_PRED, 0),
      PACK_Y_MODE_ANGLE(PAETH_PRED, 0),    PACK_Y_MODE_ANGLE(SMOOTH_V_PRED, 0),
      PACK_Y_MODE_ANGLE(SMOOTH_H_PRED, 0), PACK_Y_MODE_ANGLE(D135_PRED, 0),
      PACK_Y_MODE_ANGLE(D203_PRED, 0),     PACK_Y_MODE_ANGLE(D157_PRED, 0),
      PACK_Y_MODE_ANGLE(D67_PRED, 0),      PACK_Y_MODE_ANGLE(D113_PRED, 0),
      PACK_Y_MODE_ANGLE(D45_PRED, 0),      PACK_Y_MODE_ANGLE(V_PRED, -2),
      PACK_Y_MODE_ANGLE(V_PRED, 2),        PACK_Y_MODE_ANGLE(V_PRED, -3),
      PACK_Y_MODE_ANGLE(V_PRED, -1),       PACK_Y_MODE_ANGLE(V_PRED, 1),
      PACK_Y_MODE_ANGLE(V_PRED, 3),        PACK_Y_MODE_ANGLE(H_PRED, -2),
      PACK_Y_MODE_ANGLE(H_PRED, 2),        PACK_Y_MODE_ANGLE(H_PRED, -3),
      PACK_Y_MODE_ANGLE(H_PRED, -1),       PACK_Y_MODE_ANGLE(H_PRED, 1),
      PACK_Y_MODE_ANGLE(H_PRED, 3),        PACK_Y_MODE_ANGLE(D45_PRED, -2),
      PACK_Y_MODE_ANGLE(D45_PRED, 2),      PACK_Y_MODE_ANGLE(D45_PRED, -3),
      PACK_Y_MODE_ANGLE(D45_PRED, -1),     PACK_Y_MODE_ANGLE(D45_PRED, 1),
      PACK_Y_MODE_ANGLE(D45_PRED, 3),      PACK_Y_MODE_ANGLE(D135_PRED, -2),
      PACK_Y_MODE_ANGLE(D135_PRED, 2),     PACK_Y_MODE_ANGLE(D135_PRED, -3),
      PACK_Y_MODE_ANGLE(D135_PRED, -1),    PACK_Y_MODE_ANGLE(D135_PRED, 1),
      PACK_Y_MODE_ANGLE(D135_PRED, 3),     PACK_Y_MODE_ANGLE(D113_PRED, -2),
      PACK_Y_MODE_ANGLE(D113_PRED, 2),     PACK_Y_MODE_ANGLE(D113_PRED, -3),
      PACK_Y_MODE_ANGLE(D113_PRED, -1),    PACK_Y_MODE_ANGLE(D113_PRED, 1),
      PACK_Y_MODE_ANGLE(D113_PRED, 3),     PACK_Y_MODE_ANGLE(D157_PRED, -2),
      PACK_Y_MODE_ANGLE(D157_PRED, 2),     PACK_Y_MODE_ANGLE(D157_PRED, -3),
      PACK_Y_MODE_ANGLE(D157_PRED, -1),    PACK_Y_MODE_ANGLE(D157_PRED, 1),
      PACK_Y_MODE_ANGLE(D157_PRED, 3),     PACK_Y_MODE_ANGLE(D203_PRED, -2),
      PACK_Y_MODE_ANGLE(D203_PRED, 2),     PACK_Y_MODE_ANGLE(D203_PRED, -3),
      PACK_Y_MODE_ANGLE(D203_PRED, -1),    PACK_Y_MODE_ANGLE(D203_PRED, 1),
      PACK_Y_MODE_ANGLE(D203_PRED, 3),     PACK_Y_MODE_ANGLE(D67_PRED, -2),
      PACK_Y_MODE_ANGLE(D67_PRED, 2),      PACK_Y_MODE_ANGLE(D67_PRED, -3),
      PACK_Y_MODE_ANGLE(D67_PRED, -1),     PACK_Y_MODE_ANGLE(D67_PRED, 1),
      PACK_Y_MODE_ANGLE(D67_PRED, 3),
  },
};
#undef PACK_Y_MODE_ANGLE
/*!\endcond */

void set_y_mode_and_delta_angle(const int mode_idx, MB_MODE_INFO *const mbmi,
                                int reorder_delta_angle_eval) {
  assert(mode_idx >= 0 && mode_idx < LUMA_MODE_COUNT);
  const uint16_t ma =
      y_idx_to_mode_angle[reorder_delta_angle_eval != 0][mode_idx];
  mbmi->mode = (PREDICTION_MODE)(ma & 0xffu);
  mbmi->angle_delta[PLANE_TYPE_Y] = (int8_t)(ma >> 8);
}

static inline int get_model_rd_index_for_pruning(
    const MACROBLOCK *const x,
    const INTRA_MODE_SPEED_FEATURES *const intra_sf) {
  const int top_intra_model_count_allowed =
      intra_sf->top_intra_model_count_allowed;
  if (!intra_sf->adapt_top_model_rd_count_using_neighbors)
    return top_intra_model_count_allowed - 1;

  const MACROBLOCKD *const xd = &x->e_mbd;
  const PREDICTION_MODE mode = xd->mi[0]->mode;
  int model_rd_index_for_pruning = top_intra_model_count_allowed - 1;
  int is_left_mode_neq_cur_mode = 0, is_above_mode_neq_cur_mode = 0;
  if (xd->left_available)
    is_left_mode_neq_cur_mode = xd->left_mbmi->mode != mode;
  if (xd->up_available)
    is_above_mode_neq_cur_mode = xd->above_mbmi->mode != mode;
  // The pruning of luma intra modes is made more aggressive at lower quantizers
  // and vice versa. The value for model_rd_index_for_pruning is derived as
  // follows.
  // qidx 0 to 127: Reduce the index of a candidate used for comparison only if
  // the current mode does not match either of the available neighboring modes.
  // qidx 128 to 255: Reduce the index of a candidate used for comparison only
  // if the current mode does not match both the available neighboring modes.
  if (x->qindex <= 127) {
    if (is_left_mode_neq_cur_mode || is_above_mode_neq_cur_mode)
      model_rd_index_for_pruning = AOMMAX(model_rd_index_for_pruning - 1, 0);
  } else {
    if (is_left_mode_neq_cur_mode && is_above_mode_neq_cur_mode)
      model_rd_index_for_pruning = AOMMAX(model_rd_index_for_pruning - 1, 0);
  }
  return model_rd_index_for_pruning;
}

/*!\cond */
// intra_model_rd() sums at most 16 blocks of <=32x32 12-bit SATD (< 2^35 <<
// 2^51). For non-negative integers a, b < 2^51, a > 1.5 * b in IEEE-754 double
// is exact and equivalent to integer a > b + (b >> 1), and uninitialized
// INT64_MAX slots compare strictly larger than every valid model RD.
#define INTRA_MODEL_RD_EXACT_LIMIT (1ULL << 51)

static AOM_FORCE_INLINE int prune_intra_y_mode_cnt1(int64_t this_model_rd,
                                                    int64_t *top0_ptr) {
  assert((uint64_t)this_model_rd < INTRA_MODEL_RD_EXACT_LIMIT);
  const int64_t top0 = *top0_ptr;
  if (this_model_rd > top0) return 1;
  if (this_model_rd < top0) *top0_ptr = this_model_rd;
  return 0;
}

static AOM_FORCE_INLINE int prune_intra_y_mode_cnt2(int64_t this_model_rd,
                                                    int64_t *top0_ptr,
                                                    int64_t *top1_ptr,
                                                    int reduce) {
  assert((uint64_t)this_model_rd < INTRA_MODEL_RD_EXACT_LIMIT);
  const int64_t top1 = *top1_ptr;
  if (this_model_rd > top1) return 1;
  const int64_t top0 = *top0_ptr;
  if (top0 == INT64_MAX) {
    *top0_ptr = this_model_rd;
    return 0;
  }
  const int64_t thresh = top0 + (top0 >> 1);
  if (this_model_rd < top0) {
    *top1_ptr = top0;
    *top0_ptr = this_model_rd;
    return 0;
  }
  *top1_ptr = this_model_rd;
  return this_model_rd > (reduce ? top0 : thresh);
}

static AOM_FORCE_INLINE int prune_intra_y_mode_cnt3(int64_t this_model_rd,
                                                    int64_t *t0p, int64_t *t1p,
                                                    int64_t *t2p, int reduce) {
  assert((uint64_t)this_model_rd < INTRA_MODEL_RD_EXACT_LIMIT);
  const int64_t t2 = *t2p;
  if (this_model_rd > t2) return 1;
  const int64_t t0 = *t0p;
  if (t0 == INT64_MAX) {
    *t0p = this_model_rd;
    return 0;
  }
  const int64_t thresh = t0 + (t0 >> 1);
  const int64_t t1 = *t1p;
  if (this_model_rd < t0) {
    *t2p = t1;
    *t1p = t0;
    *t0p = this_model_rd;
    return 0;
  }
  if (this_model_rd < t1) {
    *t2p = t1;
    *t1p = this_model_rd;
    return this_model_rd > thresh;
  }
  *t2p = this_model_rd;
  if (reduce && this_model_rd > t1) return 1;
  return this_model_rd > thresh;
}

static AOM_FORCE_INLINE int prune_intra_y_mode_cnt4(int64_t this_model_rd,
                                                    int64_t *t0p, int64_t *t1p,
                                                    int64_t *t2p, int64_t *t3p,
                                                    uint16_t reduce_mask,
                                                    PREDICTION_MODE cur_mode) {
  assert((uint64_t)this_model_rd < INTRA_MODEL_RD_EXACT_LIMIT);
  const int64_t t3 = *t3p;
  if (this_model_rd > t3) return 1;
  const int64_t t0 = *t0p;
  if (t0 == INT64_MAX) {
    *t0p = this_model_rd;
    return 0;
  }
  const int64_t thresh = t0 + (t0 >> 1);
  const int reduce = (reduce_mask >> cur_mode) & 1u;
  const int64_t t1 = *t1p;
  const int64_t t2 = *t2p;
  if (this_model_rd < t0) {
    *t3p = t2;
    *t2p = t1;
    *t1p = t0;
    *t0p = this_model_rd;
    return 0;
  }
  if (this_model_rd < t1) {
    *t3p = t2;
    *t2p = t1;
    *t1p = this_model_rd;
    return this_model_rd > thresh;
  }
  if (this_model_rd < t2) {
    *t3p = t2;
    *t2p = this_model_rd;
    return this_model_rd > thresh;
  }
  *t3p = this_model_rd;
  if (reduce && this_model_rd > t2) return 1;
  return this_model_rd > thresh;
}

/*!\endcond */

/*! \brief prune luma intra mode based on the model rd.
 *
 * \param[in]    this_model_rd              model rd for current mode.
 * \param[in]    best_model_rd              Best model RD seen for this block so
 *                                          far.
 * \param[in]    top_intra_model_rd         Top intra model RD seen for this
 *                                          block so far.
 * \param[in]    max_model_cnt_allowed      The maximum number of top intra
 *                                          model RD allowed.
 * \param[in]    model_rd_index_for_pruning Index of the candidate used for
 *                                          pruning based on model rd.
 */
static inline int prune_intra_y_mode(
    int64_t this_model_rd, int64_t *best_model_rd,
    int64_t top_intra_model_rd[TOP_INTRA_MODEL_COUNT],
    int max_model_cnt_allowed, int model_rd_index_for_pruning) {
  static_assert(TOP_INTRA_MODEL_COUNT == 4,
                "prune_intra_y_mode assumes TOP_INTRA_MODEL_COUNT == 4");
  assert(max_model_cnt_allowed >= 1 &&
         max_model_cnt_allowed <= TOP_INTRA_MODEL_COUNT);
  assert(model_rd_index_for_pruning >= 0 &&
         model_rd_index_for_pruning < max_model_cnt_allowed);
  assert((uint64_t)this_model_rd < INTRA_MODEL_RD_EXACT_LIMIT);
  if (this_model_rd > top_intra_model_rd[max_model_cnt_allowed - 1]) return 1;
  int64_t t0 = top_intra_model_rd[0];
  int64_t t1 = top_intra_model_rd[1];
  int64_t t2 = top_intra_model_rd[2];
  int64_t t3 = top_intra_model_rd[3];
  if (this_model_rd < t0) {
    t3 = t2;
    t2 = t1;
    t1 = t0;
    t0 = this_model_rd;
  } else if (max_model_cnt_allowed > 1 && this_model_rd < t1) {
    t3 = t2;
    t2 = t1;
    t1 = this_model_rd;
  } else if (max_model_cnt_allowed > 2 && this_model_rd < t2) {
    t3 = t2;
    t2 = this_model_rd;
  } else if (max_model_cnt_allowed > 3 && this_model_rd < t3) {
    t3 = this_model_rd;
  }
  top_intra_model_rd[0] = t0;
  top_intra_model_rd[1] = t1;
  top_intra_model_rd[2] = t2;
  top_intra_model_rd[3] = t3;

  const int64_t cmp = (model_rd_index_for_pruning < 2)
                          ? (model_rd_index_for_pruning == 0 ? t0 : t1)
                          : (model_rd_index_for_pruning == 2 ? t2 : t3);
  if (this_model_rd > cmp) return 1;

  const int64_t prev_best = *best_model_rd;
  if (prev_best == INT64_MAX) {
    *best_model_rd = this_model_rd;
    return 0;
  }
  assert((uint64_t)prev_best < INTRA_MODEL_RD_EXACT_LIMIT);
  if (this_model_rd > prev_best + (prev_best >> 1)) return 1;
  if (this_model_rd < prev_best) *best_model_rd = this_model_rd;
  return 0;
}

// Run RD calculation with given chroma intra prediction angle., and return
// the RD cost. Update the best mode info. if the RD cost is the best so far.
static int64_t pick_intra_angle_routine_sbuv(
    const AV1_COMP *const cpi, MACROBLOCK *x, BLOCK_SIZE bsize,
    int rate_overhead, int64_t best_rd_in, int *rate, RD_STATS *rd_stats,
    int *best_angle_delta, int64_t *best_rd) {
  MB_MODE_INFO *mbmi = x->e_mbd.mi[0];
  assert(!is_inter_block(mbmi));
  int this_rate;
  int64_t this_rd;
  RD_STATS tokenonly_rd_stats;

  if (!av1_txfm_uvrd(cpi, x, &tokenonly_rd_stats, bsize, best_rd_in))
    return INT64_MAX;
  this_rate = tokenonly_rd_stats.rate +
              intra_mode_info_cost_uv(cpi, x, mbmi, bsize, rate_overhead);
  this_rd = RDCOST(x->rdmult, this_rate, tokenonly_rd_stats.dist);
  if (this_rd < *best_rd) {
    *best_rd = this_rd;
    *best_angle_delta = mbmi->angle_delta[PLANE_TYPE_UV];
    *rate = this_rate;
    rd_stats->rate = tokenonly_rd_stats.rate;
    rd_stats->dist = tokenonly_rd_stats.dist;
    rd_stats->skip_txfm = tokenonly_rd_stats.skip_txfm;
  }
  return this_rd;
}

// Outlined with AOM_NOINLINE to keep the main UV loop compact.
/*!\brief Search for the best angle delta for chroma prediction
 *
 * \ingroup intra_mode_search
 * \callergraph
 * Given a chroma directional intra prediction mode, this function will try to
 * estimate the best delta_angle.
 *
 * \returns Return if there is a new mode with smaller rdcost than best_rd.
 */
static AOM_NOINLINE int rd_pick_intra_angle_sbuv(
    const AV1_COMP *const cpi, MACROBLOCK *x, BLOCK_SIZE bsize,
    int rate_overhead, int64_t best_rd, int *rate, RD_STATS *rd_stats) {
  MACROBLOCKD *const xd = &x->e_mbd;
  MB_MODE_INFO *mbmi = xd->mi[0];
  assert(!is_inter_block(mbmi));
  int i, angle_delta, best_angle_delta = 0;
  int64_t this_rd, best_rd_in, rd_cost[2 * (MAX_ANGLE_DELTA + 2)];

  rd_stats->rate = INT_MAX;
  rd_stats->skip_txfm = 0;
  rd_stats->dist = INT64_MAX;
  for (i = 0; i < 2 * (MAX_ANGLE_DELTA + 2); ++i) rd_cost[i] = INT64_MAX;

  for (angle_delta = 0; angle_delta <= MAX_ANGLE_DELTA; angle_delta += 2) {
    for (i = 0; i < 2; ++i) {
      best_rd_in = (best_rd == INT64_MAX)
                       ? INT64_MAX
                       : (best_rd + (best_rd >> ((angle_delta == 0) ? 3 : 5)));
      mbmi->angle_delta[PLANE_TYPE_UV] = (1 - 2 * i) * angle_delta;
      this_rd = pick_intra_angle_routine_sbuv(cpi, x, bsize, rate_overhead,
                                              best_rd_in, rate, rd_stats,
                                              &best_angle_delta, &best_rd);
      rd_cost[2 * angle_delta + i] = this_rd;
      if (angle_delta == 0) {
        if (this_rd == INT64_MAX) return 0;
        rd_cost[1] = this_rd;
        break;
      }
    }
  }

  assert(best_rd != INT64_MAX);
  for (angle_delta = 1; angle_delta <= MAX_ANGLE_DELTA; angle_delta += 2) {
    int64_t rd_thresh;
    for (i = 0; i < 2; ++i) {
      int skip_search = 0;
      rd_thresh = best_rd + (best_rd >> 5);
      if (rd_cost[2 * (angle_delta + 1) + i] > rd_thresh &&
          rd_cost[2 * (angle_delta - 1) + i] > rd_thresh)
        skip_search = 1;
      if (!skip_search) {
        mbmi->angle_delta[PLANE_TYPE_UV] = (1 - 2 * i) * angle_delta;
        pick_intra_angle_routine_sbuv(cpi, x, bsize, rate_overhead, best_rd,
                                      rate, rd_stats, &best_angle_delta,
                                      &best_rd);
      }
    }
  }

  mbmi->angle_delta[PLANE_TYPE_UV] = best_angle_delta;
  return rd_stats->rate != INT_MAX;
}

#define PLANE_SIGN_TO_JOINT_SIGN(plane, a, b) \
  (plane == CFL_PRED_U ? a * CFL_SIGNS + b - 1 : b * CFL_SIGNS + a - 1)

static void cfl_idx_to_sign_and_alpha(int cfl_idx, CFL_SIGN_TYPE *cfl_sign,
                                      int *cfl_alpha) {
  int cfl_linear_idx = cfl_idx - CFL_INDEX_ZERO;
  if (cfl_linear_idx == 0) {
    *cfl_sign = CFL_SIGN_ZERO;
    *cfl_alpha = 0;
  } else {
    *cfl_sign = cfl_linear_idx > 0 ? CFL_SIGN_POS : CFL_SIGN_NEG;
    *cfl_alpha = abs(cfl_linear_idx) - 1;
  }
}

static int64_t cfl_compute_rd(const AV1_COMP *const cpi, MACROBLOCK *x,
                              int plane, TX_SIZE tx_size,
                              BLOCK_SIZE plane_bsize, int cfl_idx,
                              int fast_mode, RD_STATS *rd_stats) {
  assert(IMPLIES(fast_mode, rd_stats == NULL));
  const AV1_COMMON *const cm = &cpi->common;
  MACROBLOCKD *const xd = &x->e_mbd;
  MB_MODE_INFO *const mbmi = xd->mi[0];
  int cfl_plane = get_cfl_pred_type(plane);
  CFL_SIGN_TYPE cfl_sign;
  int cfl_alpha;
  cfl_idx_to_sign_and_alpha(cfl_idx, &cfl_sign, &cfl_alpha);
  // We conly build CFL for a given plane, the other plane's sign is dummy
  int dummy_sign = CFL_SIGN_NEG;
  const int8_t orig_cfl_alpha_signs = mbmi->cfl_alpha_signs;
  const uint8_t orig_cfl_alpha_idx = mbmi->cfl_alpha_idx;
  mbmi->cfl_alpha_signs =
      PLANE_SIGN_TO_JOINT_SIGN(cfl_plane, cfl_sign, dummy_sign);
  mbmi->cfl_alpha_idx = (cfl_alpha << CFL_ALPHABET_SIZE_LOG2) + cfl_alpha;
  int64_t cfl_cost;
  if (fast_mode) {
    cfl_cost = intra_model_rd(cm, x, plane, plane_bsize, tx_size,
                              /*use_hadamard=*/0, cpi->do_border_pad);
  } else {
    av1_init_rd_stats(rd_stats);
    av1_txfm_rd_in_plane(x, cpi, rd_stats, INT64_MAX, 0, plane, plane_bsize,
                         tx_size, FTXS_NONE);
    av1_rd_cost_update(x->rdmult, rd_stats);
    cfl_cost = rd_stats->rdcost;
  }
  mbmi->cfl_alpha_signs = orig_cfl_alpha_signs;
  mbmi->cfl_alpha_idx = orig_cfl_alpha_idx;
  return cfl_cost;
}

static const int cfl_dir_ls[2] = { 1, -1 };

// If cfl_search_range is CFL_MAGS_SIZE, return zero. Otherwise return the index
// of the best alpha found using intra_model_rd().
static int cfl_pick_plane_parameter(const AV1_COMP *const cpi, MACROBLOCK *x,
                                    int plane, TX_SIZE tx_size,
                                    int cfl_search_range) {
  assert(cfl_search_range >= 1 && cfl_search_range <= CFL_MAGS_SIZE);

  if (cfl_search_range == CFL_MAGS_SIZE) return CFL_INDEX_ZERO;

  const MACROBLOCKD *const xd = &x->e_mbd;
  const MB_MODE_INFO *const mbmi = xd->mi[0];
  assert(mbmi->uv_mode == UV_CFL_PRED);
  const MACROBLOCKD_PLANE *pd = &xd->plane[plane];
  const BLOCK_SIZE plane_bsize =
      get_plane_block_size(mbmi->bsize, pd->subsampling_x, pd->subsampling_y);

  int est_best_cfl_idx = CFL_INDEX_ZERO;
  int fast_mode = 1;
  int start_cfl_idx = CFL_INDEX_ZERO;
  int64_t best_cfl_cost = cfl_compute_rd(cpi, x, plane, tx_size, plane_bsize,
                                         start_cfl_idx, fast_mode, NULL);
  for (int si = 0; si < 2; ++si) {
    const int dir = cfl_dir_ls[si];
    for (int i = 1; i < CFL_MAGS_SIZE; ++i) {
      int cfl_idx = start_cfl_idx + dir * i;
      if (cfl_idx < 0 || cfl_idx >= CFL_MAGS_SIZE) break;
      int64_t cfl_cost = cfl_compute_rd(cpi, x, plane, tx_size, plane_bsize,
                                        cfl_idx, fast_mode, NULL);
      if (cfl_cost < best_cfl_cost) {
        best_cfl_cost = cfl_cost;
        est_best_cfl_idx = cfl_idx;
      } else {
        break;
      }
    }
  }
  return est_best_cfl_idx;
}

static inline void set_invalid_cfl_parameters(uint8_t *best_cfl_alpha_idx,
                                              int8_t *best_cfl_alpha_signs) {
  *best_cfl_alpha_idx = 0;
  *best_cfl_alpha_signs = 0;
}

static void cfl_pick_plane_rd(const AV1_COMP *const cpi, MACROBLOCK *x,
                              int plane, TX_SIZE tx_size, int cfl_search_range,
                              RD_STATS *cfl_rd_arr, int min_idx,
                              int est_best_cfl_idx) {
  assert(cfl_search_range >= 1 && cfl_search_range <= CFL_MAGS_SIZE);
  assert(est_best_cfl_idx >= 0 && est_best_cfl_idx < CFL_MAGS_SIZE);
  assert(min_idx == AOMMAX(0, est_best_cfl_idx - (cfl_search_range - 1)));
  const MACROBLOCKD *const xd = &x->e_mbd;
  const MB_MODE_INFO *const mbmi = xd->mi[0];
  assert(mbmi->uv_mode == UV_CFL_PRED);
  const MACROBLOCKD_PLANE *pd = &xd->plane[plane];
  const BLOCK_SIZE plane_bsize =
      get_plane_block_size(mbmi->bsize, pd->subsampling_x, pd->subsampling_y);

  const int fast_mode = 0;
  const int start_cfl_idx = est_best_cfl_idx;
  cfl_compute_rd(cpi, x, plane, tx_size, plane_bsize, start_cfl_idx, fast_mode,
                 &cfl_rd_arr[start_cfl_idx - min_idx]);

  if (cfl_search_range == 1) return;

  for (int si = 0; si < 2; ++si) {
    const int dir = cfl_dir_ls[si];
    for (int i = 1; i < cfl_search_range; ++i) {
      int cfl_idx = start_cfl_idx + dir * i;
      if (cfl_idx < 0 || cfl_idx >= CFL_MAGS_SIZE) break;
      cfl_compute_rd(cpi, x, plane, tx_size, plane_bsize, cfl_idx, fast_mode,
                     &cfl_rd_arr[cfl_idx - min_idx]);
    }
  }
}

#define CFL_FAST_SEARCH_MAX_RANGE 3
#define CFL_FAST_CANDIDATES (2 * CFL_FAST_SEARCH_MAX_RANGE - 1)
// Thresholds keeping u_rate + v_rate + cfl_costs within int32 range and
// (u_dist + v_dist) << RDDIV_BITS below INT64_MAX on the fast pair scan.
// RDCOST itself still assumes normal intra encoder rdmult and RD inputs.
#define CFL_SAFE_RATE_LIMIT (1 << 28)
#define CFL_SAFE_DIST_LIMIT ((int64_t)1 << (61 - RDDIV_BITS))

/*!\cond */
typedef struct {
  int64_t dist;
  int rate;
  uint8_t sign;
  uint8_t alpha;
  uint8_t pos;
} CflCandidateV;
/*!\endcond */

// Shared pair selector inlined into the two outlined multi-candidate helpers
// (range <= 3 and range > 3) so cfl_rd_pick_alpha keeps range == 1 stack-free.
static inline int cfl_select_best_alpha_pair(
    MACROBLOCK *const x, const AV1_COMP *const cpi, TX_SIZE tx_size,
    int64_t ref_best_rd, int cfl_search_range, int est_best_cfl_idx_u,
    int est_best_cfl_idx_v, RD_STATS *cfl_rd_arr_u, RD_STATS *cfl_rd_arr_v,
    CflCandidateV *v_cands, RD_STATS *best_rd_stats,
    uint8_t *best_cfl_alpha_idx, int8_t *best_cfl_alpha_signs) {
  const ModeCosts *mode_costs = &x->mode_costs;
  MACROBLOCKD *const xd = &x->e_mbd;

  const int u_min = AOMMAX(0, est_best_cfl_idx_u - (cfl_search_range - 1));
  const int u_max =
      AOMMIN(CFL_MAGS_SIZE - 1, est_best_cfl_idx_u + (cfl_search_range - 1));
  const int v_min = AOMMAX(0, est_best_cfl_idx_v - (cfl_search_range - 1));
  const int v_max =
      AOMMIN(CFL_MAGS_SIZE - 1, est_best_cfl_idx_v + (cfl_search_range - 1));

  // Compute the rd cost of each chroma plane using the alpha parameters which
  // were already evaluated.
  cfl_pick_plane_rd(cpi, x, 1, tx_size, cfl_search_range, cfl_rd_arr_u, u_min,
                    est_best_cfl_idx_u);
  cfl_pick_plane_rd(cpi, x, 2, tx_size, cfl_search_range, cfl_rd_arr_v, v_min,
                    est_best_cfl_idx_v);

  clear_cfl_dc_pred_cache_flags(&xd->cfl);

  const int u_count = u_max - u_min + 1;
  const int v_count = v_max - v_min + 1;

  int n_v = 0;
  bool v_all_safe = true;
  for (int vk = 0; vk < v_count; ++vk) {
    const RD_STATS *const vr = &cfl_rd_arr_v[vk];
    if (vr->rate == INT_MAX || vr->dist == INT64_MAX || vr->rdcost == INT64_MAX)
      continue;
    int a_v;
    CFL_SIGN_TYPE s_v;
    cfl_idx_to_sign_and_alpha(v_min + vk, &s_v, &a_v);
    v_all_safe &= (vr->rate >= 0 && vr->rate < CFL_SAFE_RATE_LIMIT &&
                   vr->dist >= 0 && vr->dist < CFL_SAFE_DIST_LIMIT);
    v_cands[n_v].rate = vr->rate;
    v_cands[n_v].dist = vr->dist;
    v_cands[n_v].sign = (uint8_t)s_v;
    v_cands[n_v].alpha = (uint8_t)a_v;
    v_cands[n_v].pos = (uint8_t)vk;
    n_v++;
  }

  int64_t best_rdcost = INT64_MAX;
  const int rdmult = x->rdmult;
  int best_uk = -1;
  int best_vk = -1;
  int best_rate = INT_MAX;
  int best_joint_sign = 0;
  uint8_t best_alpha_u = 0;

  for (int uk = 0; uk < u_count; ++uk) {
    const RD_STATS *const ur = &cfl_rd_arr_u[uk];
    if (ur->rate == INT_MAX || ur->dist == INT64_MAX || ur->rdcost == INT64_MAX)
      continue;
    int cfl_alpha_u;
    CFL_SIGN_TYPE cfl_sign_u;
    cfl_idx_to_sign_and_alpha(u_min + uk, &cfl_sign_u, &cfl_alpha_u);
    const int u_rate = ur->rate;
    const int64_t u_dist = ur->dist;

    if (v_all_safe && u_rate >= 0 && u_rate < CFL_SAFE_RATE_LIMIT &&
        u_dist >= 0 && u_dist < CFL_SAFE_DIST_LIMIT) {
      for (int vk = 0; vk < n_v; ++vk) {
        const CFL_SIGN_TYPE cfl_sign_v = (CFL_SIGN_TYPE)v_cands[vk].sign;
        if (cfl_sign_u == CFL_SIGN_ZERO && cfl_sign_v == CFL_SIGN_ZERO)
          continue;
        const int joint_sign = cfl_sign_u * CFL_SIGNS + cfl_sign_v - 1;
        const uint8_t alpha_v = v_cands[vk].alpha;
        const int this_rate =
            u_rate + v_cands[vk].rate +
            mode_costs->cfl_cost[joint_sign][CFL_PRED_U][cfl_alpha_u] +
            mode_costs->cfl_cost[joint_sign][CFL_PRED_V][alpha_v];
        const int64_t this_rdcost =
            RDCOST(rdmult, this_rate, u_dist + v_cands[vk].dist);
        if (this_rdcost < best_rdcost) {
          best_rdcost = this_rdcost;
          best_rate = this_rate;
          best_uk = uk;
          best_vk = vk;
          best_joint_sign = joint_sign;
          best_alpha_u = (uint8_t)cfl_alpha_u;
        }
      }
    } else {
      for (int vk = 0; vk < n_v; ++vk) {
        const CFL_SIGN_TYPE cfl_sign_v = (CFL_SIGN_TYPE)v_cands[vk].sign;
        if (cfl_sign_u == CFL_SIGN_ZERO && cfl_sign_v == CFL_SIGN_ZERO)
          continue;
        const int joint_sign = cfl_sign_u * CFL_SIGNS + cfl_sign_v - 1;
        const uint8_t alpha_v = v_cands[vk].alpha;
        const int64_t rate_sum =
            (int64_t)u_rate + (int64_t)v_cands[vk].rate +
            mode_costs->cfl_cost[joint_sign][CFL_PRED_U][cfl_alpha_u] +
            mode_costs->cfl_cost[joint_sign][CFL_PRED_V][alpha_v];
        const int this_rate = (int)AOMMIN(rate_sum, (int64_t)INT_MAX);
        const int64_t this_dist =
            (u_dist >= 0 && v_cands[vk].dist <= INT64_MAX - u_dist)
                ? (u_dist + v_cands[vk].dist)
                : INT64_MAX;
        const int64_t this_rdcost =
            (this_rate < INT_MAX && this_dist < INT64_MAX)
                ? av1_calculate_rd_cost(rdmult, this_rate, this_dist)
                : INT64_MAX;
        if (this_rdcost < best_rdcost) {
          best_rdcost = this_rdcost;
          best_rate = this_rate;
          best_uk = uk;
          best_vk = vk;
          best_joint_sign = joint_sign;
          best_alpha_u = (uint8_t)cfl_alpha_u;
        }
      }
    }
  }

  if (best_rdcost >= ref_best_rd) {
    av1_invalid_rd_stats(best_rd_stats);
    // Set invalid CFL parameters here since the rdcost is not better than
    // ref_best_rd.
    set_invalid_cfl_parameters(best_cfl_alpha_idx, best_cfl_alpha_signs);
    return 0;
  }
  assert(best_uk >= 0 && best_vk >= 0);
  *best_rd_stats = cfl_rd_arr_u[best_uk];
  av1_merge_rd_stats(best_rd_stats, &cfl_rd_arr_v[v_cands[best_vk].pos]);
  best_rd_stats->rate = best_rate;
  best_rd_stats->rdcost = best_rdcost;
  *best_cfl_alpha_idx = (uint8_t)((best_alpha_u << CFL_ALPHABET_SIZE_LOG2) +
                                  v_cands[best_vk].alpha);
  *best_cfl_alpha_signs = (int8_t)best_joint_sign;
  return 1;
}

// Outline compact CfL multi-candidate stack frame off range == 1 fast path.
static AOM_NOINLINE int cfl_rd_pick_alpha_multi_fast(
    MACROBLOCK *const x, const AV1_COMP *const cpi, TX_SIZE tx_size,
    int64_t ref_best_rd, int cfl_search_range, int est_best_cfl_idx_u,
    int est_best_cfl_idx_v, RD_STATS *best_rd_stats,
    uint8_t *best_cfl_alpha_idx, int8_t *best_cfl_alpha_signs) {
  assert(cfl_search_range >= 2 &&
         cfl_search_range <= CFL_FAST_SEARCH_MAX_RANGE);
  RD_STATS cfl_rd_arr_u[CFL_FAST_CANDIDATES];
  RD_STATS cfl_rd_arr_v[CFL_FAST_CANDIDATES];
  CflCandidateV v_cands[CFL_FAST_CANDIDATES];
  return cfl_select_best_alpha_pair(
      x, cpi, tx_size, ref_best_rd, cfl_search_range, est_best_cfl_idx_u,
      est_best_cfl_idx_v, cfl_rd_arr_u, cfl_rd_arr_v, v_cands, best_rd_stats,
      best_cfl_alpha_idx, best_cfl_alpha_signs);
}

// Outline large CfL search stack frame so range <= 3 stays compact.
static AOM_NOINLINE int cfl_rd_pick_alpha_multi_large(
    MACROBLOCK *const x, const AV1_COMP *const cpi, TX_SIZE tx_size,
    int64_t ref_best_rd, int cfl_search_range, int est_best_cfl_idx_u,
    int est_best_cfl_idx_v, RD_STATS *best_rd_stats,
    uint8_t *best_cfl_alpha_idx, int8_t *best_cfl_alpha_signs) {
  assert(cfl_search_range > CFL_FAST_SEARCH_MAX_RANGE &&
         cfl_search_range <= CFL_MAGS_SIZE);
  RD_STATS cfl_rd_arr_u[CFL_MAGS_SIZE];
  RD_STATS cfl_rd_arr_v[CFL_MAGS_SIZE];
  CflCandidateV v_cands[CFL_MAGS_SIZE];
  return cfl_select_best_alpha_pair(
      x, cpi, tx_size, ref_best_rd, cfl_search_range, est_best_cfl_idx_u,
      est_best_cfl_idx_v, cfl_rd_arr_u, cfl_rd_arr_v, v_cands, best_rd_stats,
      best_cfl_alpha_idx, best_cfl_alpha_signs);
}

// Outlined with AOM_NOINLINE from UV mode selection.
/*!\brief Pick the optimal parameters for Chroma to Luma (CFL) component
 *
 * \ingroup intra_mode_search
 * \callergraph
 *
 * This function will use DCT_DCT followed by computing SATD (sum of absolute
 * transformed differences) to estimate the RD score and find the best possible
 * CFL parameter.
 *
 * Then the function will apply a full RD search near the best possible CFL
 * parameter to find the best actual CFL parameter.
 *
 * Side effect:
 * We use ths buffers in x->plane[] and xd->plane[] as throw-away buffers for RD
 * search.
 *
 * \param[in] x                Encoder prediction block structure.
 * \param[in] cpi              Top-level encoder instance structure.
 * \param[in] tx_size          Transform size.
 * \param[in] ref_best_rd      Reference best RD.
 * \param[in] cfl_search_range The search range of full RD search near the
 *                             estimated best CFL parameter.
 *
 * \param[out]   best_rd_stats          RD stats of the best CFL parameter
 * \param[out]   best_cfl_alpha_idx     Best CFL alpha index
 * \param[out]   best_cfl_alpha_signs   Best CFL joint signs
 */
static AOM_NOINLINE int cfl_rd_pick_alpha(
    MACROBLOCK *const x, const AV1_COMP *const cpi, TX_SIZE tx_size,
    int64_t ref_best_rd, int cfl_search_range, RD_STATS *best_rd_stats,
    uint8_t *best_cfl_alpha_idx, int8_t *best_cfl_alpha_signs) {
  assert(cfl_search_range >= 1 && cfl_search_range <= CFL_MAGS_SIZE);
  const ModeCosts *mode_costs = &x->mode_costs;
  MACROBLOCKD *const xd = &x->e_mbd;
  int est_best_cfl_idx_u, est_best_cfl_idx_v;

  av1_invalid_rd_stats(best_rd_stats);

  // As the dc pred data is same for different values of alpha, enable the
  // caching of dc pred data. Call clear_cfl_dc_pred_cache_flags() before
  // returning to avoid the unintentional usage of cached dc pred data.
  xd->cfl.use_dc_pred_cache = true;
  // Evaluate alpha parameter of each chroma plane.
  est_best_cfl_idx_u =
      cfl_pick_plane_parameter(cpi, x, 1, tx_size, cfl_search_range);
  est_best_cfl_idx_v =
      cfl_pick_plane_parameter(cpi, x, 2, tx_size, cfl_search_range);

  if (cfl_search_range == 1) {
    // For cfl_search_range=1, further refinement of alpha is not enabled. Hence
    // CfL index=0 for both the chroma planes implies invalid CfL mode.
    if (est_best_cfl_idx_u == CFL_INDEX_ZERO &&
        est_best_cfl_idx_v == CFL_INDEX_ZERO) {
      set_invalid_cfl_parameters(best_cfl_alpha_idx, best_cfl_alpha_signs);
      clear_cfl_dc_pred_cache_flags(&xd->cfl);
      return 0;
    }

    int cfl_alpha_u, cfl_alpha_v;
    CFL_SIGN_TYPE cfl_sign_u, cfl_sign_v;
    const MB_MODE_INFO *mbmi = xd->mi[0];
    cfl_idx_to_sign_and_alpha(est_best_cfl_idx_u, &cfl_sign_u, &cfl_alpha_u);
    cfl_idx_to_sign_and_alpha(est_best_cfl_idx_v, &cfl_sign_v, &cfl_alpha_v);
    const int joint_sign = cfl_sign_u * CFL_SIGNS + cfl_sign_v - 1;
    // Compute alpha and mode signaling rate.
    const int alpha_cost =
        mode_costs->cfl_cost[joint_sign][CFL_PRED_U][cfl_alpha_u] +
        mode_costs->cfl_cost[joint_sign][CFL_PRED_V][cfl_alpha_v];
    const int rate_overhead =
        alpha_cost +
        mode_costs
            ->intra_uv_mode_cost[is_cfl_allowed(xd)][mbmi->mode][UV_CFL_PRED];
    // Skip the CfL mode evaluation if the RD cost derived using the rate needed
    // to signal the CfL mode and alpha parameter exceeds the ref_best_rd.
    if (RDCOST(x->rdmult, rate_overhead, 0) > ref_best_rd) {
      set_invalid_cfl_parameters(best_cfl_alpha_idx, best_cfl_alpha_signs);
      clear_cfl_dc_pred_cache_flags(&xd->cfl);
      return 0;
    }

    // Fast path for cfl_search_range == 1: avoid stack arrays and 33x33 scan.
    const MACROBLOCKD_PLANE *const pd_u = &xd->plane[1];
    const BLOCK_SIZE plane_bsize_u = get_plane_block_size(
        mbmi->bsize, pd_u->subsampling_x, pd_u->subsampling_y);
    const MACROBLOCKD_PLANE *const pd_v = &xd->plane[2];
    const BLOCK_SIZE plane_bsize_v = get_plane_block_size(
        mbmi->bsize, pd_v->subsampling_x, pd_v->subsampling_y);
    RD_STATS rd_stats, rd_stats_v;
    cfl_compute_rd(cpi, x, 1, tx_size, plane_bsize_u, est_best_cfl_idx_u, 0,
                   &rd_stats);
    cfl_compute_rd(cpi, x, 2, tx_size, plane_bsize_v, est_best_cfl_idx_v, 0,
                   &rd_stats_v);
    clear_cfl_dc_pred_cache_flags(&xd->cfl);

    if (rd_stats.rate == INT_MAX || rd_stats_v.rate == INT_MAX) {
      set_invalid_cfl_parameters(best_cfl_alpha_idx, best_cfl_alpha_signs);
      return 0;
    }
    av1_merge_rd_stats(&rd_stats, &rd_stats_v);
    if (rd_stats.rate != INT_MAX) {
      rd_stats.rate = (int)AOMMIN((int64_t)rd_stats.rate + alpha_cost, INT_MAX);
    }
    av1_rd_cost_update(x->rdmult, &rd_stats);
    if (rd_stats.rdcost >= ref_best_rd) {
      av1_invalid_rd_stats(best_rd_stats);
      set_invalid_cfl_parameters(best_cfl_alpha_idx, best_cfl_alpha_signs);
      return 0;
    }
    *best_rd_stats = rd_stats;
    *best_cfl_alpha_idx = (cfl_alpha_u << CFL_ALPHABET_SIZE_LOG2) + cfl_alpha_v;
    *best_cfl_alpha_signs = joint_sign;
    return 1;
  }

  if (cfl_search_range > CFL_FAST_SEARCH_MAX_RANGE) {
    return cfl_rd_pick_alpha_multi_large(
        x, cpi, tx_size, ref_best_rd, cfl_search_range, est_best_cfl_idx_u,
        est_best_cfl_idx_v, best_rd_stats, best_cfl_alpha_idx,
        best_cfl_alpha_signs);
  }
  return cfl_rd_pick_alpha_multi_fast(x, cpi, tx_size, ref_best_rd,
                                      cfl_search_range, est_best_cfl_idx_u,
                                      est_best_cfl_idx_v, best_rd_stats,
                                      best_cfl_alpha_idx, best_cfl_alpha_signs);
}

static bool should_prune_chroma_smooth_pred_based_on_source_variance(
    const AV1_COMP *cpi, const MACROBLOCK *x, BLOCK_SIZE bsize) {
  if (!cpi->sf.intra_sf.prune_smooth_intra_mode_for_chroma) return false;

  // If the source variance of both chroma planes is less than 20 (empirically
  // derived), prune UV_SMOOTH_PRED.
  for (int i = AOM_PLANE_U; i < av1_num_planes(&cpi->common); i++) {
    const unsigned int variance = av1_get_perpixel_variance_facade(
        cpi, &x->e_mbd, &x->plane[i].src, bsize, i);
    if (variance >= 20) return false;
  }
  return true;
}

// Outline cold HOG mask buffer allocation off UV mode search stack.
static AOM_NOINLINE uint16_t compute_hog_prune_mask_uv(const MACROBLOCK *x,
                                                       BLOCK_SIZE bsize,
                                                       BLOCK_SIZE sb_size,
                                                       int is_intra_frame,
                                                       int hog_level) {
  assert(hog_level >= 1 && hog_level <= 4);
  assert(is_intra_frame == 0 || is_intra_frame == 1);
  static const float thresh[2][4] = {
    { -1.2f, 0.0f, 0.0f, 1.2f },    // Interframe
    { -1.2f, -1.2f, -0.6f, 0.4f },  // Intraframe
  };
  uint8_t directional_mode_skip_mask[UV_D67_PRED + 1] = { 0 };
  prune_intra_mode_with_hog(x, bsize, sb_size,
                            thresh[is_intra_frame][hog_level - 1],
                            directional_mode_skip_mask, /*is_chroma=*/1);
  uint16_t skip_mask = 0;
  for (int m = UV_V_PRED; m <= UV_D67_PRED; ++m) {
    if (directional_mode_skip_mask[m]) skip_mask |= (uint16_t)(1u << m);
  }
  return skip_mask;
}

static inline uint32_t uv_mode_mask_to_idx_mask(uint16_t mask) {
  return (uint32_t)(uv_mode_to_idx_lo[mask & 0x7fu] |
                    uv_mode_to_idx_hi[(mask >> 7) & 0x7fu]);
}

int64_t av1_rd_pick_intra_sbuv_mode(const AV1_COMP *const cpi, MACROBLOCK *x,
                                    int *rate, int *rate_tokenonly,
                                    int64_t *distortion, uint8_t *skippable,
                                    BLOCK_SIZE bsize, TX_SIZE max_tx_size) {
  const AV1_COMMON *const cm = &cpi->common;
  MACROBLOCKD *xd = &x->e_mbd;
  MB_MODE_INFO *mbmi = xd->mi[0];
  assert(!is_inter_block(mbmi));
  int64_t best_rd = INT64_MAX, this_rd;
  const ModeCosts *mode_costs = &x->mode_costs;
  const IntraModeCfg *const intra_mode_cfg = &cpi->oxcf.intra_mode_cfg;

  init_sbuv_mode(mbmi);

  // Return if the current block does not correspond to a chroma block.
  if (!xd->is_chroma_ref) {
    *rate = 0;
    *rate_tokenonly = 0;
    *distortion = 0;
    *skippable = 1;
    return INT64_MAX;
  }

  MB_MODE_INFO best_mbmi = *mbmi;

  // Only store reconstructed luma when there's chroma RDO. When there's no
  // chroma RDO, the reconstructed luma will be stored in encode_superblock().
  xd->cfl.store_y = store_cfl_required_rdo(cm, x);
  if (xd->cfl.store_y) {
    // Restore reconstructed luma values.
    // TODO(chiyotsai@google.com): right now we are re-computing the txfm in
    // this function everytime we search through uv modes. There is some
    // potential speed up here if we cache the result to avoid redundant
    // computation.
    av1_encode_intra_block_plane(cpi, x, mbmi->bsize, AOM_PLANE_Y,
                                 DRY_RUN_NORMAL,
                                 cpi->optimize_seg_arr[mbmi->segment_id]);
    xd->cfl.store_y = 0;
  }

  const CFL_ALLOWED_TYPE cfl_allowed = is_cfl_allowed(xd);
  const SPEED_FEATURES *const sf = &cpi->sf;
  const int try_palette =
      cpi->oxcf.tool_cfg.enable_palette &&
      av1_allow_palette(cpi->common.features.allow_screen_content_tools,
                        mbmi->bsize);

  // Combine all loop-invariant UV mode allow/prune checks into a single
  // bitmask in uv_rd_search_mode_order index order.
  assert(mbmi->mode < INTRA_MODES);
  uint16_t allowed_uv_mask =
      sf->intra_sf.intra_uv_mode_mask[txsize_sqr_up_map[max_tx_size]];
  if (!intra_mode_cfg->enable_diagonal_intra) {
    allowed_uv_mask &= (uint16_t)~((1u << UV_D45_PRED) | (1u << UV_D135_PRED) |
                                   (1u << UV_D113_PRED) | (1u << UV_D157_PRED) |
                                   (1u << UV_D203_PRED) | (1u << UV_D67_PRED));
  }
  if (!intra_mode_cfg->enable_directional_intra) {
    allowed_uv_mask &= (uint16_t)~((1u << UV_V_PRED) | (1u << UV_H_PRED) |
                                   (1u << UV_D45_PRED) | (1u << UV_D135_PRED) |
                                   (1u << UV_D113_PRED) | (1u << UV_D157_PRED) |
                                   (1u << UV_D203_PRED) | (1u << UV_D67_PRED));
  }
  if (!intra_mode_cfg->enable_smooth_intra) {
    allowed_uv_mask &=
        (uint16_t)~((1u << UV_SMOOTH_PRED) | (1u << UV_SMOOTH_V_PRED) |
                    (1u << UV_SMOOTH_H_PRED));
  }
  if (!intra_mode_cfg->enable_paeth_intra) {
    allowed_uv_mask &= (uint16_t)~(1u << UV_PAETH_PRED);
  }
  if (sf->intra_sf.prune_chroma_modes_using_luma_winner) {
    allowed_uv_mask &= av1_derived_chroma_intra_mode_used_flag[mbmi->mode];
  }
  if (!cfl_allowed || !intra_mode_cfg->enable_cfl_intra) {
    allowed_uv_mask &= (uint16_t)~(1u << UV_CFL_PRED);
  }

  uint32_t allowed_idx_mask = uv_mode_mask_to_idx_mask(allowed_uv_mask);

  const int *const uv_mode_costs =
      mode_costs->intra_uv_mode_cost[cfl_allowed][mbmi->mode];
  const int use_uv_angle_delta =
      av1_use_angle_delta(mbmi->bsize) && intra_mode_cfg->enable_angle_delta;
  const int hog_pruning_enabled = sf->intra_sf.chroma_intra_pruning_with_hog;
  bool dir_mode_skip_mask_ready = false;

  // Search through all allowed non-palette modes.
  while (allowed_idx_mask != 0u) {
    const int mode_idx = aom_ctz(allowed_idx_mask);
    allowed_idx_mask &= allowed_idx_mask - 1u;

    int this_rate;
    RD_STATS tokenonly_rd_stats;
    const UV_PREDICTION_MODE uv_mode = uv_rd_search_mode_order[mode_idx];

    // Skip the current mode evaluation if the RD cost derived using the mode
    // signaling rate exceeds the best_rd so far.
    const int mode_rate = uv_mode_costs[uv_mode];
    if (RDCOST(x->rdmult, mode_rate, 0) > best_rd) continue;

    mbmi->uv_mode = uv_mode;

    // Init variables for cfl and angle delta
    mbmi->angle_delta[PLANE_TYPE_UV] = 0;
    if (uv_mode == UV_CFL_PRED) {
      const TX_SIZE uv_tx_size = av1_get_tx_size(AOM_PLANE_U, xd);
      if (!cfl_rd_pick_alpha(x, cpi, uv_tx_size, best_rd,
                             sf->intra_sf.cfl_search_range, &tokenonly_rd_stats,
                             &mbmi->cfl_alpha_idx, &mbmi->cfl_alpha_signs)) {
        continue;
      }
    } else if (uv_mode >= UV_V_PRED && uv_mode <= UV_D67_PRED &&
               use_uv_angle_delta) {
      if (hog_pruning_enabled && !dir_mode_skip_mask_ready) {
        const uint16_t hog_skip_mask = compute_hog_prune_mask_uv(
            x, bsize, cm->seq_params->sb_size, frame_is_intra_only(cm),
            hog_pruning_enabled);
        allowed_idx_mask &= ~uv_mode_mask_to_idx_mask(hog_skip_mask);
        dir_mode_skip_mask_ready = true;
        if ((hog_skip_mask >> uv_mode) & 1u) continue;
      }

      // Search through angle delta
      if (!rd_pick_intra_angle_sbuv(cpi, x, bsize, mode_rate, best_rd,
                                    &this_rate, &tokenonly_rd_stats))
        continue;
    } else {
      if (uv_mode == UV_SMOOTH_PRED &&
          should_prune_chroma_smooth_pred_based_on_source_variance(cpi, x,
                                                                   bsize))
        continue;

      // Predict directly if we don't need to search for angle delta.
      if (!av1_txfm_uvrd(cpi, x, &tokenonly_rd_stats, bsize, best_rd)) {
        continue;
      }
    }
    this_rate = tokenonly_rd_stats.rate +
                intra_mode_info_cost_uv(cpi, x, mbmi, bsize, mode_rate);
    this_rd = RDCOST(x->rdmult, this_rate, tokenonly_rd_stats.dist);

#if CONFIG_AV1_HIGHBITDEPTH
    if (xd->bd > 8 && cpi->oxcf.algo_cfg.sharpness == 3) {
      const int is_smooth_uv_mode =
          (uv_mode == UV_SMOOTH_PRED || uv_mode == UV_SMOOTH_V_PRED ||
           uv_mode == UV_SMOOTH_H_PRED);
      if (is_smooth_uv_mode) {
        if (this_rd < INT64_MAX) {
          this_rd += (this_rd >> 2);
        }
      }
    }
#endif

    if (this_rd < best_rd) {
      best_mbmi = *mbmi;
      best_rd = this_rd;
      *rate = this_rate;
      *rate_tokenonly = tokenonly_rd_stats.rate;
      *distortion = tokenonly_rd_stats.dist;
      *skippable = tokenonly_rd_stats.skip_txfm;
    }
  }

  // Search palette mode
  if (try_palette) {
    uint8_t *best_palette_color_map = x->palette_buffer->best_palette_color_map;
    av1_rd_pick_palette_intra_sbuv(cpi, x, uv_mode_costs[UV_DC_PRED],
                                   best_palette_color_map, &best_mbmi, &best_rd,
                                   rate, rate_tokenonly, distortion, skippable);
  }

  *mbmi = best_mbmi;
  // Make sure we actually chose a mode
  assert(best_rd < INT64_MAX);
  return best_rd;
}

// Searches palette mode for luma channel in inter frame.
int av1_search_palette_mode(IntraModeSearchState *intra_search_state,
                            const AV1_COMP *cpi, MACROBLOCK *x,
                            BLOCK_SIZE bsize, unsigned int ref_frame_cost,
                            PICK_MODE_CONTEXT *ctx, RD_STATS *this_rd_cost,
                            int64_t best_rd) {
  const AV1_COMMON *const cm = &cpi->common;
  MB_MODE_INFO *const mbmi = x->e_mbd.mi[0];
  PALETTE_MODE_INFO *const pmi = &mbmi->palette_mode_info;
  const int num_planes = av1_num_planes(cm);
  MACROBLOCKD *const xd = &x->e_mbd;
  int rate2 = 0;
  int64_t distortion2 = 0, best_rd_palette = best_rd, this_rd;
  int skippable = 0;
  uint8_t *const best_palette_color_map =
      x->palette_buffer->best_palette_color_map;
  uint8_t *const color_map = xd->plane[0].color_index_map;
  MB_MODE_INFO best_mbmi_palette = *mbmi;
  uint8_t best_tx_type_map[MAX_MIB_SIZE * MAX_MIB_SIZE];
  const ModeCosts *mode_costs = &x->mode_costs;
  const int *const intra_mode_cost =
      mode_costs->mbmode_cost[size_group_lookup[bsize]];
  const int rows = block_size_high[bsize];
  const int cols = block_size_wide[bsize];

  mbmi->mode = DC_PRED;
  mbmi->uv_mode = UV_DC_PRED;
  mbmi->ref_frame[0] = INTRA_FRAME;
  mbmi->ref_frame[1] = NONE_FRAME;
  av1_zero(pmi->palette_size);

  RD_STATS rd_stats_y;
  av1_invalid_rd_stats(&rd_stats_y);
  av1_rd_pick_palette_intra_sby(
      cpi, x, bsize, intra_mode_cost[DC_PRED], &best_mbmi_palette,
      best_palette_color_map, &best_rd_palette, &rd_stats_y.rate, NULL,
      &rd_stats_y.dist, &rd_stats_y.skip_txfm, NULL, ctx, best_tx_type_map);
  if (rd_stats_y.rate == INT_MAX || pmi->palette_size[0] == 0) {
    this_rd_cost->rdcost = INT64_MAX;
    return skippable;
  }

  av1_copy_array(xd->tx_type_map, best_tx_type_map, ctx->num_4x4_blk);
  memcpy(color_map, best_palette_color_map,
         rows * cols * sizeof(best_palette_color_map[0]));

  skippable = rd_stats_y.skip_txfm;
  distortion2 = rd_stats_y.dist;
  rate2 = rd_stats_y.rate + ref_frame_cost;
  if (num_planes > 1) {
    if (intra_search_state->rate_uv_intra == INT_MAX) {
      // We have not found any good uv mode yet, so we need to search for it.
      TX_SIZE uv_tx = av1_get_tx_size(AOM_PLANE_U, xd);
      av1_rd_pick_intra_sbuv_mode(cpi, x, &intra_search_state->rate_uv_intra,
                                  &intra_search_state->rate_uv_tokenonly,
                                  &intra_search_state->dist_uvs,
                                  &intra_search_state->skip_uvs, bsize, uv_tx);
      intra_search_state->mode_uv = mbmi->uv_mode;
      intra_search_state->pmi_uv = *pmi;
      intra_search_state->uv_angle_delta = mbmi->angle_delta[PLANE_TYPE_UV];
    }

    // We have found at least one good uv mode before, so copy and paste it
    // over.
    mbmi->uv_mode = intra_search_state->mode_uv;
    pmi->palette_size[1] = intra_search_state->pmi_uv.palette_size[1];
    if (pmi->palette_size[1] > 0) {
      memcpy(pmi->palette_colors + PALETTE_MAX_SIZE,
             intra_search_state->pmi_uv.palette_colors + PALETTE_MAX_SIZE,
             2 * PALETTE_MAX_SIZE * sizeof(pmi->palette_colors[0]));
    }
    mbmi->angle_delta[PLANE_TYPE_UV] = intra_search_state->uv_angle_delta;
    skippable = skippable && intra_search_state->skip_uvs;
    distortion2 += intra_search_state->dist_uvs;
    rate2 += intra_search_state->rate_uv_intra;
  }

  if (skippable) {
    rate2 -= rd_stats_y.rate;
    if (num_planes > 1) rate2 -= intra_search_state->rate_uv_tokenonly;
    rate2 += mode_costs->skip_txfm_cost[av1_get_skip_txfm_context(xd)][1];
  } else {
    rate2 += mode_costs->skip_txfm_cost[av1_get_skip_txfm_context(xd)][0];
  }
  this_rd = RDCOST(x->rdmult, rate2, distortion2);
  this_rd_cost->rate = rate2;
  this_rd_cost->dist = distortion2;
  this_rd_cost->rdcost = this_rd;
  return skippable;
}

void av1_search_palette_mode_luma(const AV1_COMP *cpi, MACROBLOCK *x,
                                  BLOCK_SIZE bsize, unsigned int ref_frame_cost,
                                  PICK_MODE_CONTEXT *ctx,
                                  RD_STATS *this_rd_cost, int64_t best_rd) {
  MB_MODE_INFO *const mbmi = x->e_mbd.mi[0];
  PALETTE_MODE_INFO *const pmi = &mbmi->palette_mode_info;
  MACROBLOCKD *const xd = &x->e_mbd;
  int64_t best_rd_palette = best_rd, this_rd;
  uint8_t *const best_palette_color_map =
      x->palette_buffer->best_palette_color_map;
  uint8_t *const color_map = xd->plane[0].color_index_map;
  MB_MODE_INFO best_mbmi_palette = *mbmi;
  uint8_t best_tx_type_map[MAX_MIB_SIZE * MAX_MIB_SIZE];
  const ModeCosts *mode_costs = &x->mode_costs;
  const int *const intra_mode_cost =
      mode_costs->mbmode_cost[size_group_lookup[bsize]];
  const int rows = block_size_high[bsize];
  const int cols = block_size_wide[bsize];

  mbmi->mode = DC_PRED;
  mbmi->uv_mode = UV_DC_PRED;
  mbmi->ref_frame[0] = INTRA_FRAME;
  mbmi->ref_frame[1] = NONE_FRAME;
  av1_zero(pmi->palette_size);

  RD_STATS rd_stats_y;
  av1_invalid_rd_stats(&rd_stats_y);
  av1_rd_pick_palette_intra_sby(
      cpi, x, bsize, intra_mode_cost[DC_PRED], &best_mbmi_palette,
      best_palette_color_map, &best_rd_palette, &rd_stats_y.rate, NULL,
      &rd_stats_y.dist, &rd_stats_y.skip_txfm, NULL, ctx, best_tx_type_map);
  if (rd_stats_y.rate == INT_MAX || pmi->palette_size[0] == 0) {
    this_rd_cost->rdcost = INT64_MAX;
    return;
  }

  av1_copy_array(xd->tx_type_map, best_tx_type_map, ctx->num_4x4_blk);
  memcpy(color_map, best_palette_color_map,
         rows * cols * sizeof(best_palette_color_map[0]));

  rd_stats_y.rate += ref_frame_cost;

  if (rd_stats_y.skip_txfm) {
    rd_stats_y.rate =
        ref_frame_cost +
        mode_costs->skip_txfm_cost[av1_get_skip_txfm_context(xd)][1];
  } else {
    rd_stats_y.rate +=
        mode_costs->skip_txfm_cost[av1_get_skip_txfm_context(xd)][0];
  }
  this_rd = RDCOST(x->rdmult, rd_stats_y.rate, rd_stats_y.dist);
  this_rd_cost->rate = rd_stats_y.rate;
  this_rd_cost->dist = rd_stats_y.dist;
  this_rd_cost->rdcost = this_rd;
  this_rd_cost->skip_txfm = rd_stats_y.skip_txfm;
}

/*!\brief Get the intra prediction by searching through tx_type and tx_size.
 *
 * \ingroup intra_mode_search
 * \callergraph
 * Currently this function is only used in the intra frame code path for
 * winner-mode processing.
 *
 * \return Returns whether the current mode is an improvement over best_rd.
 */
static inline int intra_block_yrd(const AV1_COMP *const cpi, MACROBLOCK *x,
                                  BLOCK_SIZE bsize, const int *bmode_costs,
                                  int64_t *best_rd, int *rate,
                                  int *rate_tokenonly, int64_t *distortion,
                                  uint8_t *skippable, MB_MODE_INFO *best_mbmi,
                                  PICK_MODE_CONTEXT *ctx) {
  MACROBLOCKD *const xd = &x->e_mbd;
  MB_MODE_INFO *const mbmi = xd->mi[0];
  RD_STATS rd_stats;
  // In order to improve txfm search, avoid rd based breakouts during winner
  // mode evaluation. Hence passing ref_best_rd as INT64_MAX by default when the
  // speed feature use_rd_based_breakout_for_intra_tx_search is disabled.
  int64_t ref_best_rd = cpi->sf.tx_sf.use_rd_based_breakout_for_intra_tx_search
                            ? *best_rd
                            : INT64_MAX;
  av1_pick_uniform_tx_size_type_yrd(cpi, x, &rd_stats, bsize, ref_best_rd);
  if (rd_stats.rate == INT_MAX) return 0;
  int this_rate_tokenonly = rd_stats.rate;
  if (!xd->lossless[mbmi->segment_id] && block_signals_txsize(mbmi->bsize)) {
    // av1_pick_uniform_tx_size_type_yrd above includes the cost of the tx_size
    // in the tokenonly rate, but for intra blocks, tx_size is always coded
    // (prediction granularity), so we account for it in the full rate,
    // not the tokenonly rate.
    this_rate_tokenonly -= tx_size_cost(x, bsize, mbmi->tx_size);
  }
  const int this_rate =
      rd_stats.rate +
      intra_mode_info_cost_y(cpi, x, mbmi, bsize, bmode_costs[mbmi->mode], 0);
  const int64_t this_rd = RDCOST(x->rdmult, this_rate, rd_stats.dist);
  if (this_rd < *best_rd) {
    *best_mbmi = *mbmi;
    *best_rd = this_rd;
    *rate = this_rate;
    *rate_tokenonly = this_rate_tokenonly;
    *distortion = rd_stats.dist;
    *skippable = rd_stats.skip_txfm;
    av1_copy_array(ctx->tx_type_map, xd->tx_type_map, ctx->num_4x4_blk);
    return 1;
  }
  return 0;
}

/*!\brief Search for the best filter_intra mode when coding inter frame.
 *
 * \ingroup intra_mode_search
 * \callergraph
 * This function loops through all filter_intra modes to find the best one.
 *
 * \remark Returns nothing, but updates the mbmi and rd_stats.
 */
static inline void handle_filter_intra_mode(const AV1_COMP *cpi, MACROBLOCK *x,
                                            BLOCK_SIZE bsize,
                                            const PICK_MODE_CONTEXT *ctx,
                                            RD_STATS *rd_stats_y, int mode_cost,
                                            int64_t best_rd,
                                            int64_t best_rd_so_far) {
  MACROBLOCKD *const xd = &x->e_mbd;
  MB_MODE_INFO *const mbmi = xd->mi[0];
  assert(mbmi->mode == DC_PRED &&
         av1_filter_intra_allowed_bsize(&cpi->common, bsize));

  RD_STATS rd_stats_y_fi;
  int filter_intra_selected_flag = 0;
  TX_SIZE best_tx_size = mbmi->tx_size;
  FILTER_INTRA_MODE best_fi_mode = FILTER_DC_PRED;
  uint8_t best_tx_type_map[MAX_MIB_SIZE * MAX_MIB_SIZE];
  av1_copy_array(best_tx_type_map, xd->tx_type_map, ctx->num_4x4_blk);
  mbmi->filter_intra_mode_info.use_filter_intra = 1;
  for (FILTER_INTRA_MODE fi_mode = FILTER_DC_PRED; fi_mode < FILTER_INTRA_MODES;
       ++fi_mode) {
    mbmi->filter_intra_mode_info.filter_intra_mode = fi_mode;
    av1_pick_uniform_tx_size_type_yrd(cpi, x, &rd_stats_y_fi, bsize, best_rd);
    if (rd_stats_y_fi.rate == INT_MAX) continue;
    const int this_rate_tmp =
        rd_stats_y_fi.rate +
        intra_mode_info_cost_y(cpi, x, mbmi, bsize, mode_cost, 0);
    const int64_t this_rd_tmp =
        RDCOST(x->rdmult, this_rate_tmp, rd_stats_y_fi.dist);

    if (this_rd_tmp != INT64_MAX && this_rd_tmp / 2 > best_rd) {
      break;
    }
    if (this_rd_tmp < best_rd_so_far) {
      best_tx_size = mbmi->tx_size;
      av1_copy_array(best_tx_type_map, xd->tx_type_map, ctx->num_4x4_blk);
      best_fi_mode = fi_mode;
      *rd_stats_y = rd_stats_y_fi;
      filter_intra_selected_flag = 1;
      best_rd_so_far = this_rd_tmp;
    }
  }

  mbmi->tx_size = best_tx_size;
  av1_copy_array(xd->tx_type_map, best_tx_type_map, ctx->num_4x4_blk);

  if (filter_intra_selected_flag) {
    mbmi->filter_intra_mode_info.use_filter_intra = 1;
    mbmi->filter_intra_mode_info.filter_intra_mode = best_fi_mode;
  } else {
    mbmi->filter_intra_mode_info.use_filter_intra = 0;
  }
}

// Evaluate a given luma intra-mode in inter frames.
int av1_handle_intra_y_mode(IntraModeSearchState *intra_search_state,
                            const AV1_COMP *cpi, MACROBLOCK *x,
                            BLOCK_SIZE bsize, unsigned int ref_frame_cost,
                            const PICK_MODE_CONTEXT *ctx, RD_STATS *rd_stats_y,
                            int64_t best_rd, int *mode_cost_y, int64_t *rd_y,
                            int64_t *best_model_rd,
                            int64_t top_intra_model_rd[]) {
  const AV1_COMMON *cm = &cpi->common;
  const INTRA_MODE_SPEED_FEATURES *const intra_sf = &cpi->sf.intra_sf;
  MACROBLOCKD *const xd = &x->e_mbd;
  MB_MODE_INFO *const mbmi = xd->mi[0];
  assert(mbmi->ref_frame[0] == INTRA_FRAME);
  const PREDICTION_MODE mode = mbmi->mode;
  const ModeCosts *mode_costs = &x->mode_costs;
  const int mode_cost =
      mode_costs->mbmode_cost[size_group_lookup[bsize]][mode] + ref_frame_cost;
  const int skip_ctx = av1_get_skip_txfm_context(xd);
  int known_rate = mode_cost + mode_costs->skip_txfm_cost[skip_ctx][0];
  const int64_t known_rd = RDCOST(x->rdmult, known_rate, 0);
  if (known_rd > best_rd) {
    intra_search_state->skip_intra_modes = 1;
    return 0;
  }

  const int is_directional_mode = av1_is_directional_mode(mode);
  if (is_directional_mode && av1_use_angle_delta(bsize) &&
      cpi->oxcf.intra_mode_cfg.enable_angle_delta) {
    if (intra_sf->intra_pruning_with_hog &&
        !intra_search_state->dir_mode_skip_mask_ready) {
      const float thresh[4] = { -1.2f, 0.0f, 0.0f, 1.2f };
      const int is_chroma = 0;
      prune_intra_mode_with_hog(x, bsize, cm->seq_params->sb_size,
                                thresh[intra_sf->intra_pruning_with_hog - 1],
                                intra_search_state->directional_mode_skip_mask,
                                is_chroma);
      intra_search_state->dir_mode_skip_mask_ready = 1;
    }
    if (intra_search_state->directional_mode_skip_mask[mode]) return 0;
  }
  const TX_SIZE tx_size = AOMMIN(TX_32X32, max_txsize_lookup[bsize]);
  const int64_t this_model_rd =
      intra_model_rd(&cpi->common, x, 0, bsize, tx_size, /*use_hadamard=*/1,
                     cpi->do_border_pad);

  const int model_rd_index_for_pruning =
      get_model_rd_index_for_pruning(x, intra_sf);

  if (prune_intra_y_mode(this_model_rd, best_model_rd, top_intra_model_rd,
                         intra_sf->top_intra_model_count_allowed,
                         model_rd_index_for_pruning))
    return 0;
  av1_init_rd_stats(rd_stats_y);
  av1_pick_uniform_tx_size_type_yrd(cpi, x, rd_stats_y, bsize, best_rd);

  // Pick filter intra modes.
  if (mode == DC_PRED && av1_filter_intra_allowed_bsize(cm, bsize)) {
    int try_filter_intra = 1;
    int64_t best_rd_so_far = INT64_MAX;
    if (rd_stats_y->rate != INT_MAX) {
      // best_rd_so_far is the rdcost of DC_PRED without using filter_intra.
      // Later, in filter intra search, best_rd_so_far is used for comparison.
      mbmi->filter_intra_mode_info.use_filter_intra = 0;
      const int tmp_rate =
          rd_stats_y->rate +
          intra_mode_info_cost_y(cpi, x, mbmi, bsize, mode_cost, 0);
      best_rd_so_far = RDCOST(x->rdmult, tmp_rate, rd_stats_y->dist);
      try_filter_intra = (best_rd_so_far / 2) <= best_rd;
    } else if (intra_sf->skip_filter_intra_in_inter_frames >= 1) {
      // As rd cost of luma intra dc mode is more than best_rd (i.e.,
      // rd_stats_y->rate = INT_MAX), skip the evaluation of filter intra modes.
      try_filter_intra = 0;
    }

    if (try_filter_intra) {
      handle_filter_intra_mode(cpi, x, bsize, ctx, rd_stats_y, mode_cost,
                               best_rd, best_rd_so_far);
    }
  }

  if (rd_stats_y->rate == INT_MAX) return 0;

  *mode_cost_y = intra_mode_info_cost_y(cpi, x, mbmi, bsize, mode_cost, 0);
  const int rate_y = rd_stats_y->skip_txfm
                         ? mode_costs->skip_txfm_cost[skip_ctx][1]
                         : rd_stats_y->rate;
  *rd_y = RDCOST(x->rdmult, rate_y + *mode_cost_y, rd_stats_y->dist);
  if (best_rd < (INT64_MAX / 2) && *rd_y > (best_rd + (best_rd >> 2))) {
    intra_search_state->skip_intra_modes = 1;
    return 0;
  }

  return 1;
}

int av1_search_intra_uv_modes_in_interframe(
    IntraModeSearchState *intra_search_state, const AV1_COMP *cpi,
    MACROBLOCK *x, BLOCK_SIZE bsize, RD_STATS *rd_stats,
    const RD_STATS *rd_stats_y, RD_STATS *rd_stats_uv, int64_t best_rd) {
  const AV1_COMMON *cm = &cpi->common;
  MACROBLOCKD *const xd = &x->e_mbd;
  MB_MODE_INFO *const mbmi = xd->mi[0];
  assert(mbmi->ref_frame[0] == INTRA_FRAME);

  // TODO(chiyotsai@google.com): Consolidate the chroma search code here with
  // the one in av1_search_palette_mode.
  PALETTE_MODE_INFO *const pmi = &mbmi->palette_mode_info;
  const int try_palette =
      cpi->oxcf.tool_cfg.enable_palette &&
      av1_allow_palette(cm->features.allow_screen_content_tools, mbmi->bsize);
  assert(intra_search_state->rate_uv_intra == INT_MAX);
  // If no good uv-predictor had been found, search for it.
  const TX_SIZE uv_tx = av1_get_tx_size(AOM_PLANE_U, xd);
  av1_rd_pick_intra_sbuv_mode(cpi, x, &intra_search_state->rate_uv_intra,
                              &intra_search_state->rate_uv_tokenonly,
                              &intra_search_state->dist_uvs,
                              &intra_search_state->skip_uvs, bsize, uv_tx);
  intra_search_state->mode_uv = mbmi->uv_mode;
  if (try_palette) intra_search_state->pmi_uv = *pmi;
  intra_search_state->uv_angle_delta = mbmi->angle_delta[PLANE_TYPE_UV];

  const int uv_rate = intra_search_state->rate_uv_tokenonly;
  const int64_t uv_dist = intra_search_state->dist_uvs;
  const int64_t uv_rd = RDCOST(x->rdmult, uv_rate, uv_dist);
  if (uv_rd > best_rd) {
    // If there is no good intra uv-mode available, we can skip all intra
    // modes.
    intra_search_state->skip_intra_modes = 1;
    return 0;
  }

  // If we are here, then the encoder has found at least one good intra uv
  // predictor, so we can directly copy its statistics over.
  // TODO(any): the stats here is not right if the best uv mode is CFL but the
  // best y mode is palette.
  rd_stats_uv->rate = intra_search_state->rate_uv_tokenonly;
  rd_stats_uv->dist = intra_search_state->dist_uvs;
  rd_stats_uv->skip_txfm = intra_search_state->skip_uvs;
  rd_stats->skip_txfm = rd_stats_y->skip_txfm && rd_stats_uv->skip_txfm;
  mbmi->uv_mode = intra_search_state->mode_uv;
  if (try_palette) {
    pmi->palette_size[1] = intra_search_state->pmi_uv.palette_size[1];
    memcpy(pmi->palette_colors + PALETTE_MAX_SIZE,
           intra_search_state->pmi_uv.palette_colors + PALETTE_MAX_SIZE,
           2 * PALETTE_MAX_SIZE * sizeof(pmi->palette_colors[0]));
  }
  mbmi->angle_delta[PLANE_TYPE_UV] = intra_search_state->uv_angle_delta;

  return 1;
}

// Checks if odd delta angles can be pruned based on rdcosts of even delta
// angles of the corresponding directional mode.
static inline int prune_luma_odd_delta_angles_using_rd_cost(
    const MB_MODE_INFO *const mbmi, const int64_t *const intra_modes_rd_cost,
    int64_t best_rd, int prune_luma_odd_delta_angles_in_intra) {
  const int luma_delta_angle = mbmi->angle_delta[PLANE_TYPE_Y];
  if (!prune_luma_odd_delta_angles_in_intra ||
      !av1_is_directional_mode(mbmi->mode) || !(abs(luma_delta_angle) & 1) ||
      best_rd == INT64_MAX)
    return 0;

  const int64_t rd_thresh = best_rd + (best_rd >> 3);

  // Neighbour rdcosts are considered for pruning of odd delta angles as
  // mentioned below:
  // Delta angle      Delta angle rdcost
  // to be pruned     to be considered
  //    -3                   -2
  //    -1                -2, 0
  //     1                 0, 2
  //     3                    2
  return intra_modes_rd_cost[luma_delta_angle + MAX_ANGLE_DELTA] > rd_thresh &&
         intra_modes_rd_cost[luma_delta_angle + MAX_ANGLE_DELTA + 2] >
             rd_thresh;
}

// Outline cold HOG mask buffer allocation off Y mode search stack.
static AOM_NOINLINE uint16_t compute_hog_prune_mask_y(const MACROBLOCK *x,
                                                      BLOCK_SIZE bsize,
                                                      BLOCK_SIZE sb_size,
                                                      int hog_level) {
  assert(hog_level >= 1 && hog_level <= 4);
  // Less aggressive thresholds are used here than those used in inter frame
  // encoding in av1_handle_intra_y_mode() because we want key frames/intra
  // frames to have higher quality.
  static const float thresh[4] = { -1.2f, -1.2f, -0.6f, 0.4f };
  uint8_t directional_mode_skip_mask[D67_PRED + 1] = { 0 };
  prune_intra_mode_with_hog(x, bsize, sb_size, thresh[hog_level - 1],
                            directional_mode_skip_mask, /*is_chroma=*/0);
  uint16_t skip_mask = 0;
  for (int m = V_PRED; m <= D67_PRED; ++m) {
    if (directional_mode_skip_mask[m]) skip_mask |= (uint16_t)(1u << m);
  }
  return skip_mask;
}

static inline void init_intra_modes_rd_cost(
    int64_t rd_cost[D67_PRED - V_PRED + 1][SIZE_OF_ANGLE_DELTA_RD_COST_ARRAY]) {
  for (int i = 0; i < D67_PRED - V_PRED + 1; i++) {
    for (int j = 0; j < SIZE_OF_ANGLE_DELTA_RD_COST_ARRAY; j++) {
      rd_cost[i][j] = INT64_MAX;
    }
  }
}

// Finds the best non-intrabc mode on an intra frame.
#if HAVE_NEON && AOM_ARCH_AARCH64
// Inline predict+SATD helper inside outlined 8x8 NEON loop.
static inline int64_t intra_model_rd_8x8_luma_neon(const AV1_COMMON *cm,
                                                   MACROBLOCK *const x) {
  MACROBLOCKD *const xd = &x->e_mbd;
  av1_predict_intra_block_facade(cm, xd, 0, 0, 0, TX_8X8);
  const struct macroblock_plane *const p = &x->plane[0];
  const struct macroblockd_plane *const pd = &xd->plane[0];
  return (int64_t)av1_hadamard_satd_8x8_sub(p->src.buf, p->src.stride,
                                            pd->dst.buf, pd->dst.stride);
}
#endif  // HAVE_NEON && AOM_ARCH_AARCH64

/*!\cond */
typedef struct {
  const AV1_COMP *cpi;
  MACROBLOCK *x;
  PICK_MODE_CONTEXT *ctx;
  const int *bmode_costs;
  int *rate;
  int *rate_tokenonly;
  int64_t *distortion;
  uint8_t *skippable;
  MB_MODE_INFO *best_mbmi;
  int64_t (*intra_modes_rd_cost)[SIZE_OF_ANGLE_DELTA_RD_COST_ARRAY];
  int64_t best_rd;
  int beat_best_rd;
  BLOCK_SIZE bsize;
  int subtract_tx_size_cost;
  int multi_winner_mode_type;
  int is_allintra;
} IntraYPostPruneState;
/*!\endcond */

// Outline post-prune full TX/RD evaluation to keep model loop compact.
static AOM_NOINLINE void eval_intra_y_mode_after_prune(
    IntraYPostPruneState *st) {
  const AV1_COMP *const cpi = st->cpi;
  MACROBLOCK *const x = st->x;
  MACROBLOCKD *const xd = &x->e_mbd;
  MB_MODE_INFO *const mbmi = xd->mi[0];
  const PREDICTION_MODE cur_mode = mbmi->mode;
  const BLOCK_SIZE bsize = st->bsize;
  RD_STATS this_rd_stats;
  av1_pick_uniform_tx_size_type_yrd(cpi, x, &this_rd_stats, bsize, st->best_rd);
  int this_rate_tokenonly = this_rd_stats.rate;
  const int64_t this_distortion = this_rd_stats.dist;
  const int s = this_rd_stats.skip_txfm;

  if (this_rate_tokenonly == INT_MAX) return;

  if (st->subtract_tx_size_cost) {
    this_rate_tokenonly -= tx_size_cost(x, bsize, mbmi->tx_size);
  }
  const int this_rate =
      this_rd_stats.rate +
      intra_mode_info_cost_y(cpi, x, mbmi, bsize, st->bmode_costs[cur_mode], 0);
  int64_t this_rd = RDCOST(x->rdmult, this_rate, this_distortion);

  if (st->is_allintra && (this_rd != INT64_MAX)) {
    this_rd = apply_allintra_variance_factor(cpi, x, bsize, this_rd);
  }

  if (st->intra_modes_rd_cost != NULL && cur_mode >= V_PRED &&
      cur_mode <= D67_PRED) {
    const int luma_delta_angle = mbmi->angle_delta[PLANE_TYPE_Y];
    st->intra_modes_rd_cost[cur_mode - V_PRED]
                           [luma_delta_angle + MAX_ANGLE_DELTA + 1] = this_rd;
  }

  const int txfm_search_done = 1;
  store_winner_mode_stats(cpi, x, mbmi, NULL, NULL, NULL, 0, NULL, bsize,
                          this_rd, st->multi_winner_mode_type,
                          txfm_search_done);
  if (this_rd < st->best_rd) {
    *st->best_mbmi = *mbmi;
    st->best_rd = this_rd;
    st->beat_best_rd = 1;
    *st->rate = this_rate;
    *st->rate_tokenonly = this_rate_tokenonly;
    *st->distortion = this_distortion;
    *st->skippable = s;
    av1_copy_array(st->ctx->tx_type_map, xd->tx_type_map, st->ctx->num_4x4_blk);
  }
}

#if HAVE_NEON && AOM_ARCH_AARCH64
// Outline specialized 8x8 cnt4 NEON loop (-0.71% rt_s7, -0.36% comb A720 ABBA).
static AOM_NOINLINE int64_t rd_pick_intra_sby_8x8_cnt4_neon(
    const AV1_COMMON *cm, MACROBLOCK *x, IntraYPostPruneState *st,
    uint64_t active_mode_mask) {
  assert(st->bsize == BLOCK_8X8);
  MB_MODE_INFO *const mbmi = x->e_mbd.mi[0];
  const uint16_t *const mode_angle_tbl = y_idx_to_mode_angle[0];
  int64_t top0 = INT64_MAX;
  int64_t top1 = INT64_MAX;
  int64_t top2 = INT64_MAX;
  int64_t top3 = INT64_MAX;
  while (active_mode_mask != 0) {
    const int mode_idx = aom_ctzll(active_mode_mask);
    active_mode_mask &= active_mode_mask - 1ULL;

    const uint16_t ma = mode_angle_tbl[mode_idx];
    const PREDICTION_MODE cur_mode = (PREDICTION_MODE)(ma & 0xffu);
    mbmi->mode = cur_mode;
    mbmi->angle_delta[PLANE_TYPE_Y] = (int8_t)(ma >> 8);

    const int64_t this_model_rd = intra_model_rd_8x8_luma_neon(cm, x);
    if (prune_intra_y_mode_cnt4(this_model_rd, &top0, &top1, &top2, &top3, 0,
                                cur_mode)) {
      continue;
    }

    eval_intra_y_mode_after_prune(st);
  }
  return top0;
}
#endif  // HAVE_NEON && AOM_ARCH_AARCH64

static AOM_FORCE_INLINE int prune_intra_y_mode_scalar(
    int64_t this_model_rd, int64_t *top0, int64_t *top1, int64_t *top2,
    int64_t *top3, int max_model_cnt_allowed, uint16_t reduce_idx_mode_mask,
    PREDICTION_MODE cur_mode) {
  static_assert(TOP_INTRA_MODEL_COUNT == 4,
                "prune_intra_y_mode_scalar assumes TOP_INTRA_MODEL_COUNT == 4");
  assert(max_model_cnt_allowed >= 1 &&
         max_model_cnt_allowed <= TOP_INTRA_MODEL_COUNT);
  if (max_model_cnt_allowed == 4) {
    return prune_intra_y_mode_cnt4(this_model_rd, top0, top1, top2, top3,
                                   reduce_idx_mode_mask, cur_mode);
  }
  const int reduce_idx = (reduce_idx_mode_mask >> cur_mode) & 1u;
  if (max_model_cnt_allowed == 2) {
    return prune_intra_y_mode_cnt2(this_model_rd, top0, top1, reduce_idx);
  }
  if (max_model_cnt_allowed == 3) {
    return prune_intra_y_mode_cnt3(this_model_rd, top0, top1, top2, reduce_idx);
  }
  return prune_intra_y_mode_cnt1(this_model_rd, top0);
}

// Outline odd-angle pruning loop (576B intra_modes_rd_cost) off common path.
static AOM_NOINLINE int64_t rd_pick_intra_sby_mode_loop_odd_angle(
    IntraYPostPruneState *st, uint64_t active_mode_mask, TX_SIZE model_tx_size,
    int max_model_cnt_allowed, uint16_t reduce_idx_mode_mask,
    bool do_border_pad) {
  const AV1_COMP *const cpi = st->cpi;
  const AV1_COMMON *const cm = &cpi->common;
  MACROBLOCK *const x = st->x;
  MB_MODE_INFO *const mbmi = x->e_mbd.mi[0];
  const BLOCK_SIZE bsize = st->bsize;
  const uint16_t *const mode_angle_tbl = y_idx_to_mode_angle[1];
  int64_t top0 = INT64_MAX;
  int64_t top1 = INT64_MAX;
  int64_t top2 = INT64_MAX;
  int64_t top3 = INT64_MAX;
  int64_t intra_modes_rd_cost[D67_PRED - V_PRED + 1]
                             [SIZE_OF_ANGLE_DELTA_RD_COST_ARRAY];
  init_intra_modes_rd_cost(intra_modes_rd_cost);
  st->intra_modes_rd_cost = intra_modes_rd_cost;

  while (active_mode_mask != 0) {
    const int mode_idx = aom_ctzll(active_mode_mask);
    active_mode_mask &= active_mode_mask - 1ULL;

    const uint16_t ma = mode_angle_tbl[mode_idx];
    const PREDICTION_MODE cur_mode = (PREDICTION_MODE)(ma & 0xffu);
    const int luma_delta_angle = (int8_t)(ma >> 8);
    mbmi->mode = cur_mode;
    mbmi->angle_delta[PLANE_TYPE_Y] = luma_delta_angle;

    if (luma_delta_angle & 1) {
      assert(cur_mode >= V_PRED && cur_mode <= D67_PRED);
      if (prune_luma_odd_delta_angles_using_rd_cost(
              mbmi, intra_modes_rd_cost[cur_mode - V_PRED], st->best_rd, 1)) {
        continue;
      }
    }

    const int64_t this_model_rd = intra_model_rd(
        cm, x, 0, bsize, model_tx_size, /*use_hadamard=*/1, do_border_pad);
    if (prune_intra_y_mode_scalar(this_model_rd, &top0, &top1, &top2, &top3,
                                  max_model_cnt_allowed, reduce_idx_mode_mask,
                                  cur_mode)) {
      continue;
    }

    eval_intra_y_mode_after_prune(st);
  }
  st->intra_modes_rd_cost = NULL;
  return top0;
}

// Keep generic Y mode loop outlined to isolate specialized 8x8 NEON loop.
static AOM_NOINLINE int64_t rd_pick_intra_sby_mode_loop_generic(
    IntraYPostPruneState *st, uint64_t active_mode_mask, TX_SIZE model_tx_size,
    int max_model_cnt_allowed, uint16_t reduce_idx_mode_mask,
    bool do_border_pad) {
  const AV1_COMP *const cpi = st->cpi;
  const AV1_COMMON *const cm = &cpi->common;
  MACROBLOCK *const x = st->x;
  MB_MODE_INFO *const mbmi = x->e_mbd.mi[0];
  const BLOCK_SIZE bsize = st->bsize;
  const uint16_t *const mode_angle_tbl = y_idx_to_mode_angle[0];
  int64_t top0 = INT64_MAX;
  int64_t top1 = INT64_MAX;
  int64_t top2 = INT64_MAX;
  int64_t top3 = INT64_MAX;

  while (active_mode_mask != 0) {
    const int mode_idx = aom_ctzll(active_mode_mask);
    active_mode_mask &= active_mode_mask - 1ULL;

    const uint16_t ma = mode_angle_tbl[mode_idx];
    const PREDICTION_MODE cur_mode = (PREDICTION_MODE)(ma & 0xffu);
    mbmi->mode = cur_mode;
    mbmi->angle_delta[PLANE_TYPE_Y] = (int8_t)(ma >> 8);

    const int64_t this_model_rd = intra_model_rd(
        cm, x, 0, bsize, model_tx_size, /*use_hadamard=*/1, do_border_pad);
    if (prune_intra_y_mode_scalar(this_model_rd, &top0, &top1, &top2, &top3,
                                  max_model_cnt_allowed, reduce_idx_mode_mask,
                                  cur_mode)) {
      continue;
    }

    eval_intra_y_mode_after_prune(st);
  }
  return top0;
}

int64_t av1_rd_pick_intra_sby_mode(const AV1_COMP *const cpi, MACROBLOCK *x,
                                   int *rate, int *rate_tokenonly,
                                   int64_t *distortion, uint8_t *skippable,
                                   BLOCK_SIZE bsize, int64_t best_rd,
                                   PICK_MODE_CONTEXT *ctx) {
  MACROBLOCKD *const xd = &x->e_mbd;
  MB_MODE_INFO *const mbmi = xd->mi[0];
  assert(!is_inter_block(mbmi));
  int64_t best_model_rd = INT64_MAX;
  const int *bmode_costs;
  const IntraModeCfg *const intra_mode_cfg = &cpi->oxcf.intra_mode_cfg;
  PALETTE_MODE_INFO *const pmi = &mbmi->palette_mode_info;
  const int try_palette =
      cpi->oxcf.tool_cfg.enable_palette &&
      av1_allow_palette(cpi->common.features.allow_screen_content_tools,
                        mbmi->bsize);
  uint8_t *best_palette_color_map =
      try_palette ? x->palette_buffer->best_palette_color_map : NULL;
  const MB_MODE_INFO *above_mi = xd->above_mbmi;
  const MB_MODE_INFO *left_mi = xd->left_mbmi;
  const PREDICTION_MODE A = av1_above_block_mode(above_mi);
  const PREDICTION_MODE L = av1_left_block_mode(left_mi);
  const int above_ctx = intra_mode_context[A];
  const int left_ctx = intra_mode_context[L];
  bmode_costs = x->mode_costs.y_mode_costs[above_ctx][left_ctx];

  mbmi->angle_delta[PLANE_TYPE_Y] = 0;
  const INTRA_MODE_SPEED_FEATURES *const intra_sf = &cpi->sf.intra_sf;
  uint16_t hog_prune_mask = 0;
  if (intra_sf->intra_pruning_with_hog) {
    hog_prune_mask =
        compute_hog_prune_mask_y(x, bsize, cpi->common.seq_params->sb_size,
                                 intra_sf->intra_pruning_with_hog);
  }
  mbmi->filter_intra_mode_info.use_filter_intra = 0;
  pmi->palette_size[0] = 0;

  // Set params for mode evaluation
  set_mode_eval_params(cpi, x, MODE_EVAL);

  MB_MODE_INFO best_mbmi = *mbmi;
  x->winner_mode_count = 0;

  // Searches the intra-modes except for intrabc, palette, and filter_intra.
  const int max_model_cnt_allowed = intra_sf->top_intra_model_count_allowed;
  const int use_angle_delta =
      av1_use_angle_delta(bsize) && intra_mode_cfg->enable_angle_delta;
  const int reorder_odd_angles = intra_sf->prune_luma_odd_delta_angles_in_intra;
  const int eval_delta_angles =
      use_angle_delta && intra_mode_cfg->enable_directional_intra;

  uint16_t allowed_mode_mask =
      intra_sf->intra_y_mode_mask[max_txsize_lookup[bsize]];
  if (!intra_mode_cfg->enable_diagonal_intra)
    allowed_mode_mask &=
        (uint16_t)~((1u << D45_PRED) | (1u << D135_PRED) | (1u << D113_PRED) |
                    (1u << D157_PRED) | (1u << D203_PRED) | (1u << D67_PRED));
  if (!intra_mode_cfg->enable_directional_intra)
    allowed_mode_mask &=
        (uint16_t)~((1u << V_PRED) | (1u << H_PRED) | (1u << D45_PRED) |
                    (1u << D135_PRED) | (1u << D113_PRED) | (1u << D157_PRED) |
                    (1u << D203_PRED) | (1u << D67_PRED));
  if (!intra_mode_cfg->enable_smooth_intra || intra_sf->disable_smooth_intra) {
    allowed_mode_mask &=
        (uint16_t)~((1u << SMOOTH_H_PRED) | (1u << SMOOTH_V_PRED));
    if (!intra_mode_cfg->enable_smooth_intra ||
        intra_sf->prune_filter_intra_level == 0)
      allowed_mode_mask &= (uint16_t)~(1u << SMOOTH_PRED);
  }
  if (!intra_mode_cfg->enable_paeth_intra)
    allowed_mode_mask &= (uint16_t)~(1u << PAETH_PRED);
  if (x->use_mb_mode_cache)
    allowed_mode_mask &= (uint16_t)(1u << x->mb_mode_cache->mode);
  allowed_mode_mask &= (uint16_t)~(uint32_t)hog_prune_mask;

  // Build single bitmask of active mode_idx in [0, LUMA_MODE_COUNT) so we only
  // evaluate allowed modes while keeping a single compact loop body.
  const uint32_t base_idx_mask =
      y_mode_to_idx_lo[allowed_mode_mask & 0x7fu] |
      y_mode_to_idx_hi[(allowed_mode_mask >> 7) & 0x3fu];
  uint64_t active_mode_mask = (uint64_t)base_idx_mask;
  if (eval_delta_angles) {
    const uint8_t dir_mask = (uint8_t)((allowed_mode_mask >> V_PRED) & 0xffu);
    active_mode_mask |=
        ((uint64_t)dir_mode_nibble_to_angle_mask[dir_mask & 0xfu]
         << INTRA_MODE_END) |
        ((uint64_t)dir_mode_nibble_to_angle_mask[dir_mask >> 4]
         << (INTRA_MODE_END + 4 * 6));
  }
  const int use_odd_angle_pruning =
      reorder_odd_angles && ((active_mode_mask >> INTRA_MODE_END) != 0);

  // Hoist loop-invariant neighbor mode comparisons for
  // get_model_rd_index_for_pruning while preserving per-mode index selection.
  uint16_t reduce_idx_mode_mask = 0;
  if (intra_sf->adapt_top_model_rd_count_using_neighbors) {
    const uint16_t all_modes = (uint16_t)((1u << INTRA_MODES) - 1u);
    uint16_t neq_left = 0;
    uint16_t neq_above = 0;
    if (xd->left_available) {
      const PREDICTION_MODE lm = xd->left_mbmi->mode;
      const uint16_t lm_bit = (lm < INTRA_MODES) ? (uint16_t)(1u << lm) : 0u;
      neq_left = all_modes ^ lm_bit;
    }
    if (xd->up_available) {
      const PREDICTION_MODE am = xd->above_mbmi->mode;
      const uint16_t am_bit = (am < INTRA_MODES) ? (uint16_t)(1u << am) : 0u;
      neq_above = all_modes ^ am_bit;
    }
    reduce_idx_mode_mask =
        (x->qindex <= 127) ? (neq_left | neq_above) : (neq_left & neq_above);
  }

  IntraYPostPruneState st;
  st.cpi = cpi;
  st.x = x;
  st.ctx = ctx;
  st.bmode_costs = bmode_costs;
  st.rate = rate;
  st.rate_tokenonly = rate_tokenonly;
  st.distortion = distortion;
  st.skippable = skippable;
  st.best_mbmi = &best_mbmi;
  st.intra_modes_rd_cost = NULL;
  st.best_rd = best_rd;
  st.beat_best_rd = 0;
  st.bsize = bsize;
  st.subtract_tx_size_cost =
      !xd->lossless[mbmi->segment_id] && block_signals_txsize(mbmi->bsize);
  st.multi_winner_mode_type = cpi->sf.winner_mode_sf.multi_winner_mode_type;
  st.is_allintra = (cpi->oxcf.mode == ALLINTRA) &&
                   (INTRA_RD_VAR_THRESH(cpi->oxcf.speed) > 0);

  const TX_SIZE model_tx_size = AOMMIN(TX_32X32, max_txsize_lookup[bsize]);
  const bool do_border_pad = cpi->do_border_pad;
#if HAVE_NEON && AOM_ARCH_AARCH64
  const AV1_COMMON *const cm = &cpi->common;
  const bool need_border_pad =
      do_border_pad && (x->pix_to_bottom_edge < 0 || x->pix_to_right_edge < 0);
  const bool use_fast_8x8_neon = av1_has_fused_hadamard_satd_sub() &&
                                 (bsize == BLOCK_8X8) && !need_border_pad &&
                                 !is_cur_buf_hbd(xd);
  if (use_fast_8x8_neon && max_model_cnt_allowed == 4 &&
      !use_odd_angle_pruning && reduce_idx_mode_mask == 0) {
    best_model_rd =
        rd_pick_intra_sby_8x8_cnt4_neon(cm, x, &st, active_mode_mask);
  } else
#endif  // HAVE_NEON && AOM_ARCH_AARCH64
    if (use_odd_angle_pruning) {
      best_model_rd = rd_pick_intra_sby_mode_loop_odd_angle(
          &st, active_mode_mask, model_tx_size, max_model_cnt_allowed,
          reduce_idx_mode_mask, do_border_pad);
    } else {
      best_model_rd = rd_pick_intra_sby_mode_loop_generic(
          &st, active_mode_mask, model_tx_size, max_model_cnt_allowed,
          reduce_idx_mode_mask, do_border_pad);
    }
  best_rd = st.best_rd;
  int beat_best_rd = st.beat_best_rd;

  // Searches palette
  if (try_palette) {
    av1_rd_pick_palette_intra_sby(cpi, x, bsize, bmode_costs[DC_PRED],
                                  &best_mbmi, best_palette_color_map, &best_rd,
                                  rate, rate_tokenonly, distortion, skippable,
                                  &beat_best_rd, ctx, ctx->tx_type_map);
  }

  // Searches filter_intra
  if (beat_best_rd && intra_sf->prune_filter_intra_level != 2 &&
      av1_filter_intra_allowed_bsize(&cpi->common, bsize)) {
    if (rd_pick_filter_intra_sby(cpi, x, rate, rate_tokenonly, distortion,
                                 skippable, bsize, bmode_costs[DC_PRED],
                                 best_mbmi.mode, &best_rd, &best_model_rd,
                                 ctx)) {
      best_mbmi = *mbmi;
    }
  }

  // No mode is identified with less rd value than best_rd passed to this
  // function. In such cases winner mode processing is not necessary and return
  // best_rd as INT64_MAX to indicate best mode is not identified
  if (!beat_best_rd) return INT64_MAX;

  // In multi-winner mode processing, perform tx search for few best modes
  // identified during mode evaluation. Winner mode processing uses best tx
  // configuration for tx search.
  if (cpi->sf.winner_mode_sf.multi_winner_mode_type) {
    int best_mode_idx = 0;
    int block_width, block_height;
    uint8_t *color_map_dst = xd->plane[PLANE_TYPE_Y].color_index_map;
    av1_get_block_dimensions(bsize, AOM_PLANE_Y, xd, &block_width,
                             &block_height, NULL, NULL);

    for (int mode_idx = 0; mode_idx < x->winner_mode_count; mode_idx++) {
      *mbmi = x->winner_mode_stats[mode_idx].mbmi;
      if (is_winner_mode_processing_enabled(cpi, x, mbmi, 0)) {
        // Restore color_map of palette mode before winner mode processing
        if (mbmi->palette_mode_info.palette_size[0] > 0) {
          uint8_t *color_map_src =
              x->winner_mode_stats[mode_idx].color_index_map;
          memcpy(color_map_dst, color_map_src,
                 block_width * block_height * sizeof(*color_map_src));
        }
        // Set params for winner mode evaluation
        set_mode_eval_params(cpi, x, WINNER_MODE_EVAL);

        // Winner mode processing
        // If previous searches use only the default tx type/no R-D optimization
        // of quantized coeffs, do an extra search for the best tx type/better
        // R-D optimization of quantized coeffs
        if (intra_block_yrd(cpi, x, bsize, bmode_costs, &best_rd, rate,
                            rate_tokenonly, distortion, skippable, &best_mbmi,
                            ctx))
          best_mode_idx = mode_idx;
      }
    }
    // Copy color_map of palette mode for final winner mode
    if (best_mbmi.palette_mode_info.palette_size[0] > 0) {
      uint8_t *color_map_src =
          x->winner_mode_stats[best_mode_idx].color_index_map;
      memcpy(color_map_dst, color_map_src,
             block_width * block_height * sizeof(*color_map_src));
    }
  } else {
    // If previous searches use only the default tx type/no R-D optimization of
    // quantized coeffs, do an extra search for the best tx type/better R-D
    // optimization of quantized coeffs
    if (is_winner_mode_processing_enabled(cpi, x, mbmi, 0)) {
      // Set params for winner mode evaluation
      set_mode_eval_params(cpi, x, WINNER_MODE_EVAL);
      *mbmi = best_mbmi;
      intra_block_yrd(cpi, x, bsize, bmode_costs, &best_rd, rate,
                      rate_tokenonly, distortion, skippable, &best_mbmi, ctx);
    }
  }
  *mbmi = best_mbmi;
  av1_copy_array(xd->tx_type_map, ctx->tx_type_map, ctx->num_4x4_blk);
  return best_rd;
}

void av1_lowbd_generate_hog_c(const uint8_t *src, int stride, int rows,
                              int cols, float *hist) {
  lowbd_generate_hog(src, stride, rows, cols, hist, get_hist_bin_idx);
}

void av1_lowbd_compute_gradient_info_sb_c(MACROBLOCK *const x,
                                          BLOCK_SIZE sb_size,
                                          PLANE_TYPE plane) {
  lowbd_compute_gradient_info_sb(x, sb_size, plane, get_hist_bin_idx);
}

#if CONFIG_AV1_HIGHBITDEPTH
void av1_highbd_generate_hog_c(const uint8_t *src8, int stride, int rows,
                               int cols, float *hist) {
  highbd_generate_hog(src8, stride, rows, cols, hist, get_hist_bin_idx);
}

void av1_highbd_compute_gradient_info_sb_c(MACROBLOCK *const x,
                                           BLOCK_SIZE sb_size,
                                           PLANE_TYPE plane) {
  highbd_compute_gradient_info_sb(x, sb_size, plane, get_hist_bin_idx);
}
#endif  // CONFIG_AV1_HIGHBITDEPTH
