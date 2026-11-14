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
#include <immintrin.h>
#include <stddef.h>

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include "av1/common/entropymode.h"
#include "av1/encoder/encodeframe_utils.h"

static inline void avg_cdf_span_avx2(aom_cdf_prob *restrict dst,
                                     const aom_cdf_prob *restrict src,
                                     int count) {
  int i = 0;
  for (; i + 16 <= count; i += 16) {
    const __m256i va = _mm256_loadu_si256((const __m256i *)(dst + i));
    const __m256i vb = _mm256_loadu_si256((const __m256i *)(src + i));
    const __m256i vsum = _mm256_add_epi16(va, vb);
    const __m256i vhalf = _mm256_srli_epi16(vsum, 1);
    const __m256i vout = _mm256_avg_epu16(va, vhalf);
    _mm256_storeu_si256((__m256i *)(dst + i), vout);
  }
  if (i + 8 <= count) {
    const __m128i va = _mm_loadu_si128((const __m128i *)(dst + i));
    const __m128i vb = _mm_loadu_si128((const __m128i *)(src + i));
    const __m128i vsum = _mm_add_epi16(va, vb);
    const __m128i vhalf = _mm_srli_epi16(vsum, 1);
    const __m128i vout = _mm_avg_epu16(va, vhalf);
    _mm_storeu_si128((__m128i *)(dst + i), vout);
    i += 8;
  }
  for (; i < count; ++i) {
    const uint16_t a = dst[i];
    const uint16_t b = src[i];
    dst[i] = (aom_cdf_prob)((a + ((uint16_t)(a + b) >> 1) + 1) >> 1);
  }
}

static inline void avg_cdf_contiguous_avx2(FRAME_CONTEXT *restrict ctx_left,
                                           const FRAME_CONTEXT *restrict ctx_tr,
                                           int is_intra_only,
                                           int include_intrabc) {
  uint32_t spans[20];
  int n = 0;
#define ADD_SPAN_BYTES(start_fld, end_fld)                                     \
  do {                                                                         \
    assert(n < (int)(sizeof(spans) / sizeof(spans[0])));                       \
    spans[n++] =                                                               \
        ((uint32_t)((offsetof(FRAME_CONTEXT, end_fld) -                        \
                     offsetof(FRAME_CONTEXT, start_fld)) /                     \
                    sizeof(aom_cdf_prob))                                      \
         << 16) |                                                              \
        (uint32_t)(offsetof(FRAME_CONTEXT, start_fld) / sizeof(aom_cdf_prob)); \
  } while (0)
#define ADD_SPAN_ELEMS(start_fld, num_elems)                                   \
  do {                                                                         \
    assert(n < (int)(sizeof(spans) / sizeof(spans[0])));                       \
    spans[n++] =                                                               \
        ((uint32_t)(num_elems) << 16) |                                        \
        (uint32_t)(offsetof(FRAME_CONTEXT, start_fld) / sizeof(aom_cdf_prob)); \
  } while (0)

  ADD_SPAN_BYTES(txb_skip_cdf, newmv_cdf);
  if (!is_intra_only) {
    ADD_SPAN_BYTES(newmv_cdf, palette_y_size_cdf);
  }
  ADD_SPAN_BYTES(palette_y_size_cdf, palette_y_color_index_cdf);
  ADD_SPAN_BYTES(palette_y_mode_cdf, comp_inter_cdf);
  if (!is_intra_only) {
    ADD_SPAN_BYTES(comp_inter_cdf, txfm_partition_cdf);
    ADD_SPAN_BYTES(compound_index_cdf, skip_txfm_cdfs);
  }
  if (include_intrabc) {
    ADD_SPAN_ELEMS(txfm_partition_cdf,
                   sizeof(ctx_left->txfm_partition_cdf) / sizeof(aom_cdf_prob));
  }
  ADD_SPAN_ELEMS(skip_txfm_cdfs,
                 sizeof(ctx_left->skip_txfm_cdfs) / sizeof(aom_cdf_prob));
  if (!is_intra_only) {
    ADD_SPAN_BYTES(intra_inter_cdf, ndvc);
  }
  if (include_intrabc) {
    ADD_SPAN_BYTES(ndvc, seg);
  }
  ADD_SPAN_BYTES(seg, uv_mode_cdf);
  ADD_SPAN_ELEMS(uv_mode_cdf[1],
                 sizeof(ctx_left->uv_mode_cdf[1]) / sizeof(aom_cdf_prob));
  ADD_SPAN_ELEMS(partition_cdf[4], 12 * CDF_SIZE(10));
  if (!is_intra_only) {
    ADD_SPAN_ELEMS(
        switchable_interp_cdf,
        sizeof(ctx_left->switchable_interp_cdf) / sizeof(aom_cdf_prob));
  }
  ADD_SPAN_BYTES(kf_y_cdf, tx_size_cdf);
  ADD_SPAN_BYTES(tx_size_cdf[1], intra_ext_tx_cdf);
  ADD_SPAN_ELEMS(cfl_sign_cdf, (sizeof(ctx_left->cfl_sign_cdf) +
                                sizeof(ctx_left->cfl_alpha_cdf)) /
                                   sizeof(aom_cdf_prob));
#undef ADD_SPAN_ELEMS
#undef ADD_SPAN_BYTES

  aom_cdf_prob *const base_l = (aom_cdf_prob *)ctx_left;
  const aom_cdf_prob *const base_r = (const aom_cdf_prob *)ctx_tr;
  for (int s = 0; s < n; ++s) {
    const int off = (int)(spans[s] & 0xffffu);
    const int count = (int)(spans[s] >> 16);
    avg_cdf_span_avx2(base_l + off, base_r + off, count);
  }
}

void av1_avg_cdf_symbols_frame_avx2(FRAME_CONTEXT *ctx_left,
                                    FRAME_CONTEXT *ctx_tr, int wt_left,
                                    int wt_tr, int is_intra_only,
                                    int allow_intrabc) {
  assert(ctx_left != ctx_tr);
  static_assert(sizeof(FRAME_CONTEXT) / sizeof(aom_cdf_prob) <= 0xffff, "");
  static_assert(
      offsetof(FRAME_CONTEXT, newmv_cdf) -
              offsetof(FRAME_CONTEXT, txb_skip_cdf) ==
          sizeof(ctx_left->txb_skip_cdf) + sizeof(ctx_left->eob_extra_cdf) +
              sizeof(ctx_left->dc_sign_cdf) + sizeof(ctx_left->eob_flag_cdf16) +
              sizeof(ctx_left->eob_flag_cdf32) +
              sizeof(ctx_left->eob_flag_cdf64) +
              sizeof(ctx_left->eob_flag_cdf128) +
              sizeof(ctx_left->eob_flag_cdf256) +
              sizeof(ctx_left->eob_flag_cdf512) +
              sizeof(ctx_left->eob_flag_cdf1024) +
              sizeof(ctx_left->coeff_base_eob_cdf) +
              sizeof(ctx_left->coeff_base_cdf) + sizeof(ctx_left->coeff_br_cdf),
      "");
  static_assert(
      offsetof(FRAME_CONTEXT, palette_y_size_cdf) -
              offsetof(FRAME_CONTEXT, newmv_cdf) ==
          sizeof(ctx_left->newmv_cdf) + sizeof(ctx_left->zeromv_cdf) +
              sizeof(ctx_left->refmv_cdf) + sizeof(ctx_left->drl_cdf) +
              sizeof(ctx_left->inter_compound_mode_cdf) +
              sizeof(ctx_left->compound_type_cdf) +
              sizeof(ctx_left->wedge_idx_cdf) +
              sizeof(ctx_left->interintra_cdf) +
              sizeof(ctx_left->wedge_interintra_cdf) +
              sizeof(ctx_left->interintra_mode_cdf) +
              sizeof(ctx_left->motion_mode_cdf) + sizeof(ctx_left->obmc_cdf),
      "");
  static_assert(offsetof(FRAME_CONTEXT, palette_y_color_index_cdf) -
                        offsetof(FRAME_CONTEXT, palette_y_size_cdf) ==
                    sizeof(ctx_left->palette_y_size_cdf) +
                        sizeof(ctx_left->palette_uv_size_cdf),
                "");
  static_assert(offsetof(FRAME_CONTEXT, comp_inter_cdf) -
                        offsetof(FRAME_CONTEXT, palette_y_mode_cdf) ==
                    sizeof(ctx_left->palette_y_mode_cdf) +
                        sizeof(ctx_left->palette_uv_mode_cdf),
                "");
  static_assert(offsetof(FRAME_CONTEXT, txfm_partition_cdf) -
                        offsetof(FRAME_CONTEXT, comp_inter_cdf) ==
                    sizeof(ctx_left->comp_inter_cdf) +
                        sizeof(ctx_left->single_ref_cdf) +
                        sizeof(ctx_left->comp_ref_type_cdf) +
                        sizeof(ctx_left->uni_comp_ref_cdf) +
                        sizeof(ctx_left->comp_ref_cdf) +
                        sizeof(ctx_left->comp_bwdref_cdf),
                "");
  static_assert(offsetof(FRAME_CONTEXT, compound_index_cdf) -
                        offsetof(FRAME_CONTEXT, txfm_partition_cdf) ==
                    sizeof(ctx_left->txfm_partition_cdf),
                "");
  static_assert(offsetof(FRAME_CONTEXT, skip_txfm_cdfs) -
                        offsetof(FRAME_CONTEXT, compound_index_cdf) ==
                    sizeof(ctx_left->compound_index_cdf) +
                        sizeof(ctx_left->comp_group_idx_cdf) +
                        sizeof(ctx_left->skip_mode_cdfs),
                "");
  static_assert(offsetof(FRAME_CONTEXT, ndvc) -
                        offsetof(FRAME_CONTEXT, intra_inter_cdf) ==
                    sizeof(ctx_left->intra_inter_cdf) + sizeof(ctx_left->nmvc),
                "");
  static_assert(offsetof(FRAME_CONTEXT, seg) - offsetof(FRAME_CONTEXT, ndvc) ==
                    sizeof(ctx_left->ndvc) + sizeof(ctx_left->intrabc_cdf),
                "");
  static_assert(
      offsetof(FRAME_CONTEXT, uv_mode_cdf) - offsetof(FRAME_CONTEXT, seg) ==
          sizeof(ctx_left->seg.pred_cdf) +
              sizeof(ctx_left->seg.spatial_pred_seg_cdf) +
              sizeof(ctx_left->filter_intra_cdfs) +
              sizeof(ctx_left->filter_intra_mode_cdf) +
              sizeof(ctx_left->switchable_restore_cdf) +
              sizeof(ctx_left->wiener_restore_cdf) +
              sizeof(ctx_left->sgrproj_restore_cdf) +
              sizeof(ctx_left->y_mode_cdf),
      "");
  static_assert(
      offsetof(FRAME_CONTEXT, tx_size_cdf) -
              offsetof(FRAME_CONTEXT, kf_y_cdf) ==
          sizeof(ctx_left->kf_y_cdf) + sizeof(ctx_left->angle_delta_cdf),
      "");
  static_assert(
      offsetof(FRAME_CONTEXT, intra_ext_tx_cdf) -
              offsetof(FRAME_CONTEXT, tx_size_cdf[1]) ==
          sizeof(ctx_left->tx_size_cdf) - sizeof(ctx_left->tx_size_cdf[0]) +
              sizeof(ctx_left->delta_q_cdf) + sizeof(ctx_left->delta_lf_cdf) +
              sizeof(ctx_left->delta_lf_multi_cdf),
      "");
  static_assert(offsetof(FRAME_CONTEXT, cfl_alpha_cdf) -
                        offsetof(FRAME_CONTEXT, cfl_sign_cdf) ==
                    sizeof(ctx_left->cfl_sign_cdf),
                "");
  static_assert(sizeof(nmv_context) ==
                    sizeof(ctx_left->nmvc.joints_cdf) +
                        2 * (sizeof(ctx_left->nmvc.comps[0].classes_cdf) +
                             sizeof(ctx_left->nmvc.comps[0].class0_fp_cdf) +
                             sizeof(ctx_left->nmvc.comps[0].fp_cdf) +
                             sizeof(ctx_left->nmvc.comps[0].sign_cdf) +
                             sizeof(ctx_left->nmvc.comps[0].class0_hp_cdf) +
                             sizeof(ctx_left->nmvc.comps[0].hp_cdf) +
                             sizeof(ctx_left->nmvc.comps[0].class0_cdf) +
                             sizeof(ctx_left->nmvc.comps[0].bits_cdf)),
                "");

  if (UNLIKELY(wt_left != 3 || wt_tr != 1)) {
    av1_avg_cdf_symbols_frame_c(ctx_left, ctx_tr, wt_left, wt_tr, is_intra_only,
                                allow_intrabc);
    return;
  }

  const int include_intrabc = !is_intra_only || allow_intrabc;
  avg_cdf_contiguous_avx2(ctx_left, ctx_tr, is_intra_only, include_intrabc);
  av1_avg_cdf_strided_tables(ctx_left, ctx_tr, include_intrabc);
}
