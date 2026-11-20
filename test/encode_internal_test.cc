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

#include <csetjmp>
#include <cstdint>
#include <cstring>
#include <memory>

#include "gtest/gtest.h"

#include "config/aom_config.h"

#include "aom_mem/aom_mem.h"
#include "av1/common/blockd.h"
#include "av1/common/reconintra.h"
#include "av1/encoder/allintra_vis.h"
#include "av1/encoder/aq_cyclicrefresh.h"
#include "av1/encoder/block.h"
#include "av1/encoder/encodeframe.h"
#include "av1/encoder/encoder.h"
#include "av1/encoder/ratectrl.h"

namespace {

TEST(EncodeInternal, Buganizer558446054) {
  av1_init_intra_predictors();

  MACROBLOCKD xd = {};
  YV12_BUFFER_CONFIG cur_buf = {};
  xd.cur_buf = &cur_buf;
  MB_MODE_INFO mbmi = {};
  mbmi.bsize = BLOCK_8X8;
  mbmi.partition = PARTITION_NONE;
  mbmi.mode = D45_PRED;
  MB_MODE_INFO *mbmi_ptr = &mbmi;
  xd.mi = &mbmi_ptr;
  xd.bd = 8;
  xd.left_available = 1;
  xd.up_available = 1;
  xd.tile.mi_row_end = 100;
  xd.tile.mi_col_end = 100;
  // Set mb_to_bottom_edge and mb_to_right_edge such that
  // yd + txhpx < 0 and xr < 0:
  // yd + txhpx = (mb_to_bottom_edge >> 3) + hpx - y = -16 + 8 - 0 = -8 < 0
  // xr = (mb_to_right_edge >> 3) + wpx - x - txwpx = -5 + 8 - 0 - 4 = -1 < 0
  // xr + txwpx = 3 > 0 (so n_top_px = 3).
  xd.mb_to_bottom_edge = -16 * 8;
  xd.mb_to_right_edge = -5 * 8;

  uint8_t ref_buf[64 * 64];
  memset(ref_buf, 200, sizeof(ref_buf));
  uint8_t dst_buf[64 * 64] = { 0 };
  av1_predict_intra_block(&xd, BLOCK_64X64, /*enable_intra_edge_filter=*/0,
                          /*wpx=*/8, /*hpx=*/8, TX_4X4, D45_PRED,
                          /*angle_delta=*/0, /*use_palette=*/0,
                          FILTER_INTRA_MODES, ref_buf + 64 * 8 + 8, 64, dst_buf,
                          64, /*col_off=*/0, /*row_off=*/0, /*plane=*/0);
  // In Debug builds (-UNDEBUG), reverting clamp() triggers:
  //   Assertion `n_left_px >= 0' failed.
  // In Release builds (-DNDEBUG), reverting clamp() causes n_topright_px < 0
  // (-4 < 0), skipping top-right extension of above_row[3]=200 into
  // above_row[4..7] and leaving dst_buf[3] == 127 instead of 200.
  ASSERT_EQ(dst_buf[3], 200);
}

TEST(EncodeInternal, Buganizer558463892_558589747) {
  std::unique_ptr<AV1_COMP> cpi_test(new AV1_COMP());
  struct aom_internal_error_info error = {};
  if (setjmp(error.jmp)) FAIL();
  error.setjmp = 1;
  cpi_test->common.error = &error;
  cpi_test->frame_info.mi_rows = 16;
  cpi_test->frame_info.mi_cols = 16;
  av1_init_mb_wiener_var_buffer(cpi_test.get());
  ASSERT_NE(cpi_test->mb_weber_stats, nullptr);
  cpi_test->mb_weber_stats[0].satd = 12345;

  // Increase dimensions to 64x64 MI units: mb_weber_stats must be reallocated.
  cpi_test->frame_info.mi_rows = 64;
  cpi_test->frame_info.mi_cols = 64;
  av1_init_mb_wiener_var_buffer(cpi_test.get());
  EXPECT_EQ(cpi_test->mb_weber_stats[0].satd, 0);
  aom_free(cpi_test->mb_weber_stats);
}

TEST(EncodeInternal, Buganizer558417547) {
  std::unique_ptr<AV1_COMP> cpi_test(new AV1_COMP());
  SequenceHeader seq_params = {};
  seq_params.bit_depth = AOM_BITS_8;
  seq_params.sb_size = BLOCK_64X64;
  cpi_test->common.seq_params = &seq_params;
  cpi_test->common.mi_params.mi_rows = 16;
  cpi_test->common.mi_params.mi_cols = 16;
  cpi_test->common.quant_params.base_qindex = 128;
  cpi_test->common.delta_q_info.delta_q_res = 4;
  cpi_test->frame_info.mi_rows = 16;
  cpi_test->frame_info.mi_cols = 16;
  cpi_test->norm_wiener_variance = 100;
  struct aom_internal_error_info error = {};
  if (setjmp(error.jmp)) FAIL();
  error.setjmp = 1;
  cpi_test->common.error = &error;
  av1_init_mb_wiener_var_buffer(cpi_test.get());
  ASSERT_NE(cpi_test->mb_weber_stats, nullptr);

  // Set large SATD and distortion values exceeding INT32_MAX.
  for (int i = 0; i < 16 * 16; ++i) {
    cpi_test->mb_weber_stats[i].satd = 3000000000LL;
    cpi_test->mb_weber_stats[i].distortion = 3000000000LL;
    cpi_test->mb_weber_stats[i].rec_pix_max = 255;
  }

  // Test out-of-bounds / negative mi_row and mi_col without crashing or SIGFPE.
  int q_neg = av1_get_sbq_perceptual_ai(cpi_test.get(), BLOCK_64X64, -16, -16);
  EXPECT_GE(q_neg, 0);
  int q_oob = av1_get_sbq_perceptual_ai(cpi_test.get(), BLOCK_64X64, 100, 100);
  EXPECT_GE(q_oob, 0);

  aom_free(cpi_test->mb_weber_stats);
}

// Reproduces b/588096335: av1_cyclic_refresh_update_parameters() must disable
// cyclic refresh on non-reference frames configured via
// AV1E_SET_SVC_REF_FRAME_CONFIG or AOM_EFLAG_NO_UPD_* at temporal_layer_id 0.
TEST(EncodeInternal, CyclicRefreshDisabledOnNonReferenceFrame) {
  std::unique_ptr<AV1_PRIMARY> ppi(new AV1_PRIMARY());
  std::unique_ptr<AV1_COMP> cpi(new AV1_COMP());
  CYCLIC_REFRESH cr = {};
  SequenceHeader seq_params = {};
  cpi->ppi = ppi.get();
  cpi->cyclic_refresh = &cr;
  cpi->common.seq_params = &seq_params;
  cpi->common.width = 640;
  cpi->common.height = 480;
  cpi->common.current_frame.frame_type = INTER_FRAME;
  cpi->oxcf.rc_cfg.mode = AOM_CBR;
  cpi->oxcf.rc_cfg.worst_allowed_q = 200;
  cpi->oxcf.rc_cfg.best_allowed_q = 40;
  cpi->oxcf.q_cfg.aq_mode = CYCLIC_REFRESH_AQ;
  cpi->rc.best_quality = 40;
  cpi->rc.worst_quality = 200;
  cpi->ppi->p_rc.avg_frame_qindex[INTER_FRAME] = 120;
  cpi->svc.number_spatial_layers = 1;
  cpi->svc.prev_number_spatial_layers = 1;
  cpi->svc.number_temporal_layers = 1;
  cpi->svc.temporal_layer_id = 0;

  // Baseline stored reference inter frame: cyclic refresh should be enabled.
  av1_cyclic_refresh_update_parameters(cpi.get());
  EXPECT_EQ(cr.apply_cyclic_refresh, 1);

  // Manual reference frame config marking the frame as non-reference.
  cpi->ppi->rtc_ref.set_ref_frame_config = 1;
  cpi->ppi->rtc_ref.non_reference_frame = 1;
  av1_cyclic_refresh_update_parameters(cpi.get());
  EXPECT_EQ(cr.apply_cyclic_refresh, 0);

  // Manual reference frame config refreshing at least one buffer slot.
  cpi->ppi->rtc_ref.non_reference_frame = 0;
  av1_cyclic_refresh_update_parameters(cpi.get());
  EXPECT_EQ(cr.apply_cyclic_refresh, 1);

  // AOM_EFLAG_NO_UPD_* flags inhibiting all reference slot updates.
  cpi->ppi->rtc_ref.set_ref_frame_config = 0;
  cpi->ext_flags.refresh_frame.update_pending = 1;
  cpi->ext_flags.refresh_frame.last_frame = false;
  cpi->ext_flags.refresh_frame.golden_frame = false;
  cpi->ext_flags.refresh_frame.bwd_ref_frame = false;
  cpi->ext_flags.refresh_frame.alt2_ref_frame = false;
  cpi->ext_flags.refresh_frame.alt_ref_frame = false;
  av1_cyclic_refresh_update_parameters(cpi.get());
  EXPECT_EQ(cr.apply_cyclic_refresh, 0);

  // Refreshing LAST restores cyclic refresh.
  cpi->ext_flags.refresh_frame.last_frame = true;
  av1_cyclic_refresh_update_parameters(cpi.get());
  EXPECT_EQ(cr.apply_cyclic_refresh, 1);

  // When cyclic refresh is skipped on a non-reference frame, setup disables
  // segmentation without resetting cycle state or previous block counts, and
  // av1_accumulate_rtc_counters() does not accumulate on top of them.
  uint8_t enc_seg_map[4] = { 1, 2, 1, 2 };
  int8_t cr_map[4] = { -1, 0, 1, 0 };
  cpi->common.mi_params.mi_rows = 2;
  cpi->common.mi_params.mi_cols = 2;
  cpi->enc_seg.map = enc_seg_map;
  cpi->common.seg.enabled = 1;
  cr.map = cr_map;
  cr.sb_index = 7;
  cr.last_sb_index = 5;
  cr.counter_encode_maxq_scene_change = 11;
  cr.actual_num_seg1_blocks = 123;
  cr.actual_num_seg2_blocks = 45;
  cpi->ext_flags.refresh_frame.last_frame = false;
  av1_cyclic_refresh_update_parameters(cpi.get());
  ASSERT_EQ(cr.apply_cyclic_refresh, 0);
  av1_cyclic_refresh_setup(cpi.get());
  EXPECT_EQ(cpi->common.seg.enabled, 0);
  EXPECT_EQ(cr.sb_index, 7);
  EXPECT_EQ(cr.last_sb_index, 5);
  EXPECT_EQ(cr.counter_encode_maxq_scene_change, 11);
  EXPECT_EQ(cr.actual_num_seg1_blocks, 123);
  EXPECT_EQ(cr.actual_num_seg2_blocks, 45);
  const int8_t expected_cr_map[4] = { -1, 0, 1, 0 };
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(enc_seg_map[i], 0);
    EXPECT_EQ(cr_map[i], expected_cr_map[i]);
  }

  std::unique_ptr<MACROBLOCK> mb(new MACROBLOCK());
  mb->actual_num_seg1_blocks = 16;
  mb->actual_num_seg2_blocks = 8;
  av1_accumulate_rtc_counters(cpi.get(), mb.get());
  EXPECT_EQ(cr.actual_num_seg1_blocks, 123);
  EXPECT_EQ(cr.actual_num_seg2_blocks, 45);

  cr.apply_cyclic_refresh = 1;
  av1_accumulate_rtc_counters(cpi.get(), mb.get());
  EXPECT_EQ(cr.actual_num_seg1_blocks, 139);
  EXPECT_EQ(cr.actual_num_seg2_blocks, 53);

  // When cm->seg.enabled remains set (e.g. active_map or ROI) while cyclic
  // refresh is disabled (apply_cyclic_refresh == 0), rate-correction factor
  // updates must ignore preserved block counts and skip adjusting cyclic
  // refresh parameters.
  seq_params.bit_depth = AOM_BITS_8;
  cpi->oxcf.frm_dim_cfg.width = 640;
  cpi->oxcf.frm_dim_cfg.height = 480;
  cpi->common.quant_params.base_qindex = 120;
  cpi->common.mi_params.MBs = 100;
  cpi->rc.this_frame_target = 10000;
  const int est_bits = av1_estimate_bits_at_q(cpi.get(), 120, 1.0);
  ASSERT_GT(est_bits, 0);
  cpi->rc.projected_frame_size = est_bits * 2;
  cpi->common.seg.enabled = 0;
  cpi->ppi->p_rc.rate_correction_factors[INTER_NORMAL] = 1.0;
  av1_rc_update_rate_correction_factors(cpi.get(), 0, 640, 480);
  const double expected_rcf =
      cpi->ppi->p_rc.rate_correction_factors[INTER_NORMAL];
  ASSERT_GT(expected_rcf, 1.0);

  cpi->common.seg.enabled = 1;
  cr.apply_cyclic_refresh = 0;
  cr.actual_num_seg1_blocks = 800;
  cr.actual_num_seg2_blocks = 200;
  cr.qindex_delta[1] = -40;
  cr.qindex_delta[2] = -60;
  cr.percent_refresh_adjustment = 0;
  cr.rate_ratio_qdelta_adjustment = 0.1;
  cpi->ppi->p_rc.rate_correction_factors[INTER_NORMAL] = 1.0;
  av1_rc_update_rate_correction_factors(cpi.get(), 0, 640, 480);
  EXPECT_DOUBLE_EQ(cpi->ppi->p_rc.rate_correction_factors[INTER_NORMAL],
                   expected_rcf);
  EXPECT_EQ(cr.percent_refresh_adjustment, 0);
  EXPECT_DOUBLE_EQ(cr.rate_ratio_qdelta_adjustment, 0.1);

  // On a resolution change at temporal_layer_id == 0 (including on a droppable
  // frame), cyclic_refresh_reset_resize() must also clear actual_num_seg{1,2}.
  std::unique_ptr<RefCntBuffer> prev_frame(new RefCntBuffer());
  prev_frame->width = 1280;
  prev_frame->height = 720;
  cpi->common.prev_frame = prev_frame.get();
  av1_cyclic_refresh_setup(cpi.get());
  EXPECT_EQ(cr.actual_num_seg1_blocks, 0);
  EXPECT_EQ(cr.actual_num_seg2_blocks, 0);
  EXPECT_EQ(cr.sb_index, 0);
  EXPECT_EQ(cr.last_sb_index, 0);
  EXPECT_EQ(cr.counter_encode_maxq_scene_change, 0);
  cpi->common.prev_frame = nullptr;
}

}  // namespace
