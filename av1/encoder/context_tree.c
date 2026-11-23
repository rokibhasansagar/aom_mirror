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

#include "av1/encoder/context_tree.h"

#include <assert.h>
#include <stddef.h>
#include <string.h>

#include "aom_dsp/aom_dsp_common.h"
#include "aom_ports/bitops.h"
#include "aom_ports/sanitizer.h"
#include "av1/encoder/encoder.h"
#include "av1/encoder/rd.h"

static inline int pmc_size_idx(int num_blk) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctz(num_blk);
#else
  return get_msb(num_blk);
#endif
}

static inline PICK_MODE_CONTEXT *pmc_get_next_free(const void *ctx) {
  PICK_MODE_CONTEXT *next;
  memcpy(&next, ctx, sizeof(next));
  return next;
}

static inline void pmc_set_next_free(void *ctx, PICK_MODE_CONTEXT *next) {
  memcpy(ctx, &next, sizeof(next));
}

static inline void zero_tx_type_map(uint8_t *p, int num_blk) {
  memset(p, 0, num_blk);
}

static inline void zero_pmc_fast(PICK_MODE_CONTEXT *ctx) {
  memset(ctx, 0, offsetof(PICK_MODE_CONTEXT, color_index_map));
#if CONFIG_AV1_TEMPORAL_DENOISING
  memset(&ctx->newmv_sse, 0,
         sizeof(*ctx) - offsetof(PICK_MODE_CONTEXT, newmv_sse));
#endif
}

void av1_copy_tree_context(PICK_MODE_CONTEXT *dst_ctx,
                           PICK_MODE_CONTEXT *src_ctx) {
  dst_ctx->mic = src_ctx->mic;
  dst_ctx->mbmi_ext_best = src_ctx->mbmi_ext_best;

  dst_ctx->num_4x4_blk = src_ctx->num_4x4_blk;
  dst_ctx->skippable = src_ctx->skippable;
#if CONFIG_INTERNAL_STATS
  dst_ctx->best_mode_index = src_ctx->best_mode_index;
#endif  // CONFIG_INTERNAL_STATS

  av1_copy_tx_type_map(dst_ctx->tx_type_map, src_ctx->tx_type_map,
                       src_ctx->num_4x4_blk);

  dst_ctx->rd_stats = src_ctx->rd_stats;
  dst_ctx->rd_mode_is_ready = src_ctx->rd_mode_is_ready;
}

bool av1_alloc_shared_coeff_buffer(const SequenceHeader *const seq_params,
                                   PC_TREE_SHARED_BUFFERS *shared_bufs) {
  memset(shared_bufs, 0, sizeof(*shared_bufs));
  const int num_planes = seq_params->monochrome ? 1 : MAX_MB_PLANE;
  const int max_sb_square_y = 1 << num_pels_log2_lookup[seq_params->sb_size];
  const int max_sb_square_uv = max_sb_square_y >> (seq_params->subsampling_x +
                                                   seq_params->subsampling_y);
  static_assert(sizeof(PmcPoolHeader) % 32 == 0,
                "PmcPoolHeader must be 32-byte aligned");
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif
  for (int i = 0; i < num_planes; i++) {
    const int max_num_pix =
        (i == AOM_PLANE_Y) ? max_sb_square_y : max_sb_square_uv;
    const size_t extra = (i == AOM_PLANE_Y) ? sizeof(PmcPoolHeader) : 0;
    uint8_t *const raw =
        (uint8_t *)aom_memalign(32, extra + max_num_pix * sizeof(tran_low_t));
    if (raw == NULL) {
      av1_free_shared_coeff_buffer(shared_bufs);
      return false;
    }
    if (i == AOM_PLANE_Y) {
      memset(raw, 0, sizeof(PmcPoolHeader));
      PmcPoolHeader *const pool = (PmcPoolHeader *)raw;
      pool->ss_x = seq_params->subsampling_x;
      pool->ss_y = seq_params->subsampling_y;
      pool->sb_size = (uint8_t)seq_params->sb_size;
      pool->num_planes = (uint8_t)num_planes;
#if defined(AOM_ADDRESS_SANITIZER)
      // ASan uses per-PMC heap allocations for redzone checks.
      const bool use_pmc_slab = false;
#else
      const bool use_pmc_slab = true;
#endif
      if (use_pmc_slab && pool->ss_x == 1 && pool->ss_y == 1) {
        pool->slab_cap = (seq_params->sb_size == BLOCK_128X128) ? (512u << 10)
                                                                : (320u << 10);
      }
      shared_bufs->coeff_buf[0] = (tran_low_t *)(raw + sizeof(PmcPoolHeader));
    } else {
      shared_bufs->coeff_buf[i] = (tran_low_t *)raw;
    }
    shared_bufs->dqcoeff_buf[i] =
        (tran_low_t *)aom_memalign(32, max_num_pix * sizeof(tran_low_t));
    if (shared_bufs->dqcoeff_buf[i] == NULL) {
      av1_free_shared_coeff_buffer(shared_bufs);
      return false;
    }
  }
  return true;
}

void av1_setup_shared_coeff_buffer(const SequenceHeader *const seq_params,
                                   PC_TREE_SHARED_BUFFERS *shared_bufs,
                                   struct aom_internal_error_info *error) {
  av1_free_shared_coeff_buffer(shared_bufs);
  if (!av1_alloc_shared_coeff_buffer(seq_params, shared_bufs)) {
    aom_internal_error(error, AOM_CODEC_MEM_ERROR,
                       "Failed to allocate shared coeff buffer");
  }
}

// Keep cold freelist flush out of av1_alloc_pmc().
static AOM_NOINLINE void flush_pmc_free_list(PmcPoolHeader *pool) {
  uint8_t *const slab_base = pool->slab_base;
  const size_t slab_cap = pool->slab_cap;
  for (int pal = 0; pal < 2; ++pal) {
    for (int idx = 0; idx < 11; ++idx) {
      PICK_MODE_CONTEXT *cur = pool->pmc_free[pal][idx];
      while (cur != NULL) {
        PICK_MODE_CONTEXT *next = pmc_get_next_free(cur);
        if (slab_base == NULL || (uintptr_t)cur < (uintptr_t)slab_base ||
            (uintptr_t)cur - (uintptr_t)slab_base >= slab_cap) {
          aom_free(cur);
        }
        cur = next;
      }
      pool->pmc_free[pal][idx] = NULL;
    }
  }
}

void av1_free_shared_coeff_buffer(PC_TREE_SHARED_BUFFERS *shared_bufs) {
  if (shared_bufs->coeff_buf[0] != NULL) {
    PmcPoolHeader *pool = (PmcPoolHeader *)shared_bufs->coeff_buf[0] - 1;
    uint8_t *const slab_base = pool->slab_base;
    flush_pmc_free_list(pool);
    aom_free(slab_base);
    aom_free(pool);
    shared_bufs->coeff_buf[0] = NULL;
  }
  aom_free(shared_bufs->dqcoeff_buf[0]);
  shared_bufs->dqcoeff_buf[0] = NULL;
  for (int i = 1; i < 3; i++) {
    aom_free(shared_bufs->coeff_buf[i]);
    aom_free(shared_bufs->dqcoeff_buf[i]);
    shared_bufs->coeff_buf[i] = NULL;
    shared_bufs->dqcoeff_buf[i] = NULL;
  }
}

static inline void free_pmc_inline(PICK_MODE_CONTEXT *ctx) {
  PmcPoolHeader *pool = (PmcPoolHeader *)ctx->coeff[0] - 1;
  if (UNLIKELY((pool->ss_x != 1 || pool->ss_y != 1) &&
               pool->slab_base != NULL) &&
      (uintptr_t)ctx >= (uintptr_t)pool->slab_base &&
      (uintptr_t)ctx - (uintptr_t)pool->slab_base < pool->slab_cap) {
    return;
  }
  const int use_pal = (ctx->color_index_map[0] != NULL);
  const int idx = pmc_size_idx(ctx->num_4x4_blk);
  pmc_set_next_free(ctx, pool->pmc_free[use_pal][idx]);
  pool->pmc_free[use_pal][idx] = ctx;
}

// Keep cold PMC slab/heap allocation out of av1_alloc_pmc() freelist pop.
AOM_NOINLINE static PICK_MODE_CONTEXT *av1_alloc_pmc_slow_impl(
    int num_pix, int num_blk, bool use_palette,
    PC_TREE_SHARED_BUFFERS *shared_bufs, bool allow_slab) {
  assert(num_pix > 0 && num_blk > 0 && shared_bufs != NULL);
  // Size plane arrays by shared_bufs capacity rather than per-frame
  // av1_num_planes(cm), because monochrome can dynamically toggle 0 -> 1 -> 0
  // across frames while reusing pooled PICK_MODE_CONTEXT nodes.
  const int num_planes = (shared_bufs->coeff_buf[1] != NULL) ? MAX_MB_PLANE : 1;
  const size_t ctx_sz = (sizeof(PICK_MODE_CONTEXT) + 31) & ~(size_t)31;
  const size_t eob_sz = (num_blk * sizeof(uint16_t) + 31) & ~(size_t)31;
  const size_t txb_ctx_sz =
      (num_blk * sizeof(ENTROPY_CONTEXT) + 31) & ~(size_t)31;
  const size_t pal_sz =
      use_palette ? ((num_pix * sizeof(uint8_t) + 31) & ~(size_t)31) : 0;
  const size_t tx_type_sz = num_blk * sizeof(uint8_t);
  // Each context keeps its own quantized coefficients so the OUTPUT_ENABLED
  // encode can reuse the ones its last dry run left (see mark_output_reuse()).
  // Sub-8px dimensions clamp chroma to >= 4px (4x16/16x4 -> 4x8/8x4 in 4:2:0,
  // 4x8 -> 4x8 in 4:2:2), so blocks <= 64 px lose at most one shift.
  PmcPoolHeader *const pool = (PmcPoolHeader *)shared_bufs->coeff_buf[0] - 1;
  const size_t qcoeff_y_sz =
      ((size_t)num_pix * sizeof(tran_low_t) + 31) & ~(size_t)31;
  const int uv_shift = (num_pix <= 64) ? AOMMAX(pool->ss_x + pool->ss_y - 1, 0)
                                       : (pool->ss_x + pool->ss_y);
  const int uv_pix = AOMMAX(num_pix >> uv_shift, 16);
  const size_t qcoeff_uv_sz =
      ((size_t)uv_pix * sizeof(tran_low_t) + 31) & ~(size_t)31;
  const size_t qcoeff_total_sz =
      (num_planes > 1) ? (qcoeff_y_sz + 2 * qcoeff_uv_sz) : qcoeff_y_sz;

  const size_t total_sz = ctx_sz + (size_t)num_planes * (eob_sz + txb_ctx_sz) +
                          qcoeff_total_sz + 2 * pal_sz + tx_type_sz;
  uint8_t *raw = NULL;
  if (allow_slab && pool->slab_cap > 0 && pool->ss_x == 1 && pool->ss_y == 1) {
    if (UNLIKELY(pool->slab_base == NULL)) {
      pool->slab_base = (uint8_t *)aom_memalign(32, pool->slab_cap);
      if (pool->slab_base == NULL) {
        pool->slab_cap = 0;
      }
    }
    if (LIKELY(pool->slab_base != NULL)) {
      const size_t aligned_sz = (total_sz + 31) & ~(size_t)31;
      if (LIKELY(pool->slab_cap - pool->slab_used >= aligned_sz)) {
        raw = pool->slab_base + pool->slab_used;
        pool->slab_used += aligned_sz;
      }
    }
  }
  if (!raw) {
    raw = (uint8_t *)aom_memalign(32, total_sz);
  }
  if (!raw) {
    return NULL;
  }

  PICK_MODE_CONTEXT *ctx = (PICK_MODE_CONTEXT *)raw;
  memset(ctx, 0, sizeof(*ctx));
  ctx->num_4x4_blk = num_blk;

  uint8_t *ptr = raw + ctx_sz;
  for (int i = 0; i < num_planes; ++i) {
    const size_t qcoeff_sz = (i == AOM_PLANE_Y) ? qcoeff_y_sz : qcoeff_uv_sz;
    ctx->coeff[i] = shared_bufs->coeff_buf[i];
    ctx->qcoeff[i] = (tran_low_t *)ptr;
    assert(((uintptr_t)ctx->qcoeff[i] & 31) == 0);
    ptr += qcoeff_sz;
    ctx->dqcoeff[i] = shared_bufs->dqcoeff_buf[i];
    ctx->eobs[i] = (uint16_t *)ptr;
    ptr += eob_sz;
    ctx->txb_entropy_ctx[i] = ptr;
    ptr += txb_ctx_sz;
  }

  if (use_palette) {
    ctx->color_index_map[0] = ptr;
    ptr += pal_sz;
    ctx->color_index_map[1] = ptr;
    ptr += pal_sz;
  }

  ctx->tx_type_map = ptr;
  zero_tx_type_map(ctx->tx_type_map, num_blk);
  av1_invalid_rd_stats(&ctx->rd_stats);
  return ctx;
}

PICK_MODE_CONTEXT *av1_alloc_pmc(const struct AV1_COMP *const cpi,
                                 BLOCK_SIZE bsize,
                                 PC_TREE_SHARED_BUFFERS *shared_bufs) {
  const AV1_COMMON *const cm = &cpi->common;
  const int num_pix = block_size_wide[bsize] * block_size_high[bsize];
  const int num_blk = num_pix / 16;
  const bool use_palette = (num_pix <= MAX_PALETTE_SQUARE) &&
                           cm->features.allow_screen_content_tools;
  PmcPoolHeader *const pool = (PmcPoolHeader *)shared_bufs->coeff_buf[0] - 1;
  if (UNLIKELY(pool->ss_x != cm->seq_params->subsampling_x ||
               pool->ss_y != cm->seq_params->subsampling_y)) {
    flush_pmc_free_list(pool);
    pool->ss_x = cm->seq_params->subsampling_x;
    pool->ss_y = cm->seq_params->subsampling_y;
  }
  const int idx = pmc_size_idx(num_blk);
  PICK_MODE_CONTEXT *ctx = pool->pmc_free[use_palette][idx];
  if (LIKELY(ctx != NULL)) {
    pool->pmc_free[use_palette][idx] = pmc_get_next_free(ctx);
    zero_pmc_fast(ctx);
    ctx->skippable = 0;
#if CONFIG_INTERNAL_STATS
    ctx->best_mode_index = 0;
#endif
    ctx->rd_mode_is_ready = 0;
    zero_tx_type_map(ctx->tx_type_map, num_blk);
    av1_invalid_rd_stats(&ctx->rd_stats);
    return ctx;
  }
  return av1_alloc_pmc_slow_impl(num_pix, num_blk, use_palette, shared_bufs,
                                 true);
}

PICK_MODE_CONTEXT *av1_alloc_pmc_unpooled(const struct AV1_COMP *const cpi,
                                          BLOCK_SIZE bsize,
                                          PC_TREE_SHARED_BUFFERS *shared_bufs) {
  const AV1_COMMON *const cm = &cpi->common;
  const int num_pix = block_size_wide[bsize] * block_size_high[bsize];
  const int num_blk = num_pix / 16;
  const bool use_palette = (num_pix <= MAX_PALETTE_SQUARE) &&
                           cm->features.allow_screen_content_tools;
  return av1_alloc_pmc_slow_impl(num_pix, num_blk, use_palette, shared_bufs,
                                 false);
}

void av1_reset_pmc(PICK_MODE_CONTEXT *ctx) {
  zero_tx_type_map(ctx->tx_type_map, ctx->num_4x4_blk);
  av1_invalid_rd_stats(&ctx->rd_stats);
}

void av1_free_pmc(PICK_MODE_CONTEXT *ctx, int num_planes) {
  (void)num_planes;
  if (ctx == NULL) return;
  aom_free(ctx);
}

PC_TREE *av1_alloc_pc_tree_node(BLOCK_SIZE bsize) {
  PC_TREE *pc_tree = aom_calloc(1, sizeof(*pc_tree));
  if (pc_tree == NULL) return NULL;

  pc_tree->partitioning = PARTITION_NONE;
  pc_tree->block_size = bsize;

  return pc_tree;
}

#define FREE_PMC_NODE(CTX)  \
  do {                      \
    if (CTX != NULL) {      \
      free_pmc_inline(CTX); \
      CTX = NULL;           \
    }                       \
  } while (0)

void av1_free_pc_tree_recursive(PC_TREE *pc_tree, int num_planes, int keep_best,
                                int keep_none,
                                PARTITION_SEARCH_TYPE partition_search_type) {
  (void)num_planes;
  if (pc_tree == NULL) return;

  const BLOCK_SIZE bsize = pc_tree->block_size;
  if (LIKELY(!keep_best && !keep_none)) {
    if (pc_tree->none != NULL) free_pmc_inline(pc_tree->none);
    if (bsize != BLOCK_4X4) {
      for (int i = 0; i < 2; ++i) {
        if (pc_tree->horizontal[i] != NULL)
          free_pmc_inline(pc_tree->horizontal[i]);
        if (pc_tree->vertical[i] != NULL) free_pmc_inline(pc_tree->vertical[i]);
      }
#if !CONFIG_REALTIME_ONLY
      if (bsize > BLOCK_8X8 && partition_search_type != VAR_BASED_PARTITION) {
        if (pc_tree->horizontala[0] != NULL) {
          for (int i = 0; i < 3; ++i)
            if (pc_tree->horizontala[i] != NULL)
              free_pmc_inline(pc_tree->horizontala[i]);
        }
        if (pc_tree->horizontalb[0] != NULL) {
          for (int i = 0; i < 3; ++i)
            if (pc_tree->horizontalb[i] != NULL)
              free_pmc_inline(pc_tree->horizontalb[i]);
        }
        if (pc_tree->verticala[0] != NULL) {
          for (int i = 0; i < 3; ++i)
            if (pc_tree->verticala[i] != NULL)
              free_pmc_inline(pc_tree->verticala[i]);
        }
        if (pc_tree->verticalb[0] != NULL) {
          for (int i = 0; i < 3; ++i)
            if (pc_tree->verticalb[i] != NULL)
              free_pmc_inline(pc_tree->verticalb[i]);
        }
        if (pc_tree->horizontal4[0] != NULL) {
          for (int i = 0; i < 4; ++i)
            if (pc_tree->horizontal4[i] != NULL)
              free_pmc_inline(pc_tree->horizontal4[i]);
        }
        if (pc_tree->vertical4[0] != NULL) {
          for (int i = 0; i < 4; ++i)
            if (pc_tree->vertical4[i] != NULL)
              free_pmc_inline(pc_tree->vertical4[i]);
        }
      }
#endif
      for (int i = 0; i < 4; ++i) {
        if (pc_tree->split[i] != NULL) {
          av1_free_pc_tree_recursive(pc_tree->split[i], 0, 0, 0,
                                     partition_search_type);
        }
      }
    }
    if (!pc_tree->is_embedded) {
      aom_free(pc_tree);
    } else {
      av1_init_pc_tree_root(pc_tree, bsize);
    }
    return;
  }

  if (bsize == BLOCK_4X4) {
    if (!keep_none &&
        (!keep_best || (pc_tree->partitioning != PARTITION_NONE))) {
      FREE_PMC_NODE(pc_tree->none);
    }
    return;
  }

  const PARTITION_TYPE partition = pc_tree->partitioning;
  if (!keep_none && (!keep_best || (partition != PARTITION_NONE)))
    FREE_PMC_NODE(pc_tree->none);

  for (int i = 0; i < 2; ++i) {
    if (!keep_best || (partition != PARTITION_HORZ))
      FREE_PMC_NODE(pc_tree->horizontal[i]);
    if (!keep_best || (partition != PARTITION_VERT))
      FREE_PMC_NODE(pc_tree->vertical[i]);
  }
#if !CONFIG_REALTIME_ONLY
  if (bsize > BLOCK_8X8) {
    if (pc_tree->horizontala[0] != NULL &&
        (!keep_best || (partition != PARTITION_HORZ_A))) {
      for (int i = 0; i < 3; ++i) FREE_PMC_NODE(pc_tree->horizontala[i]);
    }
    if (pc_tree->horizontalb[0] != NULL &&
        (!keep_best || (partition != PARTITION_HORZ_B))) {
      for (int i = 0; i < 3; ++i) FREE_PMC_NODE(pc_tree->horizontalb[i]);
    }
    if (pc_tree->verticala[0] != NULL &&
        (!keep_best || (partition != PARTITION_VERT_A))) {
      for (int i = 0; i < 3; ++i) FREE_PMC_NODE(pc_tree->verticala[i]);
    }
    if (pc_tree->verticalb[0] != NULL &&
        (!keep_best || (partition != PARTITION_VERT_B))) {
      for (int i = 0; i < 3; ++i) FREE_PMC_NODE(pc_tree->verticalb[i]);
    }
    if (pc_tree->horizontal4[0] != NULL &&
        (!keep_best || (partition != PARTITION_HORZ_4))) {
      for (int i = 0; i < 4; ++i) FREE_PMC_NODE(pc_tree->horizontal4[i]);
    }
    if (pc_tree->vertical4[0] != NULL &&
        (!keep_best || (partition != PARTITION_VERT_4))) {
      for (int i = 0; i < 4; ++i) FREE_PMC_NODE(pc_tree->vertical4[i]);
    }
  }
#endif
  if (!keep_best || (partition != PARTITION_SPLIT)) {
    for (int i = 0; i < 4; ++i) {
      if (pc_tree->split[i] != NULL) {
        av1_free_pc_tree_recursive(pc_tree->split[i], 0, 0, 0,
                                   partition_search_type);
        pc_tree->split[i] = NULL;
      }
    }
  }
}
#undef FREE_PMC_NODE

int av1_setup_sms_tree(AV1_COMP *const cpi, ThreadData *td) {
  // The structure 'sms_tree' is used to store the simple motion search data for
  // partition pruning in inter frames. Hence, the memory allocations and
  // initializations related to it are avoided for allintra encoding mode.
  if (cpi->oxcf.kf_cfg.key_freq_max == 0) return 0;

  AV1_COMMON *const cm = &cpi->common;
  const int stat_generation_stage = is_stat_generation_stage(cpi);
  const int is_sb_size_128 = cm->seq_params->sb_size == BLOCK_128X128;
  const int tree_nodes =
      av1_get_pc_tree_nodes(is_sb_size_128, stat_generation_stage);
  int sms_tree_index = 0;
  SIMPLE_MOTION_DATA_TREE *this_sms;
  int square_index = 1;
  int nodes;

  aom_free(td->sms_tree);
  td->sms_tree =
      (SIMPLE_MOTION_DATA_TREE *)aom_calloc(tree_nodes, sizeof(*td->sms_tree));
  if (!td->sms_tree) return -1;
  this_sms = &td->sms_tree[0];

  if (!stat_generation_stage) {
    const int leaf_factor = is_sb_size_128 ? 4 : 1;
    const int leaf_nodes = 256 * leaf_factor;

    // Sets up all the leaf nodes in the tree.
    for (sms_tree_index = 0; sms_tree_index < leaf_nodes; ++sms_tree_index) {
      SIMPLE_MOTION_DATA_TREE *const tree = &td->sms_tree[sms_tree_index];
      tree->block_size = square[0];
    }

    // Each node has 4 leaf nodes, fill each block_size level of the tree
    // from leafs to the root.
    for (nodes = leaf_nodes >> 2; nodes > 0; nodes >>= 2) {
      for (int i = 0; i < nodes; ++i) {
        SIMPLE_MOTION_DATA_TREE *const tree = &td->sms_tree[sms_tree_index];
        tree->block_size = square[square_index];
        for (int j = 0; j < 4; j++) tree->split[j] = this_sms++;
        ++sms_tree_index;
      }
      ++square_index;
    }
  } else {
    // Allocation for firstpass/LAP stage
    // TODO(Mufaddal): refactor square_index to use a common block_size macro
    // from firstpass.c
    SIMPLE_MOTION_DATA_TREE *const tree = &td->sms_tree[sms_tree_index];
    square_index = 2;
    tree->block_size = square[square_index];
  }

  // Set up the root node for the largest superblock size
  td->sms_root = &td->sms_tree[tree_nodes - 1];
  return 0;
}

void av1_free_sms_tree(ThreadData *td) {
  aom_free(td->sms_tree);
  td->sms_tree = NULL;
}
