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
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "aom_dsp/aom_dsp_common.h"
#include "av1/encoder/encoder.h"
#include "av1/encoder/rd.h"

static_assert(offsetof(PC_TREE, none) ==
                  (sizeof(BLOCK_SIZE) > 2 ? 8 : sizeof(void *)),
              "from_arena must fit in existing PC_TREE padding");
static_assert((sizeof(PmcPoolHeader) & 31) == 0,
              "PmcPoolHeader must preserve 32-byte alignment of coeff_buf[0]");
static_assert(offsetof(PICK_MODE_CONTEXT, mic) == 0 &&
                  offsetof(PICK_MODE_CONTEXT, color_index_map) >
                      offsetof(PICK_MODE_CONTEXT, mbmi_ext_best) &&
                  offsetof(PICK_MODE_CONTEXT, from_slab) >=
                      offsetof(PICK_MODE_CONTEXT, color_index_map) &&
                  offsetof(PICK_MODE_CONTEXT, from_slab) >=
                      sizeof(PICK_MODE_CONTEXT *),
              "av1_zero_pmc_fast assumes mic/mbmi_ext_best precede "
              "color_index_map and from_slab is preserved");
#if CONFIG_AV1_TEMPORAL_DENOISING
static_assert(offsetof(PICK_MODE_CONTEXT, from_slab) <
                  offsetof(PICK_MODE_CONTEXT, newmv_sse),
              "av1_zero_pmc_fast must not clear from_slab");
#endif

void av1_copy_tree_context(PICK_MODE_CONTEXT *dst_ctx,
                           PICK_MODE_CONTEXT *src_ctx) {
  dst_ctx->mic = src_ctx->mic;
  dst_ctx->mbmi_ext_best = src_ctx->mbmi_ext_best;

  dst_ctx->num_4x4_blk = src_ctx->num_4x4_blk;
  dst_ctx->skippable = src_ctx->skippable;
#if CONFIG_INTERNAL_STATS
  dst_ctx->best_mode_index = src_ctx->best_mode_index;
#endif  // CONFIG_INTERNAL_STATS

  av1_copy_array(dst_ctx->tx_type_map, src_ctx->tx_type_map,
                 src_ctx->num_4x4_blk);

  dst_ctx->rd_stats = src_ctx->rd_stats;
  dst_ctx->rd_mode_is_ready = src_ctx->rd_mode_is_ready;
}

// Approximate sum of kMaxBucketDepth[i] * aligned PMC size (3 planes, LP64)
// is ~497 KiB for SB128; SB64 (~454 KiB max) is intentionally capped at
// 320 KiB to limit per-thread RSS with heap fallback on deep trees.
#define PMC_SLAB_CAP_SB128 ((size_t)512 << 10)
#define PMC_SLAB_CAP_SB64 ((size_t)320 << 10)

void av1_setup_shared_coeff_buffer(const SequenceHeader *const seq_params,
                                   PC_TREE_SHARED_BUFFERS *shared_bufs,
                                   struct aom_internal_error_info *error) {
  const int num_planes = seq_params->monochrome ? 1 : MAX_MB_PLANE;
  const int max_sb_square_y = 1 << num_pels_log2_lookup[seq_params->sb_size];
  const int max_sb_square_uv = max_sb_square_y >> (seq_params->subsampling_x +
                                                   seq_params->subsampling_y);
  for (int i = 0; i < num_planes; i++) {
    const int max_num_pix =
        (i == AOM_PLANE_Y) ? max_sb_square_y : max_sb_square_uv;
    const size_t extra = (i == AOM_PLANE_Y) ? sizeof(PmcPoolHeader) : 0;
    AOM_CHECK_MEM_ERROR(
        error, shared_bufs->coeff_buf[i],
        aom_memalign(32, extra + max_num_pix * sizeof(tran_low_t)));
    if (i == AOM_PLANE_Y) {
      memset(shared_bufs->coeff_buf[0], 0, sizeof(PmcPoolHeader));
      PmcPoolHeader *const pool =
          (PmcPoolHeader *)(void *)shared_bufs->coeff_buf[0];
      pool->slab_cap = (seq_params->sb_size == BLOCK_128X128)
                           ? PMC_SLAB_CAP_SB128
                           : PMC_SLAB_CAP_SB64;
      shared_bufs->coeff_buf[0] =
          (tran_low_t *)((uint8_t *)shared_bufs->coeff_buf[0] +
                         sizeof(PmcPoolHeader));
    }
    AOM_CHECK_MEM_ERROR(error, shared_bufs->qcoeff_buf[i],
                        aom_memalign(32, max_num_pix * sizeof(tran_low_t)));
    AOM_CHECK_MEM_ERROR(error, shared_bufs->dqcoeff_buf[i],
                        aom_memalign(32, max_num_pix * sizeof(tran_low_t)));
  }
}

static void free_pmc_bucket_list(PICK_MODE_CONTEXT **head, uint8_t *count) {
  PICK_MODE_CONTEXT *cur = *head;
  while (cur != NULL) {
    PICK_MODE_CONTEXT *next = av1_pmc_get_next_free(cur);
    if (!cur->from_slab) aom_free(cur);
    cur = next;
  }
  *head = NULL;
  *count = 0;
}

void av1_pmc_pool_drain_pal(PmcPoolHeader *pool) {
  if (pool == NULL || !pool->has_pal_cached) return;
  for (int idx = 0; idx < PMC_POOL_NUM_SIZES; ++idx) {
    free_pmc_bucket_list(&pool->pmc_free[1][idx], &pool->count[1][idx]);
  }
  pool->has_pal_cached = 0;
}

void av1_free_shared_coeff_buffer(PC_TREE_SHARED_BUFFERS *shared_bufs) {
  if (shared_bufs->coeff_buf[0] != NULL) {
    PmcPoolHeader *pool = av1_pmc_pool_from_coeff(shared_bufs->coeff_buf[0]);
    for (int pal = 0; pal < PMC_POOL_NUM_PAL; ++pal) {
      for (int idx = 0; idx < PMC_POOL_NUM_SIZES; ++idx) {
        free_pmc_bucket_list(&pool->pmc_free[pal][idx], &pool->count[pal][idx]);
      }
    }
    aom_free(pool->slab_base);
    aom_free(pool);
    shared_bufs->coeff_buf[0] = NULL;
  }
  aom_free(shared_bufs->qcoeff_buf[0]);
  aom_free(shared_bufs->dqcoeff_buf[0]);
  shared_bufs->qcoeff_buf[0] = NULL;
  shared_bufs->dqcoeff_buf[0] = NULL;
  for (int i = 1; i < 3; i++) {
    aom_free(shared_bufs->coeff_buf[i]);
    aom_free(shared_bufs->qcoeff_buf[i]);
    aom_free(shared_bufs->dqcoeff_buf[i]);
    shared_bufs->coeff_buf[i] = NULL;
    shared_bufs->qcoeff_buf[i] = NULL;
    shared_bufs->dqcoeff_buf[i] = NULL;
  }
}

// Keep cold PMC allocation out of the hot free-list pop path in av1_alloc_pmc.
static AOM_NOINLINE PICK_MODE_CONTEXT *alloc_pmc_slow(
    int num_blk, bool use_palette, PC_TREE_SHARED_BUFFERS *shared_bufs,
    PmcPoolHeader *pool) {
  assert(num_blk > 0 && shared_bufs != NULL);
  const int num_pix = num_blk * 16;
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

  const size_t total_sz = ctx_sz + (size_t)num_planes * (eob_sz + txb_ctx_sz) +
                          2 * pal_sz + tx_type_sz;
  bool from_slab = false;
  uint8_t *raw = NULL;
  if (pool != NULL && !use_palette && pool->slab_cap > 0) {
    const int idx = av1_pmc_size_idx(num_blk);
    if (pool->slab_bucket_used[idx] < av1_pmc_max_bucket_depth(idx)) {
      if (pool->slab_base == NULL) {
        pool->slab_base = (uint8_t *)aom_memalign(32, pool->slab_cap);
        if (pool->slab_base == NULL) pool->slab_cap = 0;
      }
      const size_t aligned_sz = (total_sz + 31) & ~(size_t)31;
      if (pool->slab_base != NULL &&
          pool->slab_cap - pool->slab_used >= aligned_sz) {
        raw = pool->slab_base + pool->slab_used;
        pool->slab_used += aligned_sz;
        ++pool->slab_bucket_used[idx];
        ++pool->slab_out[idx];
        from_slab = true;
      }
    }
  }
  if (!raw) {
    raw = (uint8_t *)aom_memalign(32, total_sz);
  }
  if (!raw) return NULL;
  assert(((uintptr_t)raw & 31) == 0);

  PICK_MODE_CONTEXT *ctx = (PICK_MODE_CONTEXT *)raw;
  memset(ctx, 0, sizeof(*ctx));
  ctx->from_slab = (uint8_t)from_slab;
  ctx->num_4x4_blk = num_blk;

  uint8_t *ptr = raw + ctx_sz;
  for (int i = 0; i < num_planes; ++i) {
    ctx->coeff[i] = shared_bufs->coeff_buf[i];
    ctx->qcoeff[i] = shared_bufs->qcoeff_buf[i];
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
  av1_zero_tx_type_map_fast(ctx->tx_type_map, num_blk);
  av1_invalid_rd_stats(&ctx->rd_stats);
  return ctx;
}

PICK_MODE_CONTEXT *av1_alloc_pmc(const struct AV1_COMP *const cpi,
                                 BLOCK_SIZE bsize,
                                 PC_TREE_SHARED_BUFFERS *shared_bufs) {
  const AV1_COMMON *const cm = &cpi->common;
  int idx, use_palette;
  av1_pmc_bucket_params(bsize, cm->features.allow_screen_content_tools != 0,
                        &idx, &use_palette);
  const int num_blk = 1 << idx;
  PmcPoolHeader *const pool = av1_pmc_pool(shared_bufs);
  if (pool != NULL) {
    PICK_MODE_CONTEXT *const ctx =
        av1_pmc_pool_pop(pool, use_palette, idx, num_blk);
    if (ctx != NULL) return ctx;
  }
  return alloc_pmc_slow(num_blk, use_palette != 0, shared_bufs, pool);
}

PICK_MODE_CONTEXT *av1_alloc_pmc_unpooled(const struct AV1_COMP *const cpi,
                                          BLOCK_SIZE bsize,
                                          PC_TREE_SHARED_BUFFERS *shared_bufs) {
  const AV1_COMMON *const cm = &cpi->common;
  int idx, use_palette;
  av1_pmc_bucket_params(bsize, cm->features.allow_screen_content_tools != 0,
                        &idx, &use_palette);
  const int num_blk = 1 << idx;
  return alloc_pmc_slow(num_blk, use_palette != 0, shared_bufs, NULL);
}

void av1_reset_pmc(PICK_MODE_CONTEXT *ctx) {
  av1_zero_tx_type_map_fast(ctx->tx_type_map, ctx->num_4x4_blk);
  av1_invalid_rd_stats(&ctx->rd_stats);
}

void av1_free_pmc(PICK_MODE_CONTEXT *ctx, int num_planes) {
  (void)num_planes;
  if (ctx == NULL) return;
  assert(!ctx->from_slab);
  if (!ctx->from_slab) aom_free(ctx);
}

PC_TREE *av1_alloc_pc_tree_node(BLOCK_SIZE bsize) {
  PC_TREE *pc_tree = aom_calloc(1, sizeof(*pc_tree));
  if (pc_tree == NULL) return NULL;

  pc_tree->partitioning = PARTITION_NONE;
  pc_tree->block_size = bsize;

  return pc_tree;
}

void av1_free_pc_tree_arena(struct PcTreeArena *arena) { aom_free(arena); }

#define FREE_PMC_NODE(CTX)                                                \
  do {                                                                    \
    if (CTX != NULL) {                                                    \
      av1_pmc_pool_push(av1_pmc_pool_from_coeff((CTX)->coeff[0]), (CTX)); \
      (CTX) = NULL;                                                       \
    }                                                                     \
  } while (0)

void av1_free_pc_tree_recursive(PC_TREE *pc_tree, int num_planes, int keep_best,
                                int keep_none,
                                PARTITION_SEARCH_TYPE partition_search_type) {
  if (pc_tree == NULL) return;

  const BLOCK_SIZE bsize = pc_tree->block_size;
  if (!keep_best && !keep_none) {
    FREE_PMC_NODE(pc_tree->none);
    if (bsize != BLOCK_4X4) {
      for (int i = 0; i < 2; ++i) {
        FREE_PMC_NODE(pc_tree->horizontal[i]);
        FREE_PMC_NODE(pc_tree->vertical[i]);
      }
#if !CONFIG_REALTIME_ONLY
      if (bsize >= BLOCK_8X8) {
        if (partition_search_type != VAR_BASED_PARTITION) {
          for (int i = 0; i < 3; ++i) {
            FREE_PMC_NODE(pc_tree->horizontala[i]);
            FREE_PMC_NODE(pc_tree->horizontalb[i]);
            FREE_PMC_NODE(pc_tree->verticala[i]);
            FREE_PMC_NODE(pc_tree->verticalb[i]);
          }
          if (bsize > BLOCK_8X8) {
            for (int i = 0; i < 4; ++i) {
              FREE_PMC_NODE(pc_tree->horizontal4[i]);
              FREE_PMC_NODE(pc_tree->vertical4[i]);
            }
          }
        } else {
          // Avoid freeing of extended partitions as they are not supported
          // when partition_search_type is VAR_BASED_PARTITION.
#if !defined(NDEBUG)
          for (int i = 0; i < 3; ++i) {
            assert(pc_tree->horizontala[i] == NULL);
            assert(pc_tree->horizontalb[i] == NULL);
            assert(pc_tree->verticala[i] == NULL);
            assert(pc_tree->verticalb[i] == NULL);
          }
          for (int i = 0; i < 4; ++i) {
            assert(pc_tree->horizontal4[i] == NULL);
            assert(pc_tree->vertical4[i] == NULL);
          }
#endif
        }
      }
#endif
      for (int i = 0; i < 4; ++i) {
        if (pc_tree->split[i] != NULL) {
          av1_free_pc_tree_recursive(pc_tree->split[i], num_planes, 0, 0,
                                     partition_search_type);
          pc_tree->split[i] = NULL;
        }
      }
    }
    if (!pc_tree->from_arena) aom_free(pc_tree);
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
  if (bsize >= BLOCK_8X8) {
    if (!keep_best || (partition != PARTITION_HORZ_A)) {
      for (int i = 0; i < 3; ++i) FREE_PMC_NODE(pc_tree->horizontala[i]);
    }
    if (!keep_best || (partition != PARTITION_HORZ_B)) {
      for (int i = 0; i < 3; ++i) FREE_PMC_NODE(pc_tree->horizontalb[i]);
    }
    if (!keep_best || (partition != PARTITION_VERT_A)) {
      for (int i = 0; i < 3; ++i) FREE_PMC_NODE(pc_tree->verticala[i]);
    }
    if (!keep_best || (partition != PARTITION_VERT_B)) {
      for (int i = 0; i < 3; ++i) FREE_PMC_NODE(pc_tree->verticalb[i]);
    }
    if (bsize > BLOCK_8X8) {
      if (!keep_best || (partition != PARTITION_HORZ_4)) {
        for (int i = 0; i < 4; ++i) FREE_PMC_NODE(pc_tree->horizontal4[i]);
      }
      if (!keep_best || (partition != PARTITION_VERT_4)) {
        for (int i = 0; i < 4; ++i) FREE_PMC_NODE(pc_tree->vertical4[i]);
      }
    }
  }
#endif
  if (!keep_best || (partition != PARTITION_SPLIT)) {
    for (int i = 0; i < 4; ++i) {
      if (pc_tree->split[i] != NULL) {
        av1_free_pc_tree_recursive(pc_tree->split[i], num_planes, 0, 0,
                                   partition_search_type);
        pc_tree->split[i] = NULL;
      }
    }
  }
}
#undef FREE_PMC_NODE

// Normal end-of-frame callers pass partition_search_type to keep
// VAR_BASED_PARTITION debug asserts; error/teardown paths pass
// SEARCH_PARTITION.
void av1_free_pc_tree_root(struct ThreadData *td, int num_planes,
                           PARTITION_SEARCH_TYPE partition_search_type) {
  assert(td != NULL);
  if (td->pc_root != NULL) {
    av1_free_pc_tree_recursive(td->pc_root, num_planes, 0, 0,
                               partition_search_type);
    td->pc_root = NULL;
  }
}

void av1_init_pc_tree_root(const struct AV1Common *cm, struct ThreadData *td) {
  assert(cm != NULL && td != NULL);
  // Defensively free any leftover td->pc_root using SEARCH_PARTITION.
  av1_free_pc_tree_root(td, av1_num_planes(cm), SEARCH_PARTITION);
  td->pc_root = av1_alloc_pc_tree_node(cm->seq_params->sb_size);
  if (td->pc_root == NULL) {
    aom_internal_error(td->mb.e_mbd.error_info, AOM_CODEC_MEM_ERROR,
                       "Failed to allocate PC_TREE");
  }
}

int av1_setup_sms_tree(AV1_COMP *const cpi, ThreadData *td) {
  // The structure 'sms_tree' is used to store the simple motion search data for
  // partition pruning in inter frames. Hence, the memory allocations and
  // initializations related to it are avoided for allintra encoding mode.
  if (cpi->oxcf.kf_cfg.key_freq_max == 0) {
    av1_free_sms_tree(td);
    return 0;
  }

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
  td->sms_root = NULL;
}
