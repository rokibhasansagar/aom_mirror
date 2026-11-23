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

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>

#include "aom_mem/aom_mem.h"
#include "gtest/gtest.h"

TEST(AomMemTest, Overflow) {
  // Allocations are aligned > 1 so SIZE_MAX should always fail.
  ASSERT_EQ(aom_malloc(SIZE_MAX), nullptr);
  ASSERT_EQ(aom_calloc(1, SIZE_MAX), nullptr);
  ASSERT_EQ(aom_calloc(32, SIZE_MAX / 32), nullptr);
  ASSERT_EQ(aom_calloc(SIZE_MAX, SIZE_MAX), nullptr);
  ASSERT_EQ(aom_memalign(1, SIZE_MAX), nullptr);
  ASSERT_EQ(aom_memalign(64, SIZE_MAX), nullptr);
  ASSERT_EQ(aom_memalign(64, SIZE_MAX - 64), nullptr);
  ASSERT_EQ(aom_memalign(64, SIZE_MAX - 64 - sizeof(size_t) + 2), nullptr);
  ASSERT_EQ(aom_memalign_zero(1, SIZE_MAX), nullptr);
  ASSERT_EQ(aom_memalign_zero(64, SIZE_MAX), nullptr);
  ASSERT_EQ(aom_memalign_zero(64, SIZE_MAX - 64), nullptr);
  ASSERT_EQ(aom_memalign_zero(64, SIZE_MAX - 64 - sizeof(size_t) + 2), nullptr);
}

TEST(AomMemTest, MemalignZero) {
  static constexpr size_t kAligns[] = { 1, 16, 32, 64 };
  static constexpr size_t kSizes[] = { 1, 17, 256, 4097 };
  for (size_t align : kAligns) {
    for (size_t size : kSizes) {
      void *const p = aom_memalign_zero(align, size);
      ASSERT_NE(p, nullptr);
      std::unique_ptr<void, decltype(&aom_free)> guard(p, &aom_free);
      EXPECT_EQ(reinterpret_cast<uintptr_t>(p) & (align - 1), 0u);
      const uint8_t *const bytes = static_cast<const uint8_t *>(p);
      for (size_t i = 0; i < size; ++i) {
        ASSERT_EQ(bytes[i], 0u) << "align=" << align << " i=" << i;
      }
    }
  }
}

TEST(AomMemTest, NullParams) {
  ASSERT_EQ(aom_memset16(nullptr, 0, 0), nullptr);
  aom_free(nullptr);
}
