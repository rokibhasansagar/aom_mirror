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

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "test/register_state_check.h"
#include "test/function_equivalence_test.h"

#include "config/aom_config.h"
#include "config/aom_dsp_rtcd.h"
#include "config/av1_rtcd.h"

#include "aom_ports/aom_timer.h"
#if HAVE_SSE4_1 && (AOM_ARCH_X86 || AOM_ARCH_X86_64)
#include "aom_ports/x86.h"
#endif  // HAVE_SSE4_1 && (AOM_ARCH_X86 || AOM_ARCH_X86_64)

#include "aom/aom_integer.h"
#include "av1/common/enums.h"

using libaom_test::FunctionEquivalenceTest;

namespace {

template <typename F, typename T>
class UpsampleTest : public FunctionEquivalenceTest<F> {
 protected:
  static const int kIterations = 1000000;
  static const int kMinEdge = 4;
  static const int kMaxEdge = 24;
  static const int kBufSize = 2 * 64 + 32;
  static const int kOffset = 16;

  ~UpsampleTest() override = default;

  virtual void Execute(T *edge_tst) = 0;

  void Common() {
    edge_ref_ = &edge_ref_data_[kOffset];
    edge_tst_ = &edge_tst_data_[kOffset];

    Execute(edge_tst_);

    const int max_idx = (size_ - 1) * 2;
    for (int r = -2; r <= max_idx; ++r) {
      ASSERT_EQ(edge_ref_[r], edge_tst_[r]);
    }
  }

  T edge_ref_data_[kBufSize];
  T edge_tst_data_[kBufSize];

  T *edge_ref_;
  T *edge_tst_;

  int size_;
};

using UP8B = void (*)(uint8_t *p, int size);
using TestFuncs = libaom_test::FuncParam<UP8B>;

class UpsampleTest8B : public UpsampleTest<UP8B, uint8_t> {
 protected:
  void Execute(uint8_t *edge_tst) override {
    params_.ref_func(edge_ref_, size_);
    API_REGISTER_STATE_CHECK(params_.tst_func(edge_tst, size_));
  }
};

TEST_P(UpsampleTest8B, RandomValues) {
  for (int iter = 0; iter < kIterations && !HasFatalFailure(); ++iter) {
    size_ = 4 * (this->rng_(4) + 1);

    int i, pix = 0;
    for (i = 0; i < kOffset + size_; ++i) {
      pix = rng_.Rand8();
      edge_ref_data_[i] = pix;
      edge_tst_data_[i] = edge_ref_data_[i];
    }

    // Extend final sample
    while (i < kBufSize) {
      edge_ref_data_[i] = pix;
      edge_tst_data_[i] = pix;
      i++;
    }

    Common();
  }
}

TEST_P(UpsampleTest8B, DISABLED_Speed) {
  const int test_count = 10000000;
  size_ = kMaxEdge;
  for (int i = 0; i < kOffset + size_; ++i) {
    edge_tst_data_[i] = rng_.Rand8();
  }
  edge_tst_ = &edge_tst_data_[kOffset];
  for (int iter = 0; iter < test_count; ++iter) {
    API_REGISTER_STATE_CHECK(params_.tst_func(edge_tst_, size_));
  }
}

#if HAVE_SSE4_1
INSTANTIATE_TEST_SUITE_P(
    SSE4_1, UpsampleTest8B,
    ::testing::Values(TestFuncs(av1_upsample_intra_edge_c,
                                av1_upsample_intra_edge_sse4_1)));
#endif  // HAVE_SSE4_1

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(
    NEON, UpsampleTest8B,
    ::testing::Values(TestFuncs(av1_upsample_intra_edge_c,
                                av1_upsample_intra_edge_neon)));
#endif  // HAVE_NEON

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(UpsampleTest8B);

template <typename F, typename T>
class FilterEdgeTest : public FunctionEquivalenceTest<F> {
 protected:
  static const int kIterations = 1000000;
  static const int kMaxEdge = 2 * 64;
  static const int kBufSize = kMaxEdge + 32;
  static const int kOffset = 15;

  ~FilterEdgeTest() override = default;

  virtual void Execute(T *edge_tst) = 0;

  void Common() {
    edge_ref_ = &edge_ref_data_[kOffset];
    edge_tst_ = &edge_tst_data_[kOffset];

    Execute(edge_tst_);

    for (int r = 0; r < size_; ++r) {
      ASSERT_EQ(edge_ref_[r], edge_tst_[r]);
    }
  }

  T edge_ref_data_[kBufSize];
  T edge_tst_data_[kBufSize];

  T *edge_ref_;
  T *edge_tst_;

  int size_;
  int strength_;
};

using FE8B = void (*)(uint8_t *p, int size, int strength);
using FilterEdgeTestFuncs = libaom_test::FuncParam<FE8B>;

class FilterEdgeTest8B : public FilterEdgeTest<FE8B, uint8_t> {
 protected:
  void Execute(uint8_t *edge_tst) override {
    params_.ref_func(edge_ref_, size_, strength_);
    API_REGISTER_STATE_CHECK(params_.tst_func(edge_tst, size_, strength_));
  }
};

TEST_P(FilterEdgeTest8B, RandomValues) {
  for (int iter = 0; iter < kIterations && !HasFatalFailure(); ++iter) {
    strength_ = this->rng_(4);
    size_ = 4 * (this->rng_(128 / 4) + 1) + 1;

    int i, pix = 0;
    for (i = 0; i < kOffset + size_; ++i) {
      pix = rng_.Rand8();
      edge_ref_data_[i] = pix;
      edge_tst_data_[i] = pix;
    }

    Common();
  }
}

TEST_P(FilterEdgeTest8B, DISABLED_Speed) {
  const int test_count = 10000000;
  size_ = kMaxEdge;
  strength_ = 1;
  for (int i = 0; i < kOffset + size_; ++i) {
    edge_tst_data_[i] = rng_.Rand8();
  }
  edge_tst_ = &edge_tst_data_[kOffset];
  for (int iter = 0; iter < test_count; ++iter) {
    API_REGISTER_STATE_CHECK(params_.tst_func(edge_tst_, size_, strength_));
    // iterate over filter strengths (1,2,3)
    strength_ = strength_ == 3 ? 1 : strength_ + 1;
  }
}

#if HAVE_SSE4_1
INSTANTIATE_TEST_SUITE_P(
    SSE4_1, FilterEdgeTest8B,
    ::testing::Values(FilterEdgeTestFuncs(av1_filter_intra_edge_c,
                                          av1_filter_intra_edge_sse4_1)));
#endif  // HAVE_SSE4_1

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(
    NEON, FilterEdgeTest8B,
    ::testing::Values(FilterEdgeTestFuncs(av1_filter_intra_edge_c,
                                          av1_filter_intra_edge_neon)));
#endif  // HAVE_NEON

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(FilterEdgeTest8B);

#if HAVE_SSE4_1 && (AOM_ARCH_X86 || AOM_ARCH_X86_64)
static inline void CopyEdgeShortInline(uint8_t *dst, const uint8_t *src,
                                       int sz) {
  if (sz == 4) {
    memcpy(dst, src, 4);
  } else if (sz == 8) {
    memcpy(dst, src, 8);
  } else if (sz == 12) {
    memcpy(dst, src, 8);
    memcpy(dst + 8, src + 8, 4);
  } else {
    memcpy(dst, src, 16);
  }
}

static inline void CopyEdgeInline(uint8_t *dst, const uint8_t *src, int len) {
  if (len <= 16) {
    CopyEdgeShortInline(dst, src, len);
  } else if (len == 32) {
    memcpy(dst, src, 32);
  } else if (len == 64) {
    memcpy(dst, src, 64);
  } else if (len == 128) {
    memcpy(dst, src, 128);
  } else {
    int i = 0;
    for (; i + 16 <= len; i += 16) memcpy(dst + i, src + i, 16);
    if (len - i >= 8) {
      memcpy(dst + i, src + i, 8);
      i += 8;
    }
    if (len - i >= 4) {
      memcpy(dst + i, src + i, 4);
      i += 4;
    }
    for (; i < len; ++i) dst[i] = src[i];
  }
}
#endif  // HAVE_SSE4_1 && (AOM_ARCH_X86 || AOM_ARCH_X86_64)

using FEFrom8B = void (*)(uint8_t *dst, const uint8_t *src, uint8_t corner,
                          int len, int strength);
using FilterEdgeFromTestFuncs = libaom_test::FuncParam<FEFrom8B>;

class FilterEdgeFromTest8B : public FunctionEquivalenceTest<FEFrom8B> {
 protected:
  static const int kMaxLen = 128;
  static const int kPad = 32;
  static const int kBufSize = kMaxLen + 2 * kPad;

  void RunInput(int len, int strength, int dst_off, int src_off, bool in_place,
                uint8_t corner, const uint8_t *input) {
    constexpr uint8_t kCanary = 0xA5;
    uint8_t src_buf[kBufSize];
    uint8_t ref_buf[kBufSize];
    uint8_t tst_buf[kBufSize];
    memset(ref_buf, kCanary, sizeof(ref_buf));
    memset(tst_buf, kCanary, sizeof(tst_buf));
    memset(src_buf, kCanary, sizeof(src_buf));

    for (int i = 0; i < len; ++i) {
      const uint8_t v = input[i];
      src_buf[src_off + i] = v;
      if (in_place) {
        ref_buf[dst_off + i] = v;
        tst_buf[dst_off + i] = v;
      }
    }

    uint8_t *const ref_dst = ref_buf + dst_off;
    uint8_t *const tst_dst = tst_buf + dst_off;
    const uint8_t *const ref_src = in_place ? ref_dst : (src_buf + src_off);
    const uint8_t *const tst_src = in_place ? tst_dst : (src_buf + src_off);

    params_.ref_func(ref_dst, ref_src, corner, len, strength);
    API_REGISTER_STATE_CHECK(
        params_.tst_func(tst_dst, tst_src, corner, len, strength));

    for (int i = 0; i < kBufSize; ++i) {
      ASSERT_EQ(ref_buf[i], tst_buf[i])
          << "Mismatch at buf idx=" << i << " (dst_off=" << dst_off
          << ", len=" << len << ", strength=" << strength
          << ", in_place=" << in_place << ")";
    }
    for (int i = 0; i < dst_off - 1; ++i) {
      ASSERT_EQ(kCanary, tst_buf[i]);
    }
    for (int i = dst_off + len; i < kBufSize; ++i) {
      ASSERT_EQ(kCanary, tst_buf[i]);
    }
  }

  void RunCase(int len, int strength, int dst_off, int src_off, bool in_place) {
    uint8_t input[kMaxLen];
    const uint8_t corner = rng_.Rand8();
    for (int i = 0; i < len; ++i) input[i] = rng_.Rand8();
    RunInput(len, strength, dst_off, src_off, in_place, corner, input);
  }
};

TEST_P(FilterEdgeFromTest8B, ExhaustiveLengths) {
  for (int len = 0; len <= kMaxLen && !HasFatalFailure(); ++len) {
    for (int strength = 0; strength <= 3 && !HasFatalFailure(); ++strength) {
      for (int in_place = 0; in_place < 2 && !HasFatalFailure(); ++in_place) {
        const int dst_off = 16 + (len & 15);
        const int src_off = 16 + ((len + strength) & 15);
        RunCase(len, strength, dst_off, src_off, in_place != 0);
      }
    }
  }
}

TEST_P(FilterEdgeFromTest8B, ExtremeValues) {
  const int kLens[] = { 0,  1,  3,  4,  8,  12, 16, 20,
                        24, 28, 32, 36, 48, 64, 96, 128 };
  uint8_t input[kMaxLen];
  for (int pat = 0; pat < 7 && !HasFatalFailure(); ++pat) {
    for (int len : kLens) {
      uint8_t corner = 0x00;
      for (int i = 0; i < len; ++i) {
        if (pat == 0) {
          corner = 0x00;
          input[i] = 0x00;
        } else if (pat == 1) {
          corner = 0xFF;
          input[i] = 0xFF;
        } else if (pat == 2) {
          corner = 0xFF;
          input[i] = (i & 1) ? 0xFF : 0x00;
        } else if (pat == 3) {
          corner = 0x00;
          input[i] = (i & 1) ? 0x00 : 0xFF;
        } else if (pat == 4) {
          corner = 0x00;
          input[i] = (i < len / 2) ? 0x00 : 0xFF;
        } else if (pat == 5) {
          corner = 0xFF;
          input[i] = (i < len / 2) ? 0xFF : 0x00;
        } else {
          corner = 0xFF;
          input[i] = 0x00;
        }
      }
      if (pat == 6 && len == 0) corner = 0xFF;
      for (int strength = 0; strength <= 3 && !HasFatalFailure(); ++strength) {
        for (int in_place = 0; in_place < 2 && !HasFatalFailure(); ++in_place) {
          const int dst_off = 16 + (pat & 15);
          const int src_off = 16 + ((len + pat) & 15);
          RunInput(len, strength, dst_off, src_off, in_place != 0, corner,
                   input);
        }
      }
    }
  }
}

TEST_P(FilterEdgeFromTest8B, RandomValues) {
  for (int iter = 0; iter < 50000 && !HasFatalFailure(); ++iter) {
    const int len = 4 * ((rng_.Rand8() >> 3) + 1);
    const int strength = rng_.Rand8() >> 6;
    const int dst_off = 16 + (rng_.Rand8() >> 4);
    const int src_off = 16 + (rng_.Rand8() >> 4);
    const bool in_place = (rng_.Rand8() >> 7) != 0;
    RunCase(len, strength, dst_off, src_off, in_place);
  }
}

TEST_P(FilterEdgeFromTest8B, DISABLED_Speed) {
  struct EdgeSpeedCase {
    int len;
    int strength;
  };
  uint8_t src_buf[kBufSize];
  uint8_t dst_buf[kBufSize];
  for (int i = 0; i < kBufSize; ++i) src_buf[i] = rng_.Rand8();

  const int kLens[] = { 4, 8, 12, 16, 24, 32, 48, 64, 96, 128 };
  std::vector<EdgeSpeedCase> combos;
  for (int len : kLens) {
    for (int strength = 1; strength <= 3; ++strength) {
      combos.push_back({ len, strength });
    }
  }
  constexpr int kScheduleSize = 4096;
  constexpr int kWarmupRounds = 8;
  constexpr int kRounds = 250;
  std::vector<EdgeSpeedCase> schedule(kScheduleSize);
  for (int i = 0; i < kScheduleSize; ++i) {
    schedule[i] = combos[static_cast<size_t>(i) % combos.size()];
  }
  for (int i = kScheduleSize - 1; i > 0; --i) {
    const int j =
        static_cast<int>(rng_.Rand16() % static_cast<uint16_t>(i + 1));
    std::swap(schedule[i], schedule[j]);
  }

  const uint8_t *const src = src_buf + 16;
  uint8_t *const dst = dst_buf + 16;
  aom_usec_timer timer;

  for (int in_place = 0; in_place < 2; ++in_place) {
    const char *const mode_str = in_place ? "in_place" : "out_of_place";
    const uint8_t *const call_src = in_place ? dst : src;

    memcpy(dst_buf, src_buf, sizeof(dst_buf));
    uint32_t ref_sum = 0;
    for (int round = 0; round < kWarmupRounds; ++round) {
      for (const EdgeSpeedCase &c : schedule) {
        params_.ref_func(dst, call_src, 128, c.len, c.strength);
      }
    }
    aom_usec_timer_start(&timer);
    for (int round = 0; round < kRounds; ++round) {
      for (const EdgeSpeedCase &c : schedule) {
        params_.ref_func(dst, call_src, 128, c.len, c.strength);
      }
      ref_sum += dst[0] + dst[15];
    }
    aom_usec_timer_mark(&timer);
    const volatile uint32_t ref_sink = ref_sum;
    (void)ref_sink;
    const double ref_us = static_cast<double>(aom_usec_timer_elapsed(&timer));

    memcpy(dst_buf, src_buf, sizeof(dst_buf));
    uint32_t tst_sum = 0;
    for (int round = 0; round < kWarmupRounds; ++round) {
      for (const EdgeSpeedCase &c : schedule) {
        params_.tst_func(dst, call_src, 128, c.len, c.strength);
      }
    }
    aom_usec_timer_start(&timer);
    for (int round = 0; round < kRounds; ++round) {
      for (const EdgeSpeedCase &c : schedule) {
        params_.tst_func(dst, call_src, 128, c.len, c.strength);
      }
      tst_sum += dst[0] + dst[15];
    }
    aom_usec_timer_mark(&timer);
    const volatile uint32_t tst_sink = tst_sum;
    (void)tst_sink;
    const double tst_us = static_cast<double>(aom_usec_timer_elapsed(&timer));

#if HAVE_SSE4_1 && (AOM_ARCH_X86 || AOM_ARCH_X86_64)
    if (x86_simd_caps() & HAS_SSE4_1) {
      memcpy(dst_buf, src_buf, sizeof(dst_buf));
      uint32_t old_sum = 0;
      if (in_place) {
        for (int round = 0; round < kWarmupRounds; ++round) {
          for (const EdgeSpeedCase &c : schedule) {
            dst[-1] = 128;
            av1_filter_intra_edge_sse4_1(dst - 1, c.len + 1, c.strength);
          }
        }
        aom_usec_timer_start(&timer);
        for (int round = 0; round < kRounds; ++round) {
          for (const EdgeSpeedCase &c : schedule) {
            dst[-1] = 128;
            av1_filter_intra_edge_sse4_1(dst - 1, c.len + 1, c.strength);
          }
          old_sum += dst[0] + dst[15];
        }
      } else {
        for (int round = 0; round < kWarmupRounds; ++round) {
          for (const EdgeSpeedCase &c : schedule) {
            CopyEdgeInline(dst, src, c.len);
            dst[-1] = 128;
            av1_filter_intra_edge_sse4_1(dst - 1, c.len + 1, c.strength);
          }
        }
        aom_usec_timer_start(&timer);
        for (int round = 0; round < kRounds; ++round) {
          for (const EdgeSpeedCase &c : schedule) {
            CopyEdgeInline(dst, src, c.len);
            dst[-1] = 128;
            av1_filter_intra_edge_sse4_1(dst - 1, c.len + 1, c.strength);
          }
          old_sum += dst[0] + dst[15];
        }
      }
      aom_usec_timer_mark(&timer);
      const volatile uint32_t old_sink = old_sum;
      (void)old_sink;
      const double old_us = static_cast<double>(aom_usec_timer_elapsed(&timer));
      printf(
          "FilterEdgeFrom %s(4096x%d): from_c=%.1f us old_sse4_1=%.1f us "
          "from_sse2=%.1f us (vs_c=%.2fx, vs_old=%.2fx)\n",
          mode_str, kRounds, ref_us, old_us, tst_us, ref_us / tst_us,
          old_us / tst_us);
    } else {
      printf(
          "FilterEdgeFrom %s(4096x%d): from_c=%.1f us from_sse2=%.1f us "
          "(%.2fx)\n",
          mode_str, kRounds, ref_us, tst_us, ref_us / tst_us);
    }
#else
    printf(
        "FilterEdgeFrom %s(4096x%d): from_c=%.1f us from_sse2=%.1f us "
        "(%.2fx)\n",
        mode_str, kRounds, ref_us, tst_us, ref_us / tst_us);
#endif  // HAVE_SSE4_1 && (AOM_ARCH_X86 || AOM_ARCH_X86_64)
  }
}

#if HAVE_SSE2
INSTANTIATE_TEST_SUITE_P(SSE2, FilterEdgeFromTest8B,
                         ::testing::Values(FilterEdgeFromTestFuncs(
                             av1_filter_intra_edge_from_c,
                             av1_filter_intra_edge_from_sse2)));
#endif  // HAVE_SSE2

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(FilterEdgeFromTest8B);

using UPFrom8B = void (*)(uint8_t *dst, const uint8_t *src, uint8_t corner,
                          int sz);
using UpsampleFromTestFuncs = libaom_test::FuncParam<UPFrom8B>;

class UpsampleFromTest8B : public FunctionEquivalenceTest<UPFrom8B> {
 protected:
  static const int kMaxSz = 16;
  static const int kPad = 32;
  static const int kBufSize = 2 * kMaxSz + 2 * kPad;

  void RunInput(int sz, int dst_off, int src_off, bool in_place, uint8_t corner,
                const uint8_t *input) {
    constexpr uint8_t kCanary = 0x5A;
    uint8_t src_buf[kBufSize];
    uint8_t ref_buf[kBufSize];
    uint8_t tst_buf[kBufSize];
    memset(ref_buf, kCanary, sizeof(ref_buf));
    memset(tst_buf, kCanary, sizeof(tst_buf));
    memset(src_buf, kCanary, sizeof(src_buf));

    for (int i = 0; i < sz; ++i) {
      const uint8_t v = input[i];
      src_buf[src_off + i] = v;
      if (in_place) {
        ref_buf[dst_off + i] = v;
        tst_buf[dst_off + i] = v;
      }
    }

    uint8_t *const ref_dst = ref_buf + dst_off;
    uint8_t *const tst_dst = tst_buf + dst_off;
    const uint8_t *const ref_src = in_place ? ref_dst : (src_buf + src_off);
    const uint8_t *const tst_src = in_place ? tst_dst : (src_buf + src_off);

    params_.ref_func(ref_dst, ref_src, corner, sz);
    API_REGISTER_STATE_CHECK(params_.tst_func(tst_dst, tst_src, corner, sz));

    for (int i = 0; i < kBufSize; ++i) {
      ASSERT_EQ(ref_buf[i], tst_buf[i])
          << "Mismatch at buf idx=" << i << " (dst_off=" << dst_off
          << ", sz=" << sz << ", in_place=" << in_place << ")";
    }
    for (int i = 0; i < dst_off - 2; ++i) {
      ASSERT_EQ(kCanary, tst_buf[i]);
    }
    for (int i = dst_off + 2 * sz - 1; i < kBufSize; ++i) {
      ASSERT_EQ(kCanary, tst_buf[i]);
    }
  }

  void RunCase(int sz, int dst_off, int src_off, bool in_place) {
    uint8_t input[kMaxSz];
    const uint8_t corner = rng_.Rand8();
    for (int i = 0; i < sz; ++i) input[i] = rng_.Rand8();
    RunInput(sz, dst_off, src_off, in_place, corner, input);
  }
};

TEST_P(UpsampleFromTest8B, RandomValues) {
  for (int iter = 0; iter < 50000 && !HasFatalFailure(); ++iter) {
    const int sz = 4 * ((rng_.Rand8() >> 6) + 1);
    const int dst_off = 16 + (rng_.Rand8() >> 4);
    const int src_off = 16 + (rng_.Rand8() >> 4);
    const bool in_place = (rng_.Rand8() >> 7) != 0;
    RunCase(sz, dst_off, src_off, in_place);
  }
}

TEST_P(UpsampleFromTest8B, AllSizes) {
  for (int sz = 4; sz <= kMaxSz && !HasFatalFailure(); ++sz) {
    for (int in_place = 0; in_place < 2 && !HasFatalFailure(); ++in_place) {
      RunCase(sz, 16 + (sz & 7), 16 + ((sz * 3) & 15), in_place != 0);
    }
  }
}

TEST_P(UpsampleFromTest8B, ExtremeValues) {
  uint8_t input[kMaxSz];
  for (int pat = 0; pat < 8 && !HasFatalFailure(); ++pat) {
    for (int sz = 4; sz <= kMaxSz && !HasFatalFailure(); ++sz) {
      uint8_t corner = 0x00;
      for (int i = 0; i < sz; ++i) {
        if (pat == 0) {
          corner = 0x00;
          input[i] = 0x00;
        } else if (pat == 1) {
          corner = 0xFF;
          input[i] = 0xFF;
        } else if (pat == 2) {
          corner = 0xFF;
          input[i] = (i & 1) ? 0xFF : 0x00;
        } else if (pat == 3) {
          corner = 0x00;
          input[i] = (i & 1) ? 0x00 : 0xFF;
        } else if (pat == 4) {
          corner = 0x00;
          input[i] = (i < sz / 2) ? 0x00 : 0xFF;
        } else if (pat == 5) {
          corner = 0xFF;
          input[i] = (i < sz / 2) ? 0xFF : 0x00;
        } else if (pat == 6) {
          corner = 0x00;
          input[i] = ((i & 3) == 1 || (i & 3) == 2) ? 0xFF : 0x00;
        } else {
          corner = 0xFF;
          input[i] = ((i & 3) == 1 || (i & 3) == 2) ? 0x00 : 0xFF;
        }
      }
      for (int in_place = 0; in_place < 2 && !HasFatalFailure(); ++in_place) {
        RunInput(sz, 16 + ((sz + pat) & 15), 16 + ((sz * 3 + pat) & 15),
                 in_place != 0, corner, input);
      }
    }
  }
}

TEST_P(UpsampleFromTest8B, DISABLED_Speed) {
  uint8_t src_buf[kBufSize];
  uint8_t dst_buf[kBufSize];
  for (int i = 0; i < kBufSize; ++i) src_buf[i] = rng_.Rand8();

  const int kSizes[] = { 4, 8, 12, 16 };
  constexpr int kScheduleSize = 4096;
  constexpr int kWarmupRounds = 16;
  constexpr int kRounds = 500;
  std::vector<int> schedule(kScheduleSize);
  for (int i = 0; i < kScheduleSize; ++i) {
    schedule[i] = kSizes[static_cast<size_t>(i) % 4];
  }
  for (int i = kScheduleSize - 1; i > 0; --i) {
    const int j =
        static_cast<int>(rng_.Rand16() % static_cast<uint16_t>(i + 1));
    std::swap(schedule[i], schedule[j]);
  }

  const uint8_t *const src = src_buf + 16;
  uint8_t *const dst = dst_buf + 16;
  aom_usec_timer timer;

  for (int in_place = 0; in_place < 2; ++in_place) {
    const char *const mode_str = in_place ? "in_place" : "out_of_place";
    const uint8_t *const call_src = in_place ? dst : src;

    memcpy(dst_buf, src_buf, sizeof(dst_buf));
    uint32_t ref_sum = 0;
    for (int round = 0; round < kWarmupRounds; ++round) {
      for (int sz : schedule) {
        params_.ref_func(dst, call_src, 128, sz);
      }
    }
    aom_usec_timer_start(&timer);
    for (int round = 0; round < kRounds; ++round) {
      for (int sz : schedule) {
        params_.ref_func(dst, call_src, 128, sz);
      }
      ref_sum += dst[-1] + dst[0];
    }
    aom_usec_timer_mark(&timer);
    const volatile uint32_t ref_sink = ref_sum;
    (void)ref_sink;
    const double ref_us = static_cast<double>(aom_usec_timer_elapsed(&timer));

    memcpy(dst_buf, src_buf, sizeof(dst_buf));
    uint32_t tst_sum = 0;
    for (int round = 0; round < kWarmupRounds; ++round) {
      for (int sz : schedule) {
        params_.tst_func(dst, call_src, 128, sz);
      }
    }
    aom_usec_timer_start(&timer);
    for (int round = 0; round < kRounds; ++round) {
      for (int sz : schedule) {
        params_.tst_func(dst, call_src, 128, sz);
      }
      tst_sum += dst[-1] + dst[0];
    }
    aom_usec_timer_mark(&timer);
    const volatile uint32_t tst_sink = tst_sum;
    (void)tst_sink;
    const double tst_us = static_cast<double>(aom_usec_timer_elapsed(&timer));

#if HAVE_SSE4_1 && (AOM_ARCH_X86 || AOM_ARCH_X86_64)
    if (x86_simd_caps() & HAS_SSE4_1) {
      memcpy(dst_buf, src_buf, sizeof(dst_buf));
      uint32_t old_sum = 0;
      if (in_place) {
        for (int round = 0; round < kWarmupRounds; ++round) {
          for (int sz : schedule) {
            dst[-1] = 128;
            av1_upsample_intra_edge_sse4_1(dst, sz);
          }
        }
        aom_usec_timer_start(&timer);
        for (int round = 0; round < kRounds; ++round) {
          for (int sz : schedule) {
            dst[-1] = 128;
            av1_upsample_intra_edge_sse4_1(dst, sz);
          }
          old_sum += dst[-1] + dst[0];
        }
      } else {
        for (int round = 0; round < kWarmupRounds; ++round) {
          for (int sz : schedule) {
            CopyEdgeShortInline(dst, src, sz);
            dst[-1] = 128;
            av1_upsample_intra_edge_sse4_1(dst, sz);
          }
        }
        aom_usec_timer_start(&timer);
        for (int round = 0; round < kRounds; ++round) {
          for (int sz : schedule) {
            CopyEdgeShortInline(dst, src, sz);
            dst[-1] = 128;
            av1_upsample_intra_edge_sse4_1(dst, sz);
          }
          old_sum += dst[-1] + dst[0];
        }
      }
      aom_usec_timer_mark(&timer);
      const volatile uint32_t old_sink = old_sum;
      (void)old_sink;
      const double old_us = static_cast<double>(aom_usec_timer_elapsed(&timer));
      printf(
          "UpsampleFrom %s(4096x%d): from_c=%.1f us old_sse4_1=%.1f us "
          "from_sse2=%.1f us (vs_c=%.2fx, vs_old=%.2fx)\n",
          mode_str, kRounds, ref_us, old_us, tst_us, ref_us / tst_us,
          old_us / tst_us);
    } else {
      printf(
          "UpsampleFrom %s(4096x%d): from_c=%.1f us from_sse2=%.1f us "
          "(%.2fx)\n",
          mode_str, kRounds, ref_us, tst_us, ref_us / tst_us);
    }
#else
    printf(
        "UpsampleFrom %s(4096x%d): from_c=%.1f us from_sse2=%.1f us (%.2fx)\n",
        mode_str, kRounds, ref_us, tst_us, ref_us / tst_us);
#endif  // HAVE_SSE4_1 && (AOM_ARCH_X86 || AOM_ARCH_X86_64)
  }
}

#if HAVE_SSE2
INSTANTIATE_TEST_SUITE_P(SSE2, UpsampleFromTest8B,
                         ::testing::Values(UpsampleFromTestFuncs(
                             av1_upsample_intra_edge_from_c,
                             av1_upsample_intra_edge_from_sse2)));
#endif  // HAVE_SSE2

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(UpsampleFromTest8B);

#if CONFIG_AV1_HIGHBITDEPTH

using UPHB = void (*)(uint16_t *p, int size, int bd);
using TestFuncsHBD = libaom_test::FuncParam<UPHB>;

class UpsampleTestHB : public UpsampleTest<UPHB, uint16_t> {
 protected:
  void Execute(uint16_t *edge_tst) override {
    params_.ref_func(edge_ref_, size_, bit_depth_);
    API_REGISTER_STATE_CHECK(params_.tst_func(edge_tst, size_, bit_depth_));
  }
  int bit_depth_;
};

TEST_P(UpsampleTestHB, RandomValues) {
  for (int iter = 0; iter < kIterations && !HasFatalFailure(); ++iter) {
    switch (rng_(3)) {
      case 0: bit_depth_ = 8; break;
      case 1: bit_depth_ = 10; break;
      default: bit_depth_ = 12; break;
    }
    const int hi = 1 << bit_depth_;

    size_ = 4 * (this->rng_(4) + 1);

    int i, pix = 0;
    for (i = 0; i < kOffset + size_; ++i) {
      pix = rng_(hi);
      edge_ref_data_[i] = pix;
      edge_tst_data_[i] = pix;
    }

    // Extend final sample
    while (i < kBufSize) {
      edge_ref_data_[i] = pix;
      edge_tst_data_[i] = pix;
      i++;
    }

    Common();
  }
}

TEST_P(UpsampleTestHB, DISABLED_Speed) {
  const int test_count = 10000000;
  size_ = kMaxEdge;
  bit_depth_ = 12;
  const int hi = 1 << bit_depth_;
  for (int i = 0; i < kOffset + size_; ++i) {
    edge_tst_data_[i] = rng_(hi);
  }
  edge_tst_ = &edge_tst_data_[kOffset];
  for (int iter = 0; iter < test_count; ++iter) {
    API_REGISTER_STATE_CHECK(params_.tst_func(edge_tst_, size_, bit_depth_));
  }
}

#if HAVE_SSE4_1
INSTANTIATE_TEST_SUITE_P(
    SSE4_1, UpsampleTestHB,
    ::testing::Values(TestFuncsHBD(av1_highbd_upsample_intra_edge_c,
                                   av1_highbd_upsample_intra_edge_sse4_1)));
#endif  // HAVE_SSE4_1

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(
    NEON, UpsampleTestHB,
    ::testing::Values(TestFuncsHBD(av1_highbd_upsample_intra_edge_c,
                                   av1_highbd_upsample_intra_edge_neon)));
#endif  // HAVE_NEON

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(UpsampleTestHB);

using FEHB = void (*)(uint16_t *p, int size, int strength);
using FilterEdgeTestFuncsHBD = libaom_test::FuncParam<FEHB>;

class FilterEdgeTestHB : public FilterEdgeTest<FEHB, uint16_t> {
 protected:
  void Execute(uint16_t *edge_tst) override {
    params_.ref_func(edge_ref_, size_, strength_);
    API_REGISTER_STATE_CHECK(params_.tst_func(edge_tst, size_, strength_));
  }
  int bit_depth_;
};

TEST_P(FilterEdgeTestHB, RandomValues) {
  for (int iter = 0; iter < kIterations && !HasFatalFailure(); ++iter) {
    switch (rng_(3)) {
      case 0: bit_depth_ = 8; break;
      case 1: bit_depth_ = 10; break;
      default: bit_depth_ = 12; break;
    }
    const int hi = 1 << bit_depth_;
    strength_ = this->rng_(4);
    size_ = 4 * (this->rng_(128 / 4) + 1) + 1;

    int i, pix = 0;
    for (i = 0; i < kOffset + size_; ++i) {
      pix = rng_(hi);
      edge_ref_data_[i] = pix;
      edge_tst_data_[i] = pix;
    }

    Common();
  }
}

TEST_P(FilterEdgeTestHB, DISABLED_Speed) {
  const int test_count = 10000000;
  size_ = kMaxEdge;
  strength_ = 1;
  bit_depth_ = 12;
  const int hi = 1 << bit_depth_;
  for (int i = 0; i < kOffset + size_; ++i) {
    edge_tst_data_[i] = rng_(hi);
  }
  edge_tst_ = &edge_tst_data_[kOffset];
  for (int iter = 0; iter < test_count; ++iter) {
    API_REGISTER_STATE_CHECK(params_.tst_func(edge_tst_, size_, strength_));
    // iterate over filter strengths (1,2,3)
    strength_ = strength_ == 3 ? 1 : strength_ + 1;
  }
}

#if HAVE_SSE4_1
INSTANTIATE_TEST_SUITE_P(SSE4_1, FilterEdgeTestHB,
                         ::testing::Values(FilterEdgeTestFuncsHBD(
                             av1_highbd_filter_intra_edge_c,
                             av1_highbd_filter_intra_edge_sse4_1)));
#endif  // HAVE_SSE4_1

#if HAVE_NEON
INSTANTIATE_TEST_SUITE_P(NEON, FilterEdgeTestHB,
                         ::testing::Values(FilterEdgeTestFuncsHBD(
                             av1_highbd_filter_intra_edge_c,
                             av1_highbd_filter_intra_edge_neon)));
#endif  // HAVE_NEON

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(FilterEdgeTestHB);

#endif  // CONFIG_AV1_HIGHBITDEPTH

}  // namespace
