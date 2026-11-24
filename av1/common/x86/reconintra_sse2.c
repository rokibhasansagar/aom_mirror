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

#include "config/aom_config.h"
#include "config/av1_rtcd.h"

#include <assert.h>
#include <emmintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "aom_dsp/aom_dsp_common.h"
#include "av1/common/enums.h"
#include "av1/common/reconintra.h"

// Computes the horizontal sum of txwpx 8-bit pixels in above_ref using SSE2
// _mm_sad_epu8 against zero.
static AOM_FORCE_INLINE uint32_t
sum_above_row_lbd_sse2(const uint8_t *above_ref, int txwpx) {
  const __m128i zero = _mm_setzero_si128();
  if (LIKELY(txwpx <= 16)) {
    if (txwpx == 4) {
      uint32_t v;
      memcpy(&v, above_ref, 4);
      const __m128i s = _mm_sad_epu8(_mm_cvtsi32_si128((int)v), zero);
      return (uint32_t)_mm_cvtsi128_si32(s);
    } else if (txwpx == 8) {
      const __m128i s =
          _mm_sad_epu8(_mm_loadl_epi64((const __m128i *)above_ref), zero);
      return (uint32_t)_mm_cvtsi128_si32(s);
    } else {
      assert(txwpx == 16);
      const __m128i v = _mm_loadu_si128((const __m128i *)above_ref);
      const __m128i s = _mm_sad_epu8(v, zero);
      return (uint32_t)_mm_cvtsi128_si32(s) + (uint32_t)_mm_extract_epi16(s, 4);
    }
  }
  // Widths 32/64 kept for full RTCD TX_SIZES_ALL coverage.
  if (txwpx == 32) {
    const __m128i v0 = _mm_loadu_si128((const __m128i *)above_ref);
    const __m128i v1 = _mm_loadu_si128((const __m128i *)(above_ref + 16));
    const __m128i s =
        _mm_add_epi64(_mm_sad_epu8(v0, zero), _mm_sad_epu8(v1, zero));
    return (uint32_t)_mm_cvtsi128_si32(s) + (uint32_t)_mm_extract_epi16(s, 4);
  }
  assert(txwpx == 64);
  const __m128i v0 = _mm_loadu_si128((const __m128i *)above_ref);
  const __m128i v1 = _mm_loadu_si128((const __m128i *)(above_ref + 16));
  const __m128i v2 = _mm_loadu_si128((const __m128i *)(above_ref + 32));
  const __m128i v3 = _mm_loadu_si128((const __m128i *)(above_ref + 48));

  const __m128i s01 =
      _mm_add_epi64(_mm_sad_epu8(v0, zero), _mm_sad_epu8(v1, zero));
  const __m128i s23 =
      _mm_add_epi64(_mm_sad_epu8(v2, zero), _mm_sad_epu8(v3, zero));
  const __m128i s = _mm_add_epi64(s01, s23);
  return (uint32_t)_mm_cvtsi128_si32(s) + (uint32_t)_mm_extract_epi16(s, 4);
}

static AOM_FORCE_INLINE void fill_block_lbd_sse2(uint8_t *dst,
                                                 ptrdiff_t dst_stride,
                                                 uint8_t val, int txwpx,
                                                 int txhpx) {
  assert(txhpx >= 4);
  if (txwpx == 4) {
    assert((txhpx & 3) == 0);
    const uint32_t v = (uint32_t)val * 0x01010101u;
    // Avoid GCC over-unrolling the 4-row fill loop.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 1
#endif
    do {
      memcpy(dst, &v, 4);
      memcpy(dst + dst_stride, &v, 4);
      dst += dst_stride * 2;
      memcpy(dst, &v, 4);
      memcpy(dst + dst_stride, &v, 4);
      dst += dst_stride * 2;
      txhpx -= 4;
    } while (txhpx != 0);
    return;
  } else if (txwpx == 8) {
    assert((txhpx & 3) == 0);
    const uint64_t v = (uint64_t)val * 0x0101010101010101ULL;
    // Avoid GCC over-unrolling the 4-row fill loop.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 1
#endif
    do {
      memcpy(dst, &v, 8);
      memcpy(dst + dst_stride, &v, 8);
      dst += dst_stride * 2;
      memcpy(dst, &v, 8);
      memcpy(dst + dst_stride, &v, 8);
      dst += dst_stride * 2;
      txhpx -= 4;
    } while (txhpx != 0);
    return;
  }
  const __m128i v = _mm_set1_epi8((char)val);
  if (LIKELY(txwpx == 16)) {
    assert((txhpx & 3) == 0);
    // Avoid GCC over-unrolling the 4-row fill loop.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 1
#endif
    do {
      _mm_storeu_si128((__m128i *)dst, v);
      _mm_storeu_si128((__m128i *)(dst + dst_stride), v);
      dst += dst_stride * 2;
      _mm_storeu_si128((__m128i *)dst, v);
      _mm_storeu_si128((__m128i *)(dst + dst_stride), v);
      dst += dst_stride * 2;
      txhpx -= 4;
    } while (txhpx != 0);
  } else if (txwpx == 32) {
    // Widths 32/64 kept for full RTCD TX_SIZES_ALL coverage.
    assert((txhpx & 1) == 0);
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 1
#endif
    do {
      _mm_storeu_si128((__m128i *)dst, v);
      _mm_storeu_si128((__m128i *)(dst + 16), v);
      _mm_storeu_si128((__m128i *)(dst + dst_stride), v);
      _mm_storeu_si128((__m128i *)(dst + dst_stride + 16), v);
      dst += dst_stride * 2;
      txhpx -= 2;
    } while (txhpx != 0);
  } else {
    assert(txwpx == 64);
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 1
#endif
    do {
      _mm_storeu_si128((__m128i *)dst, v);
      _mm_storeu_si128((__m128i *)(dst + 16), v);
      _mm_storeu_si128((__m128i *)(dst + 32), v);
      _mm_storeu_si128((__m128i *)(dst + 48), v);
      dst += dst_stride;
    } while (--txhpx != 0);
  }
}

// Computes 8-bit DC_PRED directly from the reference boundary pixels without
// staging above_row and left_col buffers on the stack.
void av1_predict_dc_block_lbd_sse2(const uint8_t *ref, int ref_stride,
                                   uint8_t *dst, int dst_stride,
                                   TX_SIZE tx_size, int txwpx, int txhpx,
                                   int n_top_px, int n_left_px) {
  assert((unsigned int)tx_size < TX_SIZES_ALL);
  assert(txwpx == tx_size_wide[tx_size] && txhpx == tx_size_high[tx_size]);
  assert(n_top_px >= 0 && n_top_px <= txwpx);
  assert(n_left_px >= 0 && n_left_px <= txhpx);
  uint32_t sum_top = 0;
  if (n_top_px > 0) {
    const uint8_t *const above_ref = ref - ref_stride;
    if (LIKELY(n_top_px == txwpx)) {
      sum_top = sum_above_row_lbd_sse2(above_ref, txwpx);
    } else {
      for (int i = 0; i < n_top_px; ++i) sum_top += above_ref[i];
      sum_top +=
          (uint32_t)above_ref[n_top_px - 1] * (uint32_t)(txwpx - n_top_px);
    }
  }

  uint32_t sum_left = 0;
  if (n_left_px > 0) {
    const uint8_t *const left_ref = ref - 1;
    if (LIKELY(n_left_px == txhpx)) {
      sum_left = av1_sum_left_col_lbd(left_ref, ref_stride, txhpx);
    } else {
      uint8_t last_val = 0;
      for (int i = 0; i < n_left_px; ++i) {
        last_val = left_ref[(ptrdiff_t)i * ref_stride];
        sum_left += last_val;
      }
      sum_left += (uint32_t)last_val * (uint32_t)(txhpx - n_left_px);
    }
  }

  const uint8_t dc_val = av1_dc_val_from_sums_lbd(
      tx_size, txwpx, txhpx, sum_top, sum_left, n_top_px, n_left_px);
  fill_block_lbd_sse2(dst, dst_stride, dc_val, txwpx, txhpx);
}

static AOM_FORCE_INLINE __m128i sse2_bcast8_lbd(uint8_t val) {
  const uint32_t v4 = (uint32_t)val * 0x01010101u;
  return _mm_shuffle_epi32(_mm_cvtsi32_si128((int)v4), 0);
}

static AOM_FORCE_INLINE __m128i sse2_all_ones_lbd(void) {
  const __m128i z = _mm_setzero_si128();
  return _mm_cmpeq_epi32(z, z);
}

static AOM_FORCE_INLINE __m128i shl1_ins0_lbd(__m128i v, int b0) {
  return _mm_or_si128(_mm_slli_si128(v, 1), _mm_cvtsi32_si128(b0));
}

static AOM_FORCE_INLINE __m128i shl1_merge_lbd(__m128i cur, __m128i prev) {
  return _mm_or_si128(_mm_slli_si128(cur, 1), _mm_srli_si128(prev, 15));
}

static AOM_FORCE_INLINE __m128i shl2_merge_lbd(__m128i cur, __m128i prev) {
  return _mm_or_si128(_mm_slli_si128(cur, 2), _mm_srli_si128(prev, 14));
}

static AOM_FORCE_INLINE __m128i shr1_merge_lbd(__m128i lo, __m128i hi) {
  return _mm_or_si128(_mm_srli_si128(lo, 1), _mm_slli_si128(hi, 15));
}

static AOM_FORCE_INLINE __m128i shr2_merge_lbd(__m128i lo, __m128i hi) {
  return _mm_or_si128(_mm_srli_si128(lo, 2), _mm_slli_si128(hi, 14));
}

static AOM_FORCE_INLINE __m128i load_tail_padded_lbd(const uint8_t *src,
                                                     int rem, __m128i v_last) {
  assert(rem >= 4 && (rem & 3) == 0);
  if (rem >= 16) return _mm_loadu_si128((const __m128i *)src);
  if (rem == 4) {
    uint32_t u0;
    memcpy(&u0, src, 4);
    return _mm_unpacklo_epi64(
        _mm_unpacklo_epi32(_mm_cvtsi32_si128((int)u0), v_last), v_last);
  }
  if (rem == 8) {
    return _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)src), v_last);
  }
  assert(rem == 12);
  uint32_t u2;
  memcpy(&u2, src + 8, 4);
  return _mm_unpacklo_epi64(
      _mm_loadl_epi64((const __m128i *)src),
      _mm_unpacklo_epi32(_mm_cvtsi32_si128((int)u2), v_last));
}

static AOM_FORCE_INLINE void store_tail_lbd(uint8_t *dst, __m128i out,
                                            int rem) {
  assert(rem >= 4 && (rem & 3) == 0);
  if (rem >= 16) {
    _mm_storeu_si128((__m128i *)dst, out);
  } else if (rem == 8) {
    _mm_storel_epi64((__m128i *)dst, out);
  } else if (rem == 4) {
    const uint32_t u0 = (uint32_t)_mm_cvtsi128_si32(out);
    memcpy(dst, &u0, 4);
  } else {
    assert(rem == 12);
    _mm_storel_epi64((__m128i *)dst, out);
    const uint32_t u2 = (uint32_t)_mm_cvtsi128_si32(_mm_srli_si128(out, 8));
    memcpy(dst + 8, &u2, 4);
  }
}

static AOM_FORCE_INLINE __m128i filt1_vec16_lbd(__m128i a, __m128i b, __m128i c,
                                                __m128i one8) {
  const __m128i odd = _mm_and_si128(_mm_xor_si128(a, c), one8);
  return _mm_avg_epu8(_mm_sub_epi8(_mm_avg_epu8(a, c), odd), b);
}

static AOM_FORCE_INLINE __m128i filt2_half_lbd(__m128i a16, __m128i b16,
                                               __m128i c16, __m128i eight) {
  const __m128i ac = _mm_add_epi16(a16, c16);
  const __m128i abc = _mm_add_epi16(ac, b16);
  const __m128i ac2b = _mm_add_epi16(ac, _mm_add_epi16(b16, b16));
  return _mm_srli_epi16(
      _mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(abc, 2), ac2b), eight), 4);
}

static AOM_FORCE_INLINE __m128i filt3_half_lbd(__m128i aa16, __m128i a16,
                                               __m128i b16, __m128i c16,
                                               __m128i d16, __m128i four) {
  const __m128i ae = _mm_add_epi16(aa16, d16);
  const __m128i bcd = _mm_add_epi16(_mm_add_epi16(a16, b16), c16);
  return _mm_srli_epi16(
      _mm_add_epi16(_mm_add_epi16(ae, four), _mm_add_epi16(bcd, bcd)), 3);
}

static AOM_FORCE_INLINE __m128i filt2_vec16_lbd(__m128i cur, __m128i prev,
                                                __m128i next, __m128i z,
                                                __m128i eight) {
  const __m128i rl =
      filt2_half_lbd(_mm_unpacklo_epi8(shl1_merge_lbd(cur, prev), z),
                     _mm_unpacklo_epi8(cur, z),
                     _mm_unpacklo_epi8(_mm_srli_si128(cur, 1), z), eight);
  const __m128i rh = filt2_half_lbd(
      _mm_unpackhi_epi8(_mm_slli_si128(cur, 1), z), _mm_unpackhi_epi8(cur, z),
      _mm_unpackhi_epi8(shr1_merge_lbd(cur, next), z), eight);
  return _mm_packus_epi16(rl, rh);
}

static AOM_FORCE_INLINE __m128i filt3_vec16_lbd(__m128i cur, __m128i prev,
                                                __m128i next, __m128i z,
                                                __m128i four) {
  const __m128i ae_lo =
      _mm_add_epi16(_mm_unpacklo_epi8(shl2_merge_lbd(cur, prev), z),
                    _mm_unpacklo_epi8(_mm_srli_si128(cur, 2), z));
  const __m128i bcd_lo = _mm_add_epi16(
      _mm_unpacklo_epi8(shl1_merge_lbd(cur, prev), z),
      _mm_add_epi16(_mm_unpacklo_epi8(cur, z),
                    _mm_unpacklo_epi8(_mm_srli_si128(cur, 1), z)));
  const __m128i rl = _mm_srli_epi16(
      _mm_add_epi16(_mm_add_epi16(ae_lo, four), _mm_add_epi16(bcd_lo, bcd_lo)),
      3);
  const __m128i ae_hi =
      _mm_add_epi16(_mm_unpackhi_epi8(_mm_slli_si128(cur, 2), z),
                    _mm_unpackhi_epi8(shr2_merge_lbd(cur, next), z));
  const __m128i bcd_hi = _mm_add_epi16(
      _mm_unpackhi_epi8(_mm_slli_si128(cur, 1), z),
      _mm_add_epi16(_mm_unpackhi_epi8(cur, z),
                    _mm_unpackhi_epi8(shr1_merge_lbd(cur, next), z)));
  const __m128i rh = _mm_srli_epi16(
      _mm_add_epi16(_mm_add_epi16(ae_hi, four), _mm_add_epi16(bcd_hi, bcd_hi)),
      3);
  return _mm_packus_epi16(rl, rh);
}

void av1_filter_intra_edge_from_sse2(uint8_t *dst, const uint8_t *src,
                                     uint8_t corner, int len, int strength) {
  assert(len >= 0 && len <= 128);
  assert(strength >= 0 && strength <= 3);
  if (UNLIKELY(strength == 0 || len <= 0 || (len & 3) != 0)) {
    av1_filter_intra_edge_from_c(dst, src, corner, len, strength);
    return;
  }
  dst[-1] = corner;
  const __m128i z = _mm_setzero_si128();
  const __m128i ones = sse2_all_ones_lbd();

  if (len <= 8) {
    const __m128i v_last = sse2_bcast8_lbd(src[len - 1]);
    const __m128i b =
        (len == 8)
            ? _mm_unpacklo_epi64(_mm_loadl_epi64((const __m128i *)src), v_last)
            : load_tail_padded_lbd(src, 4, v_last);
    const __m128i a = shl1_ins0_lbd(b, corner);
    const __m128i c = _mm_srli_si128(b, 1);
    __m128i out;
    if (strength == 1) {
      out = filt1_vec16_lbd(a, b, c, _mm_sub_epi8(z, ones));
    } else if (strength == 2) {
      const __m128i eight = _mm_slli_epi16(_mm_srli_epi16(ones, 15), 3);
      const __m128i r =
          filt2_half_lbd(_mm_unpacklo_epi8(a, z), _mm_unpacklo_epi8(b, z),
                         _mm_unpacklo_epi8(c, z), eight);
      out = _mm_packus_epi16(r, r);
    } else {
      const __m128i four = _mm_slli_epi16(_mm_srli_epi16(ones, 15), 2);
      const __m128i aa = shl1_ins0_lbd(a, corner);
      const __m128i d = _mm_srli_si128(b, 2);
      const __m128i r =
          filt3_half_lbd(_mm_unpacklo_epi8(aa, z), _mm_unpacklo_epi8(a, z),
                         _mm_unpacklo_epi8(b, z), _mm_unpacklo_epi8(c, z),
                         _mm_unpacklo_epi8(d, z), four);
      out = _mm_packus_epi16(r, r);
    }
    if (len == 8) {
      _mm_storel_epi64((__m128i *)dst, out);
    } else {
      const uint32_t u0 = (uint32_t)_mm_cvtsi128_si32(out);
      memcpy(dst, &u0, 4);
    }
    return;
  }

  if (len <= 16) {
    const __m128i v_last = sse2_bcast8_lbd(src[len - 1]);
    const __m128i b = (len == 16) ? _mm_loadu_si128((const __m128i *)src)
                                  : load_tail_padded_lbd(src, 12, v_last);
    const __m128i a = shl1_ins0_lbd(b, corner);
    const __m128i c = shr1_merge_lbd(b, v_last);
    __m128i out;
    if (strength == 1) {
      out = filt1_vec16_lbd(a, b, c, _mm_sub_epi8(z, ones));
    } else if (strength == 2) {
      const __m128i eight = _mm_slli_epi16(_mm_srli_epi16(ones, 15), 3);
      const __m128i rl =
          filt2_half_lbd(_mm_unpacklo_epi8(a, z), _mm_unpacklo_epi8(b, z),
                         _mm_unpacklo_epi8(c, z), eight);
      const __m128i rh =
          filt2_half_lbd(_mm_unpackhi_epi8(a, z), _mm_unpackhi_epi8(b, z),
                         _mm_unpackhi_epi8(c, z), eight);
      out = _mm_packus_epi16(rl, rh);
    } else {
      const __m128i four = _mm_slli_epi16(_mm_srli_epi16(ones, 15), 2);
      const __m128i aa = shl1_ins0_lbd(a, corner);
      const __m128i d = shr2_merge_lbd(b, v_last);
      const __m128i rl =
          filt3_half_lbd(_mm_unpacklo_epi8(aa, z), _mm_unpacklo_epi8(a, z),
                         _mm_unpacklo_epi8(b, z), _mm_unpacklo_epi8(c, z),
                         _mm_unpacklo_epi8(d, z), four);
      const __m128i rh =
          filt3_half_lbd(_mm_unpackhi_epi8(aa, z), _mm_unpackhi_epi8(a, z),
                         _mm_unpackhi_epi8(b, z), _mm_unpackhi_epi8(c, z),
                         _mm_unpackhi_epi8(d, z), four);
      out = _mm_packus_epi16(rl, rh);
    }
    store_tail_lbd(dst, out, len);
    return;
  }

  __m128i cur = _mm_loadu_si128((const __m128i *)src);
  __m128i prev = sse2_bcast8_lbd(corner);
  int i = 0;
  if (strength == 1) {
    const __m128i one8 = _mm_sub_epi8(z, ones);
    for (; i + 32 <= len; i += 16) {
      const __m128i next = _mm_loadu_si128((const __m128i *)(src + i + 16));
      const __m128i out = filt1_vec16_lbd(shl1_merge_lbd(cur, prev), cur,
                                          shr1_merge_lbd(cur, next), one8);
      _mm_storeu_si128((__m128i *)(dst + i), out);
      prev = cur;
      cur = next;
    }
    const __m128i v_last = sse2_bcast8_lbd(src[len - 1]);
    const int rem = len - i;
    assert(rem >= 16 && rem <= 28);
    if (rem > 16) {
      const int tail = rem - 16;
      const __m128i next = load_tail_padded_lbd(src + i + 16, tail, v_last);
      _mm_storeu_si128((__m128i *)(dst + i),
                       filt1_vec16_lbd(shl1_merge_lbd(cur, prev), cur,
                                       shr1_merge_lbd(cur, next), one8));
      store_tail_lbd(dst + i + 16,
                     filt1_vec16_lbd(shl1_merge_lbd(next, cur), next,
                                     _mm_srli_si128(next, 1), one8),
                     tail);
    } else {
      _mm_storeu_si128((__m128i *)(dst + i),
                       filt1_vec16_lbd(shl1_merge_lbd(cur, prev), cur,
                                       shr1_merge_lbd(cur, v_last), one8));
    }
  } else if (strength == 2) {
    const __m128i eight = _mm_slli_epi16(_mm_srli_epi16(ones, 15), 3);
    for (; i + 32 <= len; i += 16) {
      const __m128i next = _mm_loadu_si128((const __m128i *)(src + i + 16));
      _mm_storeu_si128((__m128i *)(dst + i),
                       filt2_vec16_lbd(cur, prev, next, z, eight));
      prev = cur;
      cur = next;
    }
    const __m128i v_last = sse2_bcast8_lbd(src[len - 1]);
    const int rem = len - i;
    assert(rem >= 16 && rem <= 28);
    if (rem > 16) {
      const int tail = rem - 16;
      const __m128i next = load_tail_padded_lbd(src + i + 16, tail, v_last);
      _mm_storeu_si128((__m128i *)(dst + i),
                       filt2_vec16_lbd(cur, prev, next, z, eight));
      store_tail_lbd(dst + i + 16, filt2_vec16_lbd(next, cur, v_last, z, eight),
                     tail);
    } else {
      _mm_storeu_si128((__m128i *)(dst + i),
                       filt2_vec16_lbd(cur, prev, v_last, z, eight));
    }
  } else {
    const __m128i four = _mm_slli_epi16(_mm_srli_epi16(ones, 15), 2);
    for (; i + 32 <= len; i += 16) {
      const __m128i next = _mm_loadu_si128((const __m128i *)(src + i + 16));
      _mm_storeu_si128((__m128i *)(dst + i),
                       filt3_vec16_lbd(cur, prev, next, z, four));
      prev = cur;
      cur = next;
    }
    const __m128i v_last = sse2_bcast8_lbd(src[len - 1]);
    const int rem = len - i;
    assert(rem >= 16 && rem <= 28);
    if (rem > 16) {
      const int tail = rem - 16;
      const __m128i next = load_tail_padded_lbd(src + i + 16, tail, v_last);
      _mm_storeu_si128((__m128i *)(dst + i),
                       filt3_vec16_lbd(cur, prev, next, z, four));
      store_tail_lbd(dst + i + 16, filt3_vec16_lbd(next, cur, v_last, z, four),
                     tail);
    } else {
      _mm_storeu_si128((__m128i *)(dst + i),
                       filt3_vec16_lbd(cur, prev, v_last, z, four));
    }
  }
}

static AOM_FORCE_INLINE __m128i upsample_half_lbd(__m128i a16, __m128i b16,
                                                  __m128i c16, __m128i d16,
                                                  __m128i eight) {
  const __m128i bc = _mm_add_epi16(b16, c16);
  const __m128i bc9 = _mm_add_epi16(bc, _mm_slli_epi16(bc, 3));
  const __m128i ad = _mm_sub_epi16(eight, _mm_add_epi16(a16, d16));
  return _mm_srai_epi16(_mm_add_epi16(bc9, ad), 4);
}

void av1_upsample_intra_edge_from_sse2(uint8_t *dst, const uint8_t *src,
                                       uint8_t corner, int sz) {
  assert(sz >= 4 && sz <= 16);
  if (UNLIKELY(sz != 4 && sz != 8 && sz != 12 && sz != 16)) {
    av1_upsample_intra_edge_from_c(dst, src, corner, sz);
    return;
  }
  const __m128i z = _mm_setzero_si128();
  const __m128i ones = sse2_all_ones_lbd();
  const __m128i eight = _mm_slli_epi16(_mm_srli_epi16(ones, 15), 3);

  if (sz <= 8) {
    const int tl2 = (int)((uint32_t)corner * 0x0101u);
    __m128i v;
    int last_b;
    if (sz == 4) {
      uint32_t u;
      memcpy(&u, src, 4);
      last_b = (int)(u >> 24);
      const uint32_t pad = (uint32_t)last_b * 0x01010101u;
      v = _mm_unpacklo_epi32(_mm_cvtsi32_si128((int)u),
                             _mm_cvtsi32_si128((int)pad));
    } else {
      v = _mm_loadl_epi64((const __m128i *)src);
      last_b = src[7];
    }
    __m128i ext = _mm_or_si128(_mm_cvtsi32_si128(tl2), _mm_slli_si128(v, 2));
    ext = _mm_insert_epi16(ext, (int16_t)((uint16_t)last_b * 0x0101u), 5);
    const __m128i s16 = upsample_half_lbd(
        _mm_unpacklo_epi8(ext, z), _mm_unpacklo_epi8(_mm_srli_si128(ext, 1), z),
        _mm_unpacklo_epi8(v, z), _mm_unpacklo_epi8(_mm_srli_si128(ext, 3), z),
        eight);
    const __m128i s8 = _mm_packus_epi16(s16, s16);
    const __m128i out = _mm_unpacklo_epi8(s8, v);
    dst[-2] = corner;
    if (sz == 4) {
      _mm_storel_epi64((__m128i *)(dst - 1), out);
    } else {
      _mm_storeu_si128((__m128i *)(dst - 1), out);
    }
    return;
  }

  __m128i c;
  if (sz == 12) {
    uint32_t u2;
    memcpy(&u2, src + 8, 4);
    const uint32_t pad = (u2 >> 24) * 0x01010101u;
    const __m128i lo = _mm_loadl_epi64((const __m128i *)src);
    const __m128i hi = _mm_unpacklo_epi32(_mm_cvtsi32_si128((int)u2),
                                          _mm_cvtsi32_si128((int)pad));
    c = _mm_unpacklo_epi64(lo, hi);
  } else {
    c = _mm_loadu_si128((const __m128i *)src);
  }
  const __m128i b = shl1_ins0_lbd(c, corner);
  const __m128i a = shl1_ins0_lbd(b, corner);
  const __m128i d = _mm_or_si128(_mm_srli_si128(c, 1),
                                 _mm_slli_si128(_mm_srli_si128(c, 15), 15));

  const __m128i s_lo = upsample_half_lbd(
      _mm_unpacklo_epi8(a, z), _mm_unpacklo_epi8(b, z), _mm_unpacklo_epi8(c, z),
      _mm_unpacklo_epi8(d, z), eight);
  const __m128i s_hi = upsample_half_lbd(
      _mm_unpackhi_epi8(a, z), _mm_unpackhi_epi8(b, z), _mm_unpackhi_epi8(c, z),
      _mm_unpackhi_epi8(d, z), eight);
  const __m128i s8 = _mm_packus_epi16(s_lo, s_hi);

  dst[-2] = corner;
  _mm_storeu_si128((__m128i *)(dst - 1), _mm_unpacklo_epi8(s8, c));
  const __m128i out_hi = _mm_unpackhi_epi8(s8, c);
  if (sz == 12) {
    _mm_storel_epi64((__m128i *)(dst + 15), out_hi);
  } else {
    _mm_storeu_si128((__m128i *)(dst + 15), out_hi);
  }
}
