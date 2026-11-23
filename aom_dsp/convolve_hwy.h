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

#ifndef AOM_AOM_DSP_CONVOLVE_HWY_H_
#define AOM_AOM_DSP_CONVOLVE_HWY_H_

#include "config/aom_config.h"

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "aom_dsp/aom_filter.h"
#include "aom_dsp/arm/aom_filter.h"
#include "third_party/highway/hwy/highway.h"

HWY_BEFORE_NAMESPACE();

namespace {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

#if HWY_TARGET == HWY_AVX2 || HWY_TARGET == HWY_AVX3_DL
// Note: The fast paths below rely on x86 Vec256 ReorderDemote2To emitting
// in-lane vpackuswb, and SaturatedAdd is exact because halved-tap positive
// partial sums stay <= 92 * 255 + 16 < INT16_MAX.
inline int8_t HalveTap(int16_t tap) {
  assert(tap % 2 == 0);
  assert(tap >= -256 && tap <= 254);
  return static_cast<int8_t>(tap / 2);
}

template <typename TI16, typename VU8, typename M, typename VC>
HWY_ATTR HWY_INLINE hn::VFromD<TI16> ComputeHoriz4FromShuf(
    TI16 tag16, const VU8 &v, const M &s01, const M &s23, const VC &c23,
    const VC &c45) {
  auto p01 =
      hn::SatWidenMulPairwiseAdd(tag16, hn::TableLookupBytes(v, s01), c23);
  auto p23 =
      hn::SatWidenMulPairwiseAdd(tag16, hn::TableLookupBytes(v, s23), c45);
  return hn::SaturatedAdd(p01, p23);
}

template <typename TI16, typename VU8, typename M, typename VC>
HWY_ATTR HWY_INLINE hn::VFromD<TI16> ComputeHoriz8FromShuf(
    TI16 tag16, const VU8 &v, const M &s01, const M &s23, const M &s45,
    const M &s67, const VC &c01, const VC &c23, const VC &c45, const VC &c67) {
  auto p01 =
      hn::SatWidenMulPairwiseAdd(tag16, hn::TableLookupBytes(v, s01), c01);
  auto p23 =
      hn::SatWidenMulPairwiseAdd(tag16, hn::TableLookupBytes(v, s23), c23);
  auto p45 =
      hn::SatWidenMulPairwiseAdd(tag16, hn::TableLookupBytes(v, s45), c45);
  auto p67 =
      hn::SatWidenMulPairwiseAdd(tag16, hn::TableLookupBytes(v, s67), c67);
  return hn::SaturatedAdd(hn::SaturatedAdd(p01, p23),
                          hn::SaturatedAdd(p45, p67));
}

template <typename TU8_4, typename TU8_8, typename TU8_16, typename TU8_32,
          typename VRes>
HWY_ATTR HWY_INLINE void Store2RowsSub16(TU8_4 u8_4_tag, TU8_8 u8_8_tag,
                                         TU8_16 u8_16_tag, TU8_32 u8_32_tag,
                                         const VRes &res, uint8_t *dst0,
                                         ptrdiff_t dst_stride, int w) {
  assert(w == 4 || w == 8);
  auto packed = hn::ReorderDemote2To(u8_32_tag, res, res);
  auto lo8 = hn::LowerHalf(u8_8_tag, hn::LowerHalf(u8_16_tag, packed));
  auto hi8 = hn::LowerHalf(u8_8_tag, hn::UpperHalf(u8_16_tag, packed));
  if (w == 8) {
    hn::StoreU(lo8, u8_8_tag, dst0);
    hn::StoreU(hi8, u8_8_tag, dst0 + dst_stride);
  } else {
    hn::StoreU(hn::LowerHalf(u8_4_tag, lo8), u8_4_tag, dst0);
    hn::StoreU(hn::LowerHalf(u8_4_tag, hi8), u8_4_tag, dst0 + dst_stride);
  }
}

template <typename TU8_4, typename TU8_8, typename TU8_16, typename VRes>
HWY_ATTR HWY_INLINE void Store1RowSub16(TU8_4 u8_4_tag, TU8_8 u8_8_tag,
                                        TU8_16 u8_16_tag, const VRes &res,
                                        uint8_t *dst, int w) {
  assert(w == 4 || w == 8);
  auto packed = hn::ReorderDemote2To(u8_16_tag, res, res);
  auto lo8 = hn::LowerHalf(u8_8_tag, packed);
  if (w == 8) {
    hn::StoreU(lo8, u8_8_tag, dst);
  } else {
    hn::StoreU(hn::LowerHalf(u8_4_tag, lo8), u8_4_tag, dst);
  }
}

template <typename TU8_8, typename TU8_16, typename V8_4>
HWY_ATTR HWY_INLINE hn::VFromD<TU8_16> MakePair4(TU8_8 u8_8_tag,
                                                 TU8_16 u8_16_tag,
                                                 const V8_4 &a, const V8_4 &b) {
  return hn::ZeroExtendVector(u8_16_tag, hn::Combine(u8_8_tag, b, a));
}

#endif  // HWY_TARGET == HWY_AVX2 || HWY_TARGET == HWY_AVX3_DL

HWY_ATTR inline void ConvolveHoriz2Tap(const uint8_t *src, ptrdiff_t src_stride,
                                       uint8_t *dst, ptrdiff_t dst_stride,
                                       const int16_t *filter_x, int w, int h) {
#if HWY_TARGET == HWY_AVX2 || HWY_TARGET == HWY_AVX3_DL
  assert(h >= 1);
  const bool even_taps = ((filter_x[3] | filter_x[4]) & 1) == 0;
  const bool fast_w = (w == 4 || w == 8 || w == 16 ||
                       (HWY_TARGET == HWY_AVX2 && w >= 32 && w % 32 == 0));

  if (even_taps && fast_w) {
    constexpr hn::CappedTag<uint8_t, 4> u8_4_tag;
    constexpr hn::CappedTag<uint8_t, 8> u8_8_tag;
    constexpr hn::CappedTag<uint8_t, 16> u8_16_tag;
    constexpr hn::CappedTag<uint8_t, 32> u8_32_tag;
    constexpr hn::CappedTag<int8_t, 16> i8_16_tag;
    constexpr hn::CappedTag<int8_t, 32> i8_32_tag;
    constexpr hn::CappedTag<int16_t, 8> i16_8_tag;
    constexpr hn::CappedTag<int16_t, 16> i16_16_tag;

    const auto shuf34_16 = hn::Dup128VecFromValues(
        u8_16_tag, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8);
    const auto shuf34_32 = hn::Combine(u8_32_tag, shuf34_16, shuf34_16);

    const int8_t c3 = HalveTap(filter_x[3]);
    const int8_t c4 = HalveTap(filter_x[4]);
    const auto coeff34_16 =
        hn::Dup128VecFromValues(i8_16_tag, c3, c4, c3, c4, c3, c4, c3, c4, c3,
                                c4, c3, c4, c3, c4, c3, c4);
    const auto coeff34_32 = hn::Combine(i8_32_tag, coeff34_16, coeff34_16);
    const auto round_32 = hn::Set(i16_16_tag, 1 << (FILTER_BITS - 2));
    const auto round_16 = hn::Set(i16_8_tag, 1 << (FILTER_BITS - 2));

    if (w >= 32) {
      for (int y = 0; y < h; ++y) {
        const uint8_t *src_row = src + y * src_stride;
        uint8_t *dst_row = dst + y * dst_stride;
        for (int j = 0; j < w; j += 32) {
          auto p0 = hn::TableLookupBytes(hn::LoadU(u8_32_tag, src_row + j),
                                         shuf34_32);
          auto p8 = hn::TableLookupBytes(hn::LoadU(u8_32_tag, src_row + j + 8),
                                         shuf34_32);
          auto sum0 = hn::SatWidenMulPairwiseAdd(i16_16_tag, p0, coeff34_32);
          auto sum8 = hn::SatWidenMulPairwiseAdd(i16_16_tag, p8, coeff34_32);
          auto res0 =
              hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum0, round_32));
          auto res8 =
              hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum8, round_32));
          hn::StoreU(hn::ReorderDemote2To(u8_32_tag, res0, res8), u8_32_tag,
                     dst_row + j);
        }
      }
    } else if (w == 16) {
      int y = 0;
      for (; y + 1 < h; y += 2) {
        const uint8_t *s0 = src + y * src_stride;
        const uint8_t *s1 = s0 + src_stride;
        auto v0 = hn::Combine(u8_32_tag, hn::LoadU(u8_16_tag, s1),
                              hn::LoadU(u8_16_tag, s0));
        auto v8 = hn::Combine(u8_32_tag, hn::LoadU(u8_16_tag, s1 + 8),
                              hn::LoadU(u8_16_tag, s0 + 8));
        auto sum0 = hn::SatWidenMulPairwiseAdd(
            i16_16_tag, hn::TableLookupBytes(v0, shuf34_32), coeff34_32);
        auto sum8 = hn::SatWidenMulPairwiseAdd(
            i16_16_tag, hn::TableLookupBytes(v8, shuf34_32), coeff34_32);
        auto res0 =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum0, round_32));
        auto res8 =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum8, round_32));
        auto packed = hn::ReorderDemote2To(u8_32_tag, res0, res8);
        uint8_t *d0 = dst + y * dst_stride;
        hn::StoreU(hn::LowerHalf(u8_16_tag, packed), u8_16_tag, d0);
        hn::StoreU(hn::UpperHalf(u8_16_tag, packed), u8_16_tag,
                   d0 + dst_stride);
      }
      if (h & 1) {
        const uint8_t *s0 = src + y * src_stride;
        auto p0 = hn::TableLookupBytes(hn::LoadU(u8_16_tag, s0), shuf34_16);
        auto p8 = hn::TableLookupBytes(hn::LoadU(u8_16_tag, s0 + 8), shuf34_16);
        auto sum0 = hn::SatWidenMulPairwiseAdd(i16_8_tag, p0, coeff34_16);
        auto sum8 = hn::SatWidenMulPairwiseAdd(i16_8_tag, p8, coeff34_16);
        auto res0 =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum0, round_16));
        auto res8 =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum8, round_16));
        hn::StoreU(hn::ReorderDemote2To(u8_16_tag, res0, res8), u8_16_tag,
                   dst + y * dst_stride);
      }
    } else {
      int y = 0;
      for (; y + 1 < h; y += 2) {
        const uint8_t *s0 = src + y * src_stride;
        const uint8_t *s1 = s0 + src_stride;
        auto v0 = hn::Combine(u8_32_tag, hn::LoadU(u8_16_tag, s1),
                              hn::LoadU(u8_16_tag, s0));
        auto sum0 = hn::SatWidenMulPairwiseAdd(
            i16_16_tag, hn::TableLookupBytes(v0, shuf34_32), coeff34_32);
        auto res0 =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum0, round_32));
        Store2RowsSub16(u8_4_tag, u8_8_tag, u8_16_tag, u8_32_tag, res0,
                        dst + y * dst_stride, dst_stride, w);
      }
      if (h & 1) {
        auto p0 = hn::TableLookupBytes(
            hn::LoadU(u8_16_tag, src + y * src_stride), shuf34_16);
        auto sum0 = hn::SatWidenMulPairwiseAdd(i16_8_tag, p0, coeff34_16);
        auto res0 =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum0, round_16));
        Store1RowSub16(u8_4_tag, u8_8_tag, u8_16_tag, res0,
                       dst + y * dst_stride, w);
      }
    }
    return;
  }
#endif  // HWY_TARGET == HWY_AVX2 || HWY_TARGET == HWY_AVX3_DL

  hn::ScalableTag<int16_t> mul_tag;
  hn::Rebind<uint8_t, decltype(mul_tag)> pixel_tag;
  auto filter_0 = hn::Set(mul_tag, filter_x[3]);
  auto filter_1 = hn::Set(mul_tag, filter_x[4]);
  auto vw = hn::Lanes(mul_tag);
  for (int i = 0; i < h; ++i) {
    for (int j = 0; j < w; j += vw) {
      auto src0 = hn::PromoteTo(mul_tag, hn::LoadU(pixel_tag, &src[j]));
      auto src1 = hn::PromoteTo(mul_tag, hn::LoadU(pixel_tag, &src[j + 1]));
      auto mulv = hn::RoundingShiftRight<FILTER_BITS>(src0 * filter_0 +
                                                      src1 * filter_1);
      auto mulv_demoted = hn::DemoteTo(pixel_tag, mulv);
      if (j + static_cast<int>(vw) > w) {
        hn::StoreN(mulv_demoted, pixel_tag, &dst[j], w - j);
      } else {
        hn::StoreU(mulv_demoted, pixel_tag, &dst[j]);
      }
    }
    src += src_stride;
    dst += dst_stride;
  }
}

template <typename D, typename DFilter>
HWY_ATTR HWY_INLINE hn::VFromD<D> Convolve4_8(
    D tag16, DFilter tag_filter, hn::VFromD<D> &s0, hn::VFromD<D> &s1,
    hn::VFromD<D> &s2, hn::VFromD<D> &s3, hn::VFromD<DFilter> &filter) {
  (void)tag_filter;
  auto mul0 = hn::Mul(s0, hn::Set(tag16, hn::ExtractLane(filter, 0)));
  auto mul1 = hn::Mul(s1, hn::Set(tag16, hn::ExtractLane(filter, 1)));
  auto mul2 = hn::Mul(s2, hn::Set(tag16, hn::ExtractLane(filter, 2)));
  auto mul3 = hn::Mul(s3, hn::Set(tag16, hn::ExtractLane(filter, 3)));

  auto res = mul0 + mul1 + mul2 + mul3;
  // Shift (FILTER_BITS - 1) because filter values were halved.
  return hn::RoundingShiftRight<FILTER_BITS - 1>(res);
}

HWY_ATTR inline void ConvolveHoriz4Tap(const uint8_t *src, ptrdiff_t src_stride,
                                       uint8_t *dst, ptrdiff_t dst_stride,
                                       const int16_t *filter_x, int w, int h) {
#if HWY_TARGET == HWY_AVX2 || HWY_TARGET == HWY_AVX3_DL
  assert(h >= 1);
  const bool even_taps =
      ((filter_x[2] | filter_x[3] | filter_x[4] | filter_x[5]) & 1) == 0;
  const bool fast_w = (w == 4 || w == 8 || w == 16 ||
                       (HWY_TARGET == HWY_AVX2 && w >= 32 && w % 32 == 0));

  if (even_taps && fast_w) {
    constexpr hn::CappedTag<uint8_t, 4> u8_4_tag;
    constexpr hn::CappedTag<uint8_t, 8> u8_8_tag;
    constexpr hn::CappedTag<uint8_t, 16> u8_16_tag;
    constexpr hn::CappedTag<uint8_t, 32> u8_32_tag;
    constexpr hn::CappedTag<int8_t, 16> i8_16_tag;
    constexpr hn::CappedTag<int8_t, 32> i8_32_tag;
    constexpr hn::CappedTag<int16_t, 8> i16_8_tag;
    constexpr hn::CappedTag<int16_t, 16> i16_16_tag;

    const auto shuf01_16 = hn::Dup128VecFromValues(
        u8_16_tag, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8);
    const auto shuf23_16 = hn::Dup128VecFromValues(
        u8_16_tag, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10);
    const auto shuf01_32 = hn::Combine(u8_32_tag, shuf01_16, shuf01_16);
    const auto shuf23_32 = hn::Combine(u8_32_tag, shuf23_16, shuf23_16);

    const int8_t c2 = HalveTap(filter_x[2]);
    const int8_t c3 = HalveTap(filter_x[3]);
    const int8_t c4 = HalveTap(filter_x[4]);
    const int8_t c5 = HalveTap(filter_x[5]);
    const auto coeff23_16 =
        hn::Dup128VecFromValues(i8_16_tag, c2, c3, c2, c3, c2, c3, c2, c3, c2,
                                c3, c2, c3, c2, c3, c2, c3);
    const auto coeff45_16 =
        hn::Dup128VecFromValues(i8_16_tag, c4, c5, c4, c5, c4, c5, c4, c5, c4,
                                c5, c4, c5, c4, c5, c4, c5);
    const auto coeff23_32 = hn::Combine(i8_32_tag, coeff23_16, coeff23_16);
    const auto coeff45_32 = hn::Combine(i8_32_tag, coeff45_16, coeff45_16);
    const auto round_32 = hn::Set(i16_16_tag, 1 << (FILTER_BITS - 2));
    const auto round_16 = hn::Set(i16_8_tag, 1 << (FILTER_BITS - 2));

    if (w >= 32) {
      for (int y = 0; y < h; ++y) {
        const uint8_t *src_row = src + y * src_stride;
        uint8_t *dst_row = dst + y * dst_stride;
        for (int j = 0; j < w; j += 32) {
          auto sum0 = ComputeHoriz4FromShuf(
              i16_16_tag, hn::LoadU(u8_32_tag, src_row + j), shuf01_32,
              shuf23_32, coeff23_32, coeff45_32);
          auto sum8 = ComputeHoriz4FromShuf(
              i16_16_tag, hn::LoadU(u8_32_tag, src_row + j + 8), shuf01_32,
              shuf23_32, coeff23_32, coeff45_32);
          auto res0 =
              hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum0, round_32));
          auto res8 =
              hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum8, round_32));
          hn::StoreU(hn::ReorderDemote2To(u8_32_tag, res0, res8), u8_32_tag,
                     dst_row + j);
        }
      }
    } else if (w == 16) {
      int y = 0;
      for (; y + 1 < h; y += 2) {
        const uint8_t *s0 = src + y * src_stride;
        const uint8_t *s1 = s0 + src_stride;
        auto v0 = hn::Combine(u8_32_tag, hn::LoadU(u8_16_tag, s1),
                              hn::LoadU(u8_16_tag, s0));
        auto v8 = hn::Combine(u8_32_tag, hn::LoadU(u8_16_tag, s1 + 8),
                              hn::LoadU(u8_16_tag, s0 + 8));
        auto sum0 = ComputeHoriz4FromShuf(i16_16_tag, v0, shuf01_32, shuf23_32,
                                          coeff23_32, coeff45_32);
        auto sum8 = ComputeHoriz4FromShuf(i16_16_tag, v8, shuf01_32, shuf23_32,
                                          coeff23_32, coeff45_32);
        auto res0 =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum0, round_32));
        auto res8 =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum8, round_32));
        auto packed = hn::ReorderDemote2To(u8_32_tag, res0, res8);
        uint8_t *d0 = dst + y * dst_stride;
        hn::StoreU(hn::LowerHalf(u8_16_tag, packed), u8_16_tag, d0);
        hn::StoreU(hn::UpperHalf(u8_16_tag, packed), u8_16_tag,
                   d0 + dst_stride);
      }
      if (h & 1) {
        const uint8_t *s0 = src + y * src_stride;
        auto sum0 =
            ComputeHoriz4FromShuf(i16_8_tag, hn::LoadU(u8_16_tag, s0),
                                  shuf01_16, shuf23_16, coeff23_16, coeff45_16);
        auto sum8 =
            ComputeHoriz4FromShuf(i16_8_tag, hn::LoadU(u8_16_tag, s0 + 8),
                                  shuf01_16, shuf23_16, coeff23_16, coeff45_16);
        auto res0 =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum0, round_16));
        auto res8 =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum8, round_16));
        hn::StoreU(hn::ReorderDemote2To(u8_16_tag, res0, res8), u8_16_tag,
                   dst + y * dst_stride);
      }
    } else {
      int y = 0;
      for (; y + 1 < h; y += 2) {
        const uint8_t *s0 = src + y * src_stride;
        const uint8_t *s1 = s0 + src_stride;
        auto v0 = hn::Combine(u8_32_tag, hn::LoadU(u8_16_tag, s1),
                              hn::LoadU(u8_16_tag, s0));
        auto sum0 = ComputeHoriz4FromShuf(i16_16_tag, v0, shuf01_32, shuf23_32,
                                          coeff23_32, coeff45_32);
        auto res0 =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum0, round_32));
        Store2RowsSub16(u8_4_tag, u8_8_tag, u8_16_tag, u8_32_tag, res0,
                        dst + y * dst_stride, dst_stride, w);
      }
      if (h & 1) {
        auto sum0 = ComputeHoriz4FromShuf(
            i16_8_tag, hn::LoadU(u8_16_tag, src + y * src_stride), shuf01_16,
            shuf23_16, coeff23_16, coeff45_16);
        auto res0 =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum0, round_16));
        Store1RowSub16(u8_4_tag, u8_8_tag, u8_16_tag, res0,
                       dst + y * dst_stride, w);
      }
    }
    return;
  }
#endif  // HWY_TARGET == HWY_AVX2 || HWY_TARGET == HWY_AVX3_DL

  hn::ScalableTag<int16_t> mul_tag;
  hn::Rebind<uint8_t, decltype(mul_tag)> pixel_tag;
  hn::CappedTag<int16_t, 4> filter_tag;
  auto f_vec = hn::LoadU(filter_tag, filter_x + 2);
  f_vec = hn::ShiftRight<1>(f_vec);
  auto vw = hn::Lanes(mul_tag);
  for (int i = 0; i < h; ++i) {
    for (int j = 0; j < w; j += vw) {
      auto src0 = hn::PromoteTo(mul_tag, hn::LoadU(pixel_tag, &src[j]));
      auto src1 = hn::PromoteTo(mul_tag, hn::LoadU(pixel_tag, &src[j + 1]));
      auto src2 = hn::PromoteTo(mul_tag, hn::LoadU(pixel_tag, &src[j + 2]));
      auto src3 = hn::PromoteTo(mul_tag, hn::LoadU(pixel_tag, &src[j + 3]));
      auto result =
          Convolve4_8(mul_tag, filter_tag, src0, src1, src2, src3, f_vec);
      auto result_demoted = hn::DemoteTo(pixel_tag, result);
      if (j + static_cast<int>(vw) > w) {
        hn::StoreN(result_demoted, pixel_tag, &dst[j], w - j);
      } else {
        hn::StoreU(result_demoted, pixel_tag, &dst[j]);
      }
    }
    src += src_stride;
    dst += dst_stride;
  }
}

template <typename D, typename DFilter>
HWY_ATTR HWY_INLINE hn::VFromD<D> Convolve8_8(
    D tag16, DFilter tag_filter, hn::VFromD<D> &s0, hn::VFromD<D> &s1,
    hn::VFromD<D> &s2, hn::VFromD<D> &s3, hn::VFromD<D> &s4, hn::VFromD<D> &s5,
    hn::VFromD<D> &s6, hn::VFromD<D> &s7, hn::VFromD<DFilter> &filter) {
  (void)tag_filter;
  auto filter_0 = hn::ExtractLane(filter, 0);
  auto filter_1 = hn::ExtractLane(filter, 1);
  auto filter_2 = hn::ExtractLane(filter, 2);
  auto filter_3 = hn::ExtractLane(filter, 3);
  auto filter_4 = hn::ExtractLane(filter, 4);
  auto filter_5 = hn::ExtractLane(filter, 5);
  auto filter_6 = hn::ExtractLane(filter, 6);
  auto filter_7 = hn::ExtractLane(filter, 7);
  auto mul0 = hn::Mul(s0, hn::Set(tag16, filter_0));
  auto mul1 = hn::Mul(s1, hn::Set(tag16, filter_1));
  auto mul2 = hn::Mul(s2, hn::Set(tag16, filter_2));
  auto mul3 = hn::Mul(s3, hn::Set(tag16, filter_3));
  auto mul4 = hn::Mul(s4, hn::Set(tag16, filter_4));
  auto mul5 = hn::Mul(s5, hn::Set(tag16, filter_5));
  auto mul6 = hn::Mul(s6, hn::Set(tag16, filter_6));
  auto mul7 = hn::Mul(s7, hn::Set(tag16, filter_7));

  auto res = mul0 + mul1 + mul2 + mul3 + mul4 + mul5 + mul6 + mul7;
  // Shift (FILTER_BITS - 1) because filter values were halved.
  return hn::RoundingShiftRight<FILTER_BITS - 1>(res);
}

HWY_ATTR inline void ConvolveHoriz8Tap(const uint8_t *src, ptrdiff_t src_stride,
                                       uint8_t *dst, ptrdiff_t dst_stride,
                                       const int16_t *filter_x, int w, int h) {
#if HWY_TARGET == HWY_AVX2 || HWY_TARGET == HWY_AVX3_DL
  assert(h >= 1);
  const bool even_taps =
      (((filter_x[0] & 1) == 0)) && (filter_x[1] % 2 == 0) &&
      ((filter_x[2] | filter_x[3] | filter_x[4] | filter_x[5]) & 1) == 0 &&
      (filter_x[6] % 2 == 0) && (filter_x[7] % 2 == 0);
  const bool fast_w = (w == 4 || w == 8 || w == 16 ||
                       (HWY_TARGET == HWY_AVX2 && w >= 32 && w % 32 == 0));

  if (even_taps && fast_w) {
    constexpr hn::CappedTag<uint8_t, 4> u8_4_tag;
    constexpr hn::CappedTag<uint8_t, 8> u8_8_tag;
    constexpr hn::CappedTag<uint8_t, 16> u8_16_tag;
    constexpr hn::CappedTag<uint8_t, 32> u8_32_tag;
    constexpr hn::CappedTag<int8_t, 16> i8_16_tag;
    constexpr hn::CappedTag<int8_t, 32> i8_32_tag;
    constexpr hn::CappedTag<int16_t, 8> i16_8_tag;
    constexpr hn::CappedTag<int16_t, 16> i16_16_tag;

    const auto shuf01_16 = hn::Dup128VecFromValues(
        u8_16_tag, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8);
    const auto shuf23_16 = hn::Dup128VecFromValues(
        u8_16_tag, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10);
    const auto shuf45_16 = hn::Dup128VecFromValues(
        u8_16_tag, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12);
    const auto shuf67_16 = hn::Dup128VecFromValues(
        u8_16_tag, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14);
    const auto shuf01_32 = hn::Combine(u8_32_tag, shuf01_16, shuf01_16);
    const auto shuf23_32 = hn::Combine(u8_32_tag, shuf23_16, shuf23_16);
    const auto shuf45_32 = hn::Combine(u8_32_tag, shuf45_16, shuf45_16);
    const auto shuf67_32 = hn::Combine(u8_32_tag, shuf67_16, shuf67_16);

    const int8_t c0 = HalveTap(filter_x[0]);
    const int8_t c1 = HalveTap(filter_x[1]);
    const int8_t c2 = HalveTap(filter_x[2]);
    const int8_t c3 = HalveTap(filter_x[3]);
    const int8_t c4 = HalveTap(filter_x[4]);
    const int8_t c5 = HalveTap(filter_x[5]);
    const int8_t c6 = HalveTap(filter_x[6]);
    const int8_t c7 = HalveTap(filter_x[7]);

    const auto coeff01_16 =
        hn::Dup128VecFromValues(i8_16_tag, c0, c1, c0, c1, c0, c1, c0, c1, c0,
                                c1, c0, c1, c0, c1, c0, c1);
    const auto coeff23_16 =
        hn::Dup128VecFromValues(i8_16_tag, c2, c3, c2, c3, c2, c3, c2, c3, c2,
                                c3, c2, c3, c2, c3, c2, c3);
    const auto coeff45_16 =
        hn::Dup128VecFromValues(i8_16_tag, c4, c5, c4, c5, c4, c5, c4, c5, c4,
                                c5, c4, c5, c4, c5, c4, c5);
    const auto coeff67_16 =
        hn::Dup128VecFromValues(i8_16_tag, c6, c7, c6, c7, c6, c7, c6, c7, c6,
                                c7, c6, c7, c6, c7, c6, c7);
    const auto coeff01_32 = hn::Combine(i8_32_tag, coeff01_16, coeff01_16);
    const auto coeff23_32 = hn::Combine(i8_32_tag, coeff23_16, coeff23_16);
    const auto coeff45_32 = hn::Combine(i8_32_tag, coeff45_16, coeff45_16);
    const auto coeff67_32 = hn::Combine(i8_32_tag, coeff67_16, coeff67_16);
    const auto round_32 = hn::Set(i16_16_tag, 1 << (FILTER_BITS - 2));
    const auto round_16 = hn::Set(i16_8_tag, 1 << (FILTER_BITS - 2));

    if (w >= 32) {
      for (int y = 0; y < h; ++y) {
        const uint8_t *src_row = src + y * src_stride;
        uint8_t *dst_row = dst + y * dst_stride;
        for (int j = 0; j < w; j += 32) {
          auto sum0 = ComputeHoriz8FromShuf(
              i16_16_tag, hn::LoadU(u8_32_tag, src_row + j), shuf01_32,
              shuf23_32, shuf45_32, shuf67_32, coeff01_32, coeff23_32,
              coeff45_32, coeff67_32);
          auto sum8 = ComputeHoriz8FromShuf(
              i16_16_tag, hn::LoadU(u8_32_tag, src_row + j + 8), shuf01_32,
              shuf23_32, shuf45_32, shuf67_32, coeff01_32, coeff23_32,
              coeff45_32, coeff67_32);
          auto res0 =
              hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum0, round_32));
          auto res8 =
              hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum8, round_32));
          hn::StoreU(hn::ReorderDemote2To(u8_32_tag, res0, res8), u8_32_tag,
                     dst_row + j);
        }
      }
    } else if (w == 16) {
      int y = 0;
      for (; y + 1 < h; y += 2) {
        const uint8_t *s0 = src + y * src_stride;
        const uint8_t *s1 = s0 + src_stride;
        auto v0 = hn::Combine(u8_32_tag, hn::LoadU(u8_16_tag, s1),
                              hn::LoadU(u8_16_tag, s0));
        auto v8 = hn::Combine(u8_32_tag, hn::LoadU(u8_16_tag, s1 + 8),
                              hn::LoadU(u8_16_tag, s0 + 8));
        auto sum0 = ComputeHoriz8FromShuf(i16_16_tag, v0, shuf01_32, shuf23_32,
                                          shuf45_32, shuf67_32, coeff01_32,
                                          coeff23_32, coeff45_32, coeff67_32);
        auto sum8 = ComputeHoriz8FromShuf(i16_16_tag, v8, shuf01_32, shuf23_32,
                                          shuf45_32, shuf67_32, coeff01_32,
                                          coeff23_32, coeff45_32, coeff67_32);
        auto res0 =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum0, round_32));
        auto res8 =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum8, round_32));
        auto packed = hn::ReorderDemote2To(u8_32_tag, res0, res8);
        uint8_t *d0 = dst + y * dst_stride;
        hn::StoreU(hn::LowerHalf(u8_16_tag, packed), u8_16_tag, d0);
        hn::StoreU(hn::UpperHalf(u8_16_tag, packed), u8_16_tag,
                   d0 + dst_stride);
      }
      if (h & 1) {
        const uint8_t *s0 = src + y * src_stride;
        auto sum0 = ComputeHoriz8FromShuf(i16_8_tag, hn::LoadU(u8_16_tag, s0),
                                          shuf01_16, shuf23_16, shuf45_16,
                                          shuf67_16, coeff01_16, coeff23_16,
                                          coeff45_16, coeff67_16);
        auto sum8 = ComputeHoriz8FromShuf(
            i16_8_tag, hn::LoadU(u8_16_tag, s0 + 8), shuf01_16, shuf23_16,
            shuf45_16, shuf67_16, coeff01_16, coeff23_16, coeff45_16,
            coeff67_16);
        auto res0 =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum0, round_16));
        auto res8 =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum8, round_16));
        hn::StoreU(hn::ReorderDemote2To(u8_16_tag, res0, res8), u8_16_tag,
                   dst + y * dst_stride);
      }
    } else {
      int y = 0;
      for (; y + 1 < h; y += 2) {
        const uint8_t *s0 = src + y * src_stride;
        const uint8_t *s1 = s0 + src_stride;
        auto v0 = hn::Combine(u8_32_tag, hn::LoadU(u8_16_tag, s1),
                              hn::LoadU(u8_16_tag, s0));
        auto sum0 = ComputeHoriz8FromShuf(i16_16_tag, v0, shuf01_32, shuf23_32,
                                          shuf45_32, shuf67_32, coeff01_32,
                                          coeff23_32, coeff45_32, coeff67_32);
        auto res0 =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum0, round_32));
        Store2RowsSub16(u8_4_tag, u8_8_tag, u8_16_tag, u8_32_tag, res0,
                        dst + y * dst_stride, dst_stride, w);
      }
      if (h & 1) {
        auto sum0 = ComputeHoriz8FromShuf(
            i16_8_tag, hn::LoadU(u8_16_tag, src + y * src_stride), shuf01_16,
            shuf23_16, shuf45_16, shuf67_16, coeff01_16, coeff23_16, coeff45_16,
            coeff67_16);
        auto res0 =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum0, round_16));
        Store1RowSub16(u8_4_tag, u8_8_tag, u8_16_tag, res0,
                       dst + y * dst_stride, w);
      }
    }
    return;
  }
#endif  // HWY_TARGET == HWY_AVX2 || HWY_TARGET == HWY_AVX3_DL

  hn::CappedTag<int16_t, 8> filter_tag;
  auto f_vec = hn::LoadU(filter_tag, filter_x);
  f_vec = hn::ShiftRight<1>(f_vec);
  hn::ScalableTag<int16_t> mul_tag;
  hn::Rebind<uint8_t, decltype(mul_tag)> pixel_tag;
  auto vw = hn::Lanes(mul_tag);
  for (int i = 0; i < h; ++i) {
    for (int j = 0; j < w; j += vw) {
      auto s0 = hn::LoadU(pixel_tag, &src[j]);
      auto s1 = hn::LoadU(pixel_tag, &src[j + 1]);
      auto s2 = hn::LoadU(pixel_tag, &src[j + 2]);
      auto s3 = hn::LoadU(pixel_tag, &src[j + 3]);
      auto s4 = hn::LoadU(pixel_tag, &src[j + 4]);
      auto s5 = hn::LoadU(pixel_tag, &src[j + 5]);
      auto s6 = hn::LoadU(pixel_tag, &src[j + 6]);
      auto s7 = hn::LoadU(pixel_tag, &src[j + 7]);
      auto src0 = hn::PromoteTo(mul_tag, s0);
      auto src1 = hn::PromoteTo(mul_tag, s1);
      auto src2 = hn::PromoteTo(mul_tag, s2);
      auto src3 = hn::PromoteTo(mul_tag, s3);
      auto src4 = hn::PromoteTo(mul_tag, s4);
      auto src5 = hn::PromoteTo(mul_tag, s5);
      auto src6 = hn::PromoteTo(mul_tag, s6);
      auto src7 = hn::PromoteTo(mul_tag, s7);
      auto result = Convolve8_8(mul_tag, filter_tag, src0, src1, src2, src3,
                                src4, src5, src6, src7, f_vec);
      auto result_demoted = hn::DemoteTo(pixel_tag, result);
      if (j + static_cast<int>(vw) > w) {
        hn::StoreN(result_demoted, pixel_tag, &dst[j], w - j);
      } else {
        hn::StoreU(result_demoted, pixel_tag, &dst[j]);
      }
    }
    src += src_stride;
    dst += dst_stride;
  }
}

HWY_ATTR inline void ConvolveVert2Tap(const uint8_t *src, ptrdiff_t src_stride,
                                      uint8_t *dst, ptrdiff_t dst_stride,
                                      const int16_t *filter_y, int w, int h) {
#if HWY_TARGET == HWY_AVX2 || HWY_TARGET == HWY_AVX3_DL
  assert(h >= 1);
  const bool even_taps = ((filter_y[3] | filter_y[4]) & 1) == 0;
  const bool fast_w = (HWY_TARGET == HWY_AVX2 && w >= 32 && w % 32 == 0) ||
                      ((w == 4 || w == 8 || w == 16) && h >= 2 && (h & 1) == 0);

  if (even_taps && fast_w) {
    constexpr hn::CappedTag<uint8_t, 4> u8_4_tag;
    constexpr hn::CappedTag<uint8_t, 8> u8_8_tag;
    constexpr hn::CappedTag<uint8_t, 16> u8_16_tag;
    constexpr hn::CappedTag<uint8_t, 32> u8_32_tag;
    constexpr hn::CappedTag<int8_t, 16> i8_16_tag;
    constexpr hn::CappedTag<int8_t, 32> i8_32_tag;
    constexpr hn::CappedTag<int16_t, 8> i16_8_tag;
    constexpr hn::CappedTag<int16_t, 16> i16_16_tag;

    const int8_t c3 = HalveTap(filter_y[3]);
    const int8_t c4 = HalveTap(filter_y[4]);
    const auto coeff34_16 =
        hn::Dup128VecFromValues(i8_16_tag, c3, c4, c3, c4, c3, c4, c3, c4, c3,
                                c4, c3, c4, c3, c4, c3, c4);
    const auto coeff34_32 = hn::Combine(i8_32_tag, coeff34_16, coeff34_16);
    const auto round_32 = hn::Set(i16_16_tag, 1 << (FILTER_BITS - 2));
    const auto round_16 = hn::Set(i16_8_tag, 1 << (FILTER_BITS - 2));

    if (w >= 32) {
      for (int x = 0; x < w; x += 32) {
        const uint8_t *s = src + x;
        uint8_t *d = dst + x;
        auto r0 = hn::LoadU(u8_32_tag, s);
        for (int y = 0; y < h; ++y) {
          auto r1 = hn::LoadU(u8_32_tag, s + (y + 1) * src_stride);
          auto s_lo = hn::SatWidenMulPairwiseAdd(
              i16_16_tag, hn::InterleaveLower(u8_32_tag, r0, r1), coeff34_32);
          auto s_hi = hn::SatWidenMulPairwiseAdd(
              i16_16_tag, hn::InterleaveUpper(u8_32_tag, r0, r1), coeff34_32);
          auto res_lo =
              hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(s_lo, round_32));
          auto res_hi =
              hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(s_hi, round_32));
          hn::StoreU(hn::ReorderDemote2To(u8_32_tag, res_lo, res_hi), u8_32_tag,
                     d + y * dst_stride);
          r0 = r1;
        }
      }
    } else if (w == 16) {
      auto r0 = hn::LoadU(u8_16_tag, src);
      int y = 0;
      for (; y + 1 < h; y += 2) {
        auto r1 = hn::LoadU(u8_16_tag, src + (y + 1) * src_stride);
        auto r2 = hn::LoadU(u8_16_tag, src + (y + 2) * src_stride);
        auto a = hn::Combine(u8_32_tag, r1, r0);
        auto b = hn::Combine(u8_32_tag, r2, r1);
        auto s_lo = hn::SatWidenMulPairwiseAdd(
            i16_16_tag, hn::InterleaveLower(u8_32_tag, a, b), coeff34_32);
        auto s_hi = hn::SatWidenMulPairwiseAdd(
            i16_16_tag, hn::InterleaveUpper(u8_32_tag, a, b), coeff34_32);
        auto res_lo =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(s_lo, round_32));
        auto res_hi =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(s_hi, round_32));
        auto packed = hn::ReorderDemote2To(u8_32_tag, res_lo, res_hi);
        uint8_t *d0 = dst + y * dst_stride;
        hn::StoreU(hn::LowerHalf(u8_16_tag, packed), u8_16_tag, d0);
        hn::StoreU(hn::UpperHalf(u8_16_tag, packed), u8_16_tag,
                   d0 + dst_stride);
        r0 = r2;
      }
    } else if (w == 8) {
      auto r0 = hn::ZeroExtendVector(u8_16_tag, hn::LoadU(u8_8_tag, src));
      int y = 0;
      for (; y + 1 < h; y += 2) {
        auto r1 = hn::ZeroExtendVector(
            u8_16_tag, hn::LoadU(u8_8_tag, src + (y + 1) * src_stride));
        auto r2 = hn::ZeroExtendVector(
            u8_16_tag, hn::LoadU(u8_8_tag, src + (y + 2) * src_stride));
        auto p = hn::InterleaveLower(u8_32_tag, hn::Combine(u8_32_tag, r1, r0),
                                     hn::Combine(u8_32_tag, r2, r1));
        auto sum = hn::SatWidenMulPairwiseAdd(i16_16_tag, p, coeff34_32);
        auto res =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum, round_32));
        Store2RowsSub16(u8_4_tag, u8_8_tag, u8_16_tag, u8_32_tag, res,
                        dst + y * dst_stride, dst_stride, 8);
        r0 = r2;
      }
    } else {
      auto r0 = hn::LoadU(u8_4_tag, src);
      int y = 0;
      for (; y + 1 < h; y += 2) {
        auto r1 = hn::LoadU(u8_4_tag, src + (y + 1) * src_stride);
        auto r2 = hn::LoadU(u8_4_tag, src + (y + 2) * src_stride);
        auto p = hn::InterleaveLower(u8_16_tag,
                                     MakePair4(u8_8_tag, u8_16_tag, r0, r1),
                                     MakePair4(u8_8_tag, u8_16_tag, r1, r2));
        auto sum = hn::SatWidenMulPairwiseAdd(i16_8_tag, p, coeff34_16);
        auto res =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum, round_16));
        auto lo8 =
            hn::LowerHalf(u8_8_tag, hn::ReorderDemote2To(u8_16_tag, res, res));
        uint8_t *d0 = dst + y * dst_stride;
        hn::StoreU(hn::LowerHalf(u8_4_tag, lo8), u8_4_tag, d0);
        hn::StoreU(hn::UpperHalf(u8_4_tag, lo8), u8_4_tag, d0 + dst_stride);
        r0 = r2;
      }
    }
    return;
  }
#endif  // HWY_TARGET == HWY_AVX2 || HWY_TARGET == HWY_AVX3_DL

  hn::ScalableTag<int16_t> mul_tag;
  hn::Rebind<uint8_t, decltype(mul_tag)> p_tag;
  auto f0_s = hn::Set(mul_tag, filter_y[3]);
  auto f1_s = hn::Set(mul_tag, filter_y[4]);
  auto round_offset_s = hn::Set(mul_tag, 1 << (FILTER_BITS - 1));
  auto vw = hn::Lanes(mul_tag);
  for (int x = 0; x < w; x += vw) {
    const bool partial = x + static_cast<int>(vw) > w;
    const size_t valid = static_cast<size_t>(w - x);
    auto s0 = hn::PromoteTo(mul_tag, (partial ? hn::LoadN(p_tag, src + x, valid)
                                              : hn::LoadU(p_tag, src + x)));
    for (int y = 0; y < h; ++y) {
      auto s1 = hn::PromoteTo(
          mul_tag,
          (partial ? hn::LoadN(p_tag, src + x + (y + 1) * src_stride, valid)
                   : hn::LoadU(p_tag, src + x + (y + 1) * src_stride)));
      auto res =
          hn::ShiftRight<FILTER_BITS>(s0 * f0_s + s1 * f1_s + round_offset_s);
      auto res_demoted = hn::DemoteTo(p_tag, res);
      if (x + static_cast<int>(vw) > w) {
        hn::StoreN(res_demoted, p_tag, dst + x + y * dst_stride, w - x);
      } else {
        hn::StoreU(res_demoted, p_tag, dst + x + y * dst_stride);
      }
      s0 = s1;
    }
  }
}

HWY_ATTR inline void ConvolveVert4Tap(const uint8_t *src, ptrdiff_t src_stride,
                                      uint8_t *dst, ptrdiff_t dst_stride,
                                      const int16_t *filter_y, int w, int h) {
#if HWY_TARGET == HWY_AVX2 || HWY_TARGET == HWY_AVX3_DL
  assert(h >= 1);
  const bool even_taps =
      ((filter_y[2] | filter_y[3] | filter_y[4] | filter_y[5]) & 1) == 0;
  const bool fast_w = (HWY_TARGET == HWY_AVX2 && w >= 32 && w % 32 == 0) ||
                      ((w == 4 || w == 8 || w == 16) && h >= 2 && (h & 1) == 0);

  if (even_taps && fast_w) {
    constexpr hn::CappedTag<uint8_t, 4> u8_4_tag;
    constexpr hn::CappedTag<uint8_t, 8> u8_8_tag;
    constexpr hn::CappedTag<uint8_t, 16> u8_16_tag;
    constexpr hn::CappedTag<uint8_t, 32> u8_32_tag;
    constexpr hn::CappedTag<int8_t, 16> i8_16_tag;
    constexpr hn::CappedTag<int8_t, 32> i8_32_tag;
    constexpr hn::CappedTag<int16_t, 8> i16_8_tag;
    constexpr hn::CappedTag<int16_t, 16> i16_16_tag;

    const int8_t c2 = HalveTap(filter_y[2]);
    const int8_t c3 = HalveTap(filter_y[3]);
    const int8_t c4 = HalveTap(filter_y[4]);
    const int8_t c5 = HalveTap(filter_y[5]);
    const auto coeff23_16 =
        hn::Dup128VecFromValues(i8_16_tag, c2, c3, c2, c3, c2, c3, c2, c3, c2,
                                c3, c2, c3, c2, c3, c2, c3);
    const auto coeff45_16 =
        hn::Dup128VecFromValues(i8_16_tag, c4, c5, c4, c5, c4, c5, c4, c5, c4,
                                c5, c4, c5, c4, c5, c4, c5);
    const auto coeff23_32 = hn::Combine(i8_32_tag, coeff23_16, coeff23_16);
    const auto coeff45_32 = hn::Combine(i8_32_tag, coeff45_16, coeff45_16);
    const auto round_32 = hn::Set(i16_16_tag, 1 << (FILTER_BITS - 2));
    const auto round_16 = hn::Set(i16_8_tag, 1 << (FILTER_BITS - 2));

    if (w >= 32) {
      for (int x = 0; x < w; x += 32) {
        const uint8_t *s = src + x;
        uint8_t *d = dst + x;
        auto r0 = hn::LoadU(u8_32_tag, s + 0 * src_stride);
        auto r1 = hn::LoadU(u8_32_tag, s + 1 * src_stride);
        auto r2 = hn::LoadU(u8_32_tag, s + 2 * src_stride);
        for (int y = 0; y < h; ++y) {
          auto s01_lo = hn::SatWidenMulPairwiseAdd(
              i16_16_tag, hn::InterleaveLower(u8_32_tag, r0, r1), coeff23_32);
          auto s01_hi = hn::SatWidenMulPairwiseAdd(
              i16_16_tag, hn::InterleaveUpper(u8_32_tag, r0, r1), coeff23_32);
          auto r3 = hn::LoadU(u8_32_tag, s + (y + 3) * src_stride);
          auto s23_lo = hn::SatWidenMulPairwiseAdd(
              i16_16_tag, hn::InterleaveLower(u8_32_tag, r2, r3), coeff45_32);
          auto s23_hi = hn::SatWidenMulPairwiseAdd(
              i16_16_tag, hn::InterleaveUpper(u8_32_tag, r2, r3), coeff45_32);
          auto res_lo = hn::ShiftRight<FILTER_BITS - 1>(
              hn::SaturatedAdd(hn::SaturatedAdd(s01_lo, s23_lo), round_32));
          auto res_hi = hn::ShiftRight<FILTER_BITS - 1>(
              hn::SaturatedAdd(hn::SaturatedAdd(s01_hi, s23_hi), round_32));
          hn::StoreU(hn::ReorderDemote2To(u8_32_tag, res_lo, res_hi), u8_32_tag,
                     d + y * dst_stride);
          r0 = r1;
          r1 = r2;
          r2 = r3;
        }
      }
    } else if (w == 16) {
      auto r0 = hn::LoadU(u8_16_tag, src + 0 * src_stride);
      auto r1 = hn::LoadU(u8_16_tag, src + 1 * src_stride);
      auto r2 = hn::LoadU(u8_16_tag, src + 2 * src_stride);
      int y = 0;
      for (; y + 1 < h; y += 2) {
        auto a0 = hn::Combine(u8_32_tag, r1, r0);
        auto b0 = hn::Combine(u8_32_tag, r2, r1);
        auto s01_lo = hn::SatWidenMulPairwiseAdd(
            i16_16_tag, hn::InterleaveLower(u8_32_tag, a0, b0), coeff23_32);
        auto s01_hi = hn::SatWidenMulPairwiseAdd(
            i16_16_tag, hn::InterleaveUpper(u8_32_tag, a0, b0), coeff23_32);
        auto r3 = hn::LoadU(u8_16_tag, src + (y + 3) * src_stride);
        auto r4 = hn::LoadU(u8_16_tag, src + (y + 4) * src_stride);
        auto a2 = hn::Combine(u8_32_tag, r3, r2);
        auto b2 = hn::Combine(u8_32_tag, r4, r3);
        auto s23_lo = hn::SatWidenMulPairwiseAdd(
            i16_16_tag, hn::InterleaveLower(u8_32_tag, a2, b2), coeff45_32);
        auto s23_hi = hn::SatWidenMulPairwiseAdd(
            i16_16_tag, hn::InterleaveUpper(u8_32_tag, a2, b2), coeff45_32);
        auto res_lo = hn::ShiftRight<FILTER_BITS - 1>(
            hn::SaturatedAdd(hn::SaturatedAdd(s01_lo, s23_lo), round_32));
        auto res_hi = hn::ShiftRight<FILTER_BITS - 1>(
            hn::SaturatedAdd(hn::SaturatedAdd(s01_hi, s23_hi), round_32));
        auto packed = hn::ReorderDemote2To(u8_32_tag, res_lo, res_hi);
        uint8_t *d0 = dst + y * dst_stride;
        hn::StoreU(hn::LowerHalf(u8_16_tag, packed), u8_16_tag, d0);
        hn::StoreU(hn::UpperHalf(u8_16_tag, packed), u8_16_tag,
                   d0 + dst_stride);
        r0 = r2;
        r1 = r3;
        r2 = r4;
      }
    } else if (w == 8) {
      auto r0 = hn::ZeroExtendVector(u8_16_tag,
                                     hn::LoadU(u8_8_tag, src + 0 * src_stride));
      auto r1 = hn::ZeroExtendVector(u8_16_tag,
                                     hn::LoadU(u8_8_tag, src + 1 * src_stride));
      auto r2 = hn::ZeroExtendVector(u8_16_tag,
                                     hn::LoadU(u8_8_tag, src + 2 * src_stride));
      int y = 0;
      for (; y + 1 < h; y += 2) {
        auto s01 = hn::SatWidenMulPairwiseAdd(
            i16_16_tag,
            hn::InterleaveLower(u8_32_tag, hn::Combine(u8_32_tag, r1, r0),
                                hn::Combine(u8_32_tag, r2, r1)),
            coeff23_32);
        auto r3 = hn::ZeroExtendVector(
            u8_16_tag, hn::LoadU(u8_8_tag, src + (y + 3) * src_stride));
        auto r4 = hn::ZeroExtendVector(
            u8_16_tag, hn::LoadU(u8_8_tag, src + (y + 4) * src_stride));
        auto s23 = hn::SatWidenMulPairwiseAdd(
            i16_16_tag,
            hn::InterleaveLower(u8_32_tag, hn::Combine(u8_32_tag, r3, r2),
                                hn::Combine(u8_32_tag, r4, r3)),
            coeff45_32);
        auto res = hn::ShiftRight<FILTER_BITS - 1>(
            hn::SaturatedAdd(hn::SaturatedAdd(s01, s23), round_32));
        Store2RowsSub16(u8_4_tag, u8_8_tag, u8_16_tag, u8_32_tag, res,
                        dst + y * dst_stride, dst_stride, 8);
        r0 = r2;
        r1 = r3;
        r2 = r4;
      }
    } else {
      auto r0 = hn::LoadU(u8_4_tag, src + 0 * src_stride);
      auto r1 = hn::LoadU(u8_4_tag, src + 1 * src_stride);
      auto r2 = hn::LoadU(u8_4_tag, src + 2 * src_stride);
      int y = 0;
      for (; y + 1 < h; y += 2) {
        auto s01 = hn::SatWidenMulPairwiseAdd(
            i16_8_tag,
            hn::InterleaveLower(u8_16_tag,
                                MakePair4(u8_8_tag, u8_16_tag, r0, r1),
                                MakePair4(u8_8_tag, u8_16_tag, r1, r2)),
            coeff23_16);
        auto r3 = hn::LoadU(u8_4_tag, src + (y + 3) * src_stride);
        auto r4 = hn::LoadU(u8_4_tag, src + (y + 4) * src_stride);
        auto s23 = hn::SatWidenMulPairwiseAdd(
            i16_8_tag,
            hn::InterleaveLower(u8_16_tag,
                                MakePair4(u8_8_tag, u8_16_tag, r2, r3),
                                MakePair4(u8_8_tag, u8_16_tag, r3, r4)),
            coeff45_16);
        auto res = hn::ShiftRight<FILTER_BITS - 1>(
            hn::SaturatedAdd(hn::SaturatedAdd(s01, s23), round_16));
        auto lo8 =
            hn::LowerHalf(u8_8_tag, hn::ReorderDemote2To(u8_16_tag, res, res));
        uint8_t *d0 = dst + y * dst_stride;
        hn::StoreU(hn::LowerHalf(u8_4_tag, lo8), u8_4_tag, d0);
        hn::StoreU(hn::UpperHalf(u8_4_tag, lo8), u8_4_tag, d0 + dst_stride);
        r0 = r2;
        r1 = r3;
        r2 = r4;
      }
    }
    return;
  }
#endif  // HWY_TARGET == HWY_AVX2 || HWY_TARGET == HWY_AVX3_DL

  hn::ScalableTag<int16_t> mul_tag;
  hn::Rebind<uint8_t, decltype(mul_tag)> p_tag;
  auto f0_s = hn::Set(mul_tag, filter_y[2] >> 1);
  auto f1_s = hn::Set(mul_tag, filter_y[3] >> 1);
  auto f2_s = hn::Set(mul_tag, filter_y[4] >> 1);
  auto f3_s = hn::Set(mul_tag, filter_y[5] >> 1);
  auto round_offset_s = hn::Set(mul_tag, 1 << (FILTER_BITS - 2));
  auto vw = hn::Lanes(mul_tag);
  for (int x = 0; x < w; x += vw) {
    const bool partial = x + static_cast<int>(vw) > w;
    const size_t valid = static_cast<size_t>(w - x);
    auto s0 = hn::PromoteTo(mul_tag, (partial ? hn::LoadN(p_tag, src + x, valid)
                                              : hn::LoadU(p_tag, src + x)));
    auto s1 = hn::PromoteTo(
        mul_tag, (partial ? hn::LoadN(p_tag, src + x + 1 * src_stride, valid)
                          : hn::LoadU(p_tag, src + x + 1 * src_stride)));
    auto s2 = hn::PromoteTo(
        mul_tag, (partial ? hn::LoadN(p_tag, src + x + 2 * src_stride, valid)
                          : hn::LoadU(p_tag, src + x + 2 * src_stride)));
    for (int y = 0; y < h; ++y) {
      auto s3 = hn::PromoteTo(
          mul_tag,
          (partial ? hn::LoadN(p_tag, src + x + (y + 3) * src_stride, valid)
                   : hn::LoadU(p_tag, src + x + (y + 3) * src_stride)));
      auto res = hn::ShiftRight<FILTER_BITS - 1>(
          s0 * f0_s + s1 * f1_s + s2 * f2_s + s3 * f3_s + round_offset_s);
      auto res_demoted = hn::DemoteTo(p_tag, res);
      if (x + static_cast<int>(vw) > w) {
        hn::StoreN(res_demoted, p_tag, dst + x + y * dst_stride, w - x);
      } else {
        hn::StoreU(res_demoted, p_tag, dst + x + y * dst_stride);
      }
      s0 = s1;
      s1 = s2;
      s2 = s3;
    }
  }
}

HWY_ATTR inline void ConvolveVert8Tap(const uint8_t *src, ptrdiff_t src_stride,
                                      uint8_t *dst, ptrdiff_t dst_stride,
                                      const int16_t *filter_y, int w, int h) {
#if HWY_TARGET == HWY_AVX2 || HWY_TARGET == HWY_AVX3_DL
  assert(h >= 1);
  const bool even_taps =
      (((filter_y[0] & 1) == 0)) && (filter_y[1] % 2 == 0) &&
      ((filter_y[2] | filter_y[3] | filter_y[4] | filter_y[5]) & 1) == 0 &&
      (filter_y[6] % 2 == 0) && (filter_y[7] % 2 == 0);
  const bool fast_w = (HWY_TARGET == HWY_AVX2 && w >= 32 && w % 32 == 0) ||
                      ((w == 4 || w == 8 || w == 16) && h >= 2 && (h & 1) == 0);

  if (even_taps && fast_w) {
    constexpr hn::CappedTag<uint8_t, 4> u8_4_tag;
    constexpr hn::CappedTag<uint8_t, 8> u8_8_tag;
    constexpr hn::CappedTag<uint8_t, 16> u8_16_tag;
    constexpr hn::CappedTag<uint8_t, 32> u8_32_tag;
    constexpr hn::CappedTag<int8_t, 16> i8_16_tag;
    constexpr hn::CappedTag<int8_t, 32> i8_32_tag;
    constexpr hn::CappedTag<int16_t, 8> i16_8_tag;
    constexpr hn::CappedTag<int16_t, 16> i16_16_tag;

    const int8_t c0 = HalveTap(filter_y[0]);
    const int8_t c1 = HalveTap(filter_y[1]);
    const int8_t c2 = HalveTap(filter_y[2]);
    const int8_t c3 = HalveTap(filter_y[3]);
    const int8_t c4 = HalveTap(filter_y[4]);
    const int8_t c5 = HalveTap(filter_y[5]);
    const int8_t c6 = HalveTap(filter_y[6]);
    const int8_t c7 = HalveTap(filter_y[7]);

    const auto coeff01_16 =
        hn::Dup128VecFromValues(i8_16_tag, c0, c1, c0, c1, c0, c1, c0, c1, c0,
                                c1, c0, c1, c0, c1, c0, c1);
    const auto coeff23_16 =
        hn::Dup128VecFromValues(i8_16_tag, c2, c3, c2, c3, c2, c3, c2, c3, c2,
                                c3, c2, c3, c2, c3, c2, c3);
    const auto coeff45_16 =
        hn::Dup128VecFromValues(i8_16_tag, c4, c5, c4, c5, c4, c5, c4, c5, c4,
                                c5, c4, c5, c4, c5, c4, c5);
    const auto coeff67_16 =
        hn::Dup128VecFromValues(i8_16_tag, c6, c7, c6, c7, c6, c7, c6, c7, c6,
                                c7, c6, c7, c6, c7, c6, c7);
    const auto coeff01_32 = hn::Combine(i8_32_tag, coeff01_16, coeff01_16);
    const auto coeff23_32 = hn::Combine(i8_32_tag, coeff23_16, coeff23_16);
    const auto coeff45_32 = hn::Combine(i8_32_tag, coeff45_16, coeff45_16);
    const auto coeff67_32 = hn::Combine(i8_32_tag, coeff67_16, coeff67_16);
    const auto round_32 = hn::Set(i16_16_tag, 1 << (FILTER_BITS - 2));
    const auto round_16 = hn::Set(i16_8_tag, 1 << (FILTER_BITS - 2));

    if (w >= 32) {
      for (int x = 0; x < w; x += 32) {
        const uint8_t *s = src + x;
        uint8_t *d = dst + x;
        auto r0 = hn::LoadU(u8_32_tag, s + 0 * src_stride);
        auto r1 = hn::LoadU(u8_32_tag, s + 1 * src_stride);
        auto r2 = hn::LoadU(u8_32_tag, s + 2 * src_stride);
        auto r3 = hn::LoadU(u8_32_tag, s + 3 * src_stride);
        auto r4 = hn::LoadU(u8_32_tag, s + 4 * src_stride);
        auto r5 = hn::LoadU(u8_32_tag, s + 5 * src_stride);
        auto r6 = hn::LoadU(u8_32_tag, s + 6 * src_stride);
        for (int y = 0; y < h; ++y) {
          auto s01_lo = hn::SatWidenMulPairwiseAdd(
              i16_16_tag, hn::InterleaveLower(u8_32_tag, r0, r1), coeff01_32);
          auto s01_hi = hn::SatWidenMulPairwiseAdd(
              i16_16_tag, hn::InterleaveUpper(u8_32_tag, r0, r1), coeff01_32);
          auto s23_lo = hn::SatWidenMulPairwiseAdd(
              i16_16_tag, hn::InterleaveLower(u8_32_tag, r2, r3), coeff23_32);
          auto s23_hi = hn::SatWidenMulPairwiseAdd(
              i16_16_tag, hn::InterleaveUpper(u8_32_tag, r2, r3), coeff23_32);
          auto sum_lo = hn::SaturatedAdd(s01_lo, s23_lo);
          auto sum_hi = hn::SaturatedAdd(s01_hi, s23_hi);

          auto s45_lo = hn::SatWidenMulPairwiseAdd(
              i16_16_tag, hn::InterleaveLower(u8_32_tag, r4, r5), coeff45_32);
          auto s45_hi = hn::SatWidenMulPairwiseAdd(
              i16_16_tag, hn::InterleaveUpper(u8_32_tag, r4, r5), coeff45_32);
          sum_lo = hn::SaturatedAdd(sum_lo, s45_lo);
          sum_hi = hn::SaturatedAdd(sum_hi, s45_hi);

          auto r7 = hn::LoadU(u8_32_tag, s + (y + 7) * src_stride);
          auto s67_lo = hn::SatWidenMulPairwiseAdd(
              i16_16_tag, hn::InterleaveLower(u8_32_tag, r6, r7), coeff67_32);
          auto s67_hi = hn::SatWidenMulPairwiseAdd(
              i16_16_tag, hn::InterleaveUpper(u8_32_tag, r6, r7), coeff67_32);
          sum_lo = hn::SaturatedAdd(sum_lo, s67_lo);
          sum_hi = hn::SaturatedAdd(sum_hi, s67_hi);

          auto res_lo = hn::ShiftRight<FILTER_BITS - 1>(
              hn::SaturatedAdd(sum_lo, round_32));
          auto res_hi = hn::ShiftRight<FILTER_BITS - 1>(
              hn::SaturatedAdd(sum_hi, round_32));
          hn::StoreU(hn::ReorderDemote2To(u8_32_tag, res_lo, res_hi), u8_32_tag,
                     d + y * dst_stride);
          r0 = r1;
          r1 = r2;
          r2 = r3;
          r3 = r4;
          r4 = r5;
          r5 = r6;
          r6 = r7;
        }
      }
    } else if (w == 16) {
      auto r0 = hn::LoadU(u8_16_tag, src + 0 * src_stride);
      auto r1 = hn::LoadU(u8_16_tag, src + 1 * src_stride);
      auto r2 = hn::LoadU(u8_16_tag, src + 2 * src_stride);
      auto r3 = hn::LoadU(u8_16_tag, src + 3 * src_stride);
      auto r4 = hn::LoadU(u8_16_tag, src + 4 * src_stride);
      auto r5 = hn::LoadU(u8_16_tag, src + 5 * src_stride);
      auto r6 = hn::LoadU(u8_16_tag, src + 6 * src_stride);
      int y = 0;
      for (; y + 1 < h; y += 2) {
        auto a0 = hn::Combine(u8_32_tag, r1, r0);
        auto b0 = hn::Combine(u8_32_tag, r2, r1);
        auto sum_lo = hn::SatWidenMulPairwiseAdd(
            i16_16_tag, hn::InterleaveLower(u8_32_tag, a0, b0), coeff01_32);
        auto sum_hi = hn::SatWidenMulPairwiseAdd(
            i16_16_tag, hn::InterleaveUpper(u8_32_tag, a0, b0), coeff01_32);

        auto a2 = hn::Combine(u8_32_tag, r3, r2);
        auto b2 = hn::Combine(u8_32_tag, r4, r3);
        sum_lo = hn::SaturatedAdd(
            sum_lo, hn::SatWidenMulPairwiseAdd(
                        i16_16_tag, hn::InterleaveLower(u8_32_tag, a2, b2),
                        coeff23_32));
        sum_hi = hn::SaturatedAdd(
            sum_hi, hn::SatWidenMulPairwiseAdd(
                        i16_16_tag, hn::InterleaveUpper(u8_32_tag, a2, b2),
                        coeff23_32));

        auto a4 = hn::Combine(u8_32_tag, r5, r4);
        auto b4 = hn::Combine(u8_32_tag, r6, r5);
        sum_lo = hn::SaturatedAdd(
            sum_lo, hn::SatWidenMulPairwiseAdd(
                        i16_16_tag, hn::InterleaveLower(u8_32_tag, a4, b4),
                        coeff45_32));
        sum_hi = hn::SaturatedAdd(
            sum_hi, hn::SatWidenMulPairwiseAdd(
                        i16_16_tag, hn::InterleaveUpper(u8_32_tag, a4, b4),
                        coeff45_32));

        auto r7 = hn::LoadU(u8_16_tag, src + (y + 7) * src_stride);
        auto r8 = hn::LoadU(u8_16_tag, src + (y + 8) * src_stride);
        auto a6 = hn::Combine(u8_32_tag, r7, r6);
        auto b6 = hn::Combine(u8_32_tag, r8, r7);
        sum_lo = hn::SaturatedAdd(
            sum_lo, hn::SatWidenMulPairwiseAdd(
                        i16_16_tag, hn::InterleaveLower(u8_32_tag, a6, b6),
                        coeff67_32));
        sum_hi = hn::SaturatedAdd(
            sum_hi, hn::SatWidenMulPairwiseAdd(
                        i16_16_tag, hn::InterleaveUpper(u8_32_tag, a6, b6),
                        coeff67_32));

        auto res_lo =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum_lo, round_32));
        auto res_hi =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum_hi, round_32));
        auto packed = hn::ReorderDemote2To(u8_32_tag, res_lo, res_hi);
        uint8_t *d0 = dst + y * dst_stride;
        hn::StoreU(hn::LowerHalf(u8_16_tag, packed), u8_16_tag, d0);
        hn::StoreU(hn::UpperHalf(u8_16_tag, packed), u8_16_tag,
                   d0 + dst_stride);
        r0 = r2;
        r1 = r3;
        r2 = r4;
        r3 = r5;
        r4 = r6;
        r5 = r7;
        r6 = r8;
      }
    } else if (w == 8) {
      auto r0 = hn::ZeroExtendVector(u8_16_tag,
                                     hn::LoadU(u8_8_tag, src + 0 * src_stride));
      auto r1 = hn::ZeroExtendVector(u8_16_tag,
                                     hn::LoadU(u8_8_tag, src + 1 * src_stride));
      auto r2 = hn::ZeroExtendVector(u8_16_tag,
                                     hn::LoadU(u8_8_tag, src + 2 * src_stride));
      auto r3 = hn::ZeroExtendVector(u8_16_tag,
                                     hn::LoadU(u8_8_tag, src + 3 * src_stride));
      auto r4 = hn::ZeroExtendVector(u8_16_tag,
                                     hn::LoadU(u8_8_tag, src + 4 * src_stride));
      auto r5 = hn::ZeroExtendVector(u8_16_tag,
                                     hn::LoadU(u8_8_tag, src + 5 * src_stride));
      auto r6 = hn::ZeroExtendVector(u8_16_tag,
                                     hn::LoadU(u8_8_tag, src + 6 * src_stride));
      int y = 0;
      for (; y + 1 < h; y += 2) {
        auto sum = hn::SatWidenMulPairwiseAdd(
            i16_16_tag,
            hn::InterleaveLower(u8_32_tag, hn::Combine(u8_32_tag, r1, r0),
                                hn::Combine(u8_32_tag, r2, r1)),
            coeff01_32);
        sum = hn::SaturatedAdd(
            sum,
            hn::SatWidenMulPairwiseAdd(
                i16_16_tag,
                hn::InterleaveLower(u8_32_tag, hn::Combine(u8_32_tag, r3, r2),
                                    hn::Combine(u8_32_tag, r4, r3)),
                coeff23_32));
        sum = hn::SaturatedAdd(
            sum,
            hn::SatWidenMulPairwiseAdd(
                i16_16_tag,
                hn::InterleaveLower(u8_32_tag, hn::Combine(u8_32_tag, r5, r4),
                                    hn::Combine(u8_32_tag, r6, r5)),
                coeff45_32));
        auto r7 = hn::ZeroExtendVector(
            u8_16_tag, hn::LoadU(u8_8_tag, src + (y + 7) * src_stride));
        auto r8 = hn::ZeroExtendVector(
            u8_16_tag, hn::LoadU(u8_8_tag, src + (y + 8) * src_stride));
        sum = hn::SaturatedAdd(
            sum,
            hn::SatWidenMulPairwiseAdd(
                i16_16_tag,
                hn::InterleaveLower(u8_32_tag, hn::Combine(u8_32_tag, r7, r6),
                                    hn::Combine(u8_32_tag, r8, r7)),
                coeff67_32));
        auto res =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum, round_32));
        Store2RowsSub16(u8_4_tag, u8_8_tag, u8_16_tag, u8_32_tag, res,
                        dst + y * dst_stride, dst_stride, 8);
        r0 = r2;
        r1 = r3;
        r2 = r4;
        r3 = r5;
        r4 = r6;
        r5 = r7;
        r6 = r8;
      }
    } else {
      auto r0 = hn::LoadU(u8_4_tag, src + 0 * src_stride);
      auto r1 = hn::LoadU(u8_4_tag, src + 1 * src_stride);
      auto r2 = hn::LoadU(u8_4_tag, src + 2 * src_stride);
      auto r3 = hn::LoadU(u8_4_tag, src + 3 * src_stride);
      auto r4 = hn::LoadU(u8_4_tag, src + 4 * src_stride);
      auto r5 = hn::LoadU(u8_4_tag, src + 5 * src_stride);
      auto r6 = hn::LoadU(u8_4_tag, src + 6 * src_stride);
      int y = 0;
      for (; y + 1 < h; y += 2) {
        auto sum = hn::SatWidenMulPairwiseAdd(
            i16_8_tag,
            hn::InterleaveLower(u8_16_tag,
                                MakePair4(u8_8_tag, u8_16_tag, r0, r1),
                                MakePair4(u8_8_tag, u8_16_tag, r1, r2)),
            coeff01_16);
        sum = hn::SaturatedAdd(
            sum, hn::SatWidenMulPairwiseAdd(
                     i16_8_tag,
                     hn::InterleaveLower(
                         u8_16_tag, MakePair4(u8_8_tag, u8_16_tag, r2, r3),
                         MakePair4(u8_8_tag, u8_16_tag, r3, r4)),
                     coeff23_16));
        sum = hn::SaturatedAdd(
            sum, hn::SatWidenMulPairwiseAdd(
                     i16_8_tag,
                     hn::InterleaveLower(
                         u8_16_tag, MakePair4(u8_8_tag, u8_16_tag, r4, r5),
                         MakePair4(u8_8_tag, u8_16_tag, r5, r6)),
                     coeff45_16));
        auto r7 = hn::LoadU(u8_4_tag, src + (y + 7) * src_stride);
        auto r8 = hn::LoadU(u8_4_tag, src + (y + 8) * src_stride);
        sum = hn::SaturatedAdd(
            sum, hn::SatWidenMulPairwiseAdd(
                     i16_8_tag,
                     hn::InterleaveLower(
                         u8_16_tag, MakePair4(u8_8_tag, u8_16_tag, r6, r7),
                         MakePair4(u8_8_tag, u8_16_tag, r7, r8)),
                     coeff67_16));
        auto res =
            hn::ShiftRight<FILTER_BITS - 1>(hn::SaturatedAdd(sum, round_16));
        auto lo8 =
            hn::LowerHalf(u8_8_tag, hn::ReorderDemote2To(u8_16_tag, res, res));
        uint8_t *d0 = dst + y * dst_stride;
        hn::StoreU(hn::LowerHalf(u8_4_tag, lo8), u8_4_tag, d0);
        hn::StoreU(hn::UpperHalf(u8_4_tag, lo8), u8_4_tag, d0 + dst_stride);
        r0 = r2;
        r1 = r3;
        r2 = r4;
        r3 = r5;
        r4 = r6;
        r5 = r7;
        r6 = r8;
      }
    }
    return;
  }
#endif  // HWY_TARGET == HWY_AVX2 || HWY_TARGET == HWY_AVX3_DL

  hn::ScalableTag<int16_t> mul_tag;
  hn::Rebind<uint8_t, decltype(mul_tag)> p_tag;
  auto f0_s = hn::Set(mul_tag, filter_y[0] >> 1);
  auto f1_s = hn::Set(mul_tag, filter_y[1] >> 1);
  auto f2_s = hn::Set(mul_tag, filter_y[2] >> 1);
  auto f3_s = hn::Set(mul_tag, filter_y[3] >> 1);
  auto f4_s = hn::Set(mul_tag, filter_y[4] >> 1);
  auto f5_s = hn::Set(mul_tag, filter_y[5] >> 1);
  auto f6_s = hn::Set(mul_tag, filter_y[6] >> 1);
  auto f7_s = hn::Set(mul_tag, filter_y[7] >> 1);
  auto round_offset_s = hn::Set(mul_tag, 1 << (FILTER_BITS - 2));
  auto vw = hn::Lanes(mul_tag);
  for (int x = 0; x < w; x += vw) {
    const bool partial = x + static_cast<int>(vw) > w;
    const size_t valid = static_cast<size_t>(w - x);
    auto s0 = hn::PromoteTo(
        mul_tag, (partial ? hn::LoadN(p_tag, src + x + 0 * src_stride, valid)
                          : hn::LoadU(p_tag, src + x + 0 * src_stride)));
    auto s1 = hn::PromoteTo(
        mul_tag, (partial ? hn::LoadN(p_tag, src + x + 1 * src_stride, valid)
                          : hn::LoadU(p_tag, src + x + 1 * src_stride)));
    auto s2 = hn::PromoteTo(
        mul_tag, (partial ? hn::LoadN(p_tag, src + x + 2 * src_stride, valid)
                          : hn::LoadU(p_tag, src + x + 2 * src_stride)));
    auto s3 = hn::PromoteTo(
        mul_tag, (partial ? hn::LoadN(p_tag, src + x + 3 * src_stride, valid)
                          : hn::LoadU(p_tag, src + x + 3 * src_stride)));
    auto s4 = hn::PromoteTo(
        mul_tag, (partial ? hn::LoadN(p_tag, src + x + 4 * src_stride, valid)
                          : hn::LoadU(p_tag, src + x + 4 * src_stride)));
    auto s5 = hn::PromoteTo(
        mul_tag, (partial ? hn::LoadN(p_tag, src + x + 5 * src_stride, valid)
                          : hn::LoadU(p_tag, src + x + 5 * src_stride)));
    auto s6 = hn::PromoteTo(
        mul_tag, (partial ? hn::LoadN(p_tag, src + x + 6 * src_stride, valid)
                          : hn::LoadU(p_tag, src + x + 6 * src_stride)));
    for (int y = 0; y < h; ++y) {
      auto s7 = hn::PromoteTo(
          mul_tag,
          (partial ? hn::LoadN(p_tag, src + x + (y + 7) * src_stride, valid)
                   : hn::LoadU(p_tag, src + x + (y + 7) * src_stride)));
      auto sum = s0 * f0_s + s1 * f1_s + s2 * f2_s + s3 * f3_s + s4 * f4_s +
                 s5 * f5_s + s6 * f6_s + s7 * f7_s;
      auto res = hn::ShiftRight<FILTER_BITS - 1>(sum + round_offset_s);
      auto res_demoted = hn::DemoteTo(p_tag, res);
      if (x + static_cast<int>(vw) > w) {
        hn::StoreN(res_demoted, p_tag, dst + x + y * dst_stride, w - x);
      } else {
        hn::StoreU(res_demoted, p_tag, dst + x + y * dst_stride);
      }
      s0 = s1;
      s1 = s2;
      s2 = s3;
      s3 = s4;
      s4 = s5;
      s5 = s6;
      s6 = s7;
    }
  }
}

HWY_MAYBE_UNUSED void Convolve8Vert(const uint8_t *src, ptrdiff_t src_stride,
                                    uint8_t *dst, ptrdiff_t dst_stride,
                                    const int16_t *filter_x, int x_step_q4,
                                    const int16_t *filter_y, int y_step_q4,
                                    int w, int h) {
  assert((intptr_t)dst % 4 == 0);
  assert(dst_stride % 4 == 0);

  (void)x_step_q4;
  (void)filter_x;
  (void)y_step_q4;

  src -= src_stride * ((SUBPEL_TAPS / 2) - 1);
  int filter_taps = get_filter_taps_convolve8(filter_y);
  if (filter_taps == 2) {
    ConvolveVert2Tap(src + src_stride * 3, src_stride, dst, dst_stride,
                     filter_y, w, h);
  } else if (filter_taps == 4) {
    ConvolveVert4Tap(src + src_stride * 2, src_stride, dst, dst_stride,
                     filter_y, w, h);
  } else {
    // filter_taps = 8
    ConvolveVert8Tap(src, src_stride, dst, dst_stride, filter_y, w, h);
  }
}

HWY_MAYBE_UNUSED void Convolve8Horiz(const uint8_t *src, ptrdiff_t src_stride,
                                     uint8_t *dst, ptrdiff_t dst_stride,
                                     const int16_t *filter_x, int x_step_q4,
                                     const int16_t *filter_y, int y_step_q4,
                                     int w, int h) {
  assert((intptr_t)dst % 4 == 0);
  assert(dst_stride % 4 == 0);

  (void)x_step_q4;
  (void)filter_y;
  (void)y_step_q4;

  src -= ((SUBPEL_TAPS / 2) - 1);
  int filter_taps = get_filter_taps_convolve8(filter_x);
  if (filter_taps == 2) {
    ConvolveHoriz2Tap(src + 3, src_stride, dst, dst_stride, filter_x, w, h);
  } else if (filter_taps == 4) {
    ConvolveHoriz4Tap(src + 2, src_stride, dst, dst_stride, filter_x, w, h);
  } else {
    // filter_taps = 8
    ConvolveHoriz8Tap(src, src_stride, dst, dst_stride, filter_x, w, h);
  }
}

}  // namespace HWY_NAMESPACE
}  // namespace

#define CONVOLVE8HORIZ(suffix)                                                \
  extern "C" void aom_convolve8_horiz_##suffix(                               \
      const uint8_t *src, ptrdiff_t src_stride, uint8_t *dst,                 \
      ptrdiff_t dst_stride, const int16_t *filter_x, int x_step_q4,           \
      const int16_t *filter_y, int y_step_q4, int w, int h);                  \
  HWY_ATTR void aom_convolve8_horiz_##suffix(                                 \
      const uint8_t *src, ptrdiff_t src_stride, uint8_t *dst,                 \
      ptrdiff_t dst_stride, const int16_t *filter_x, int x_step_q4,           \
      const int16_t *filter_y, int y_step_q4, int w, int h) {                 \
    HWY_NAMESPACE::Convolve8Horiz(src, src_stride, dst, dst_stride, filter_x, \
                                  x_step_q4, filter_y, y_step_q4, w, h);      \
  }

HWY_AFTER_NAMESPACE();

#endif  // AOM_AOM_DSP_CONVOLVE_HWY_H_