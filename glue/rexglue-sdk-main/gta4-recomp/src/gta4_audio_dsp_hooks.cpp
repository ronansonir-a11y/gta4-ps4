#include "gta4_audio_dsp_hooks.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

#include <rex/hook.h>
#include <simde/x86/sse.h>
#include <simde/x86/sse2.h>
#include <simde/x86/sse4.1.h>
#include <simde/x86/ssse3.h>

#include "gta4_init.h"

namespace {

using gta4::audio::IsContiguousGuestRange;
using gta4::audio::LoadBeF32;
using gta4::audio::LoadBeF64;
using gta4::audio::LoadBeS16;
using gta4::audio::LoadBeU32;
using gta4::audio::StoreBeF32;
using gta4::audio::StoreBeU32;

inline uint64_t PpcFctidz(double x) noexcept {
  const int64_t s = std::isnan(x)             ? int64_t(0x8000000000000000ULL)
                    : (x > double(LLONG_MAX)) ? LLONG_MAX
                                              : simde_mm_cvttsd_si64(simde_mm_load_sd(&x));
  return static_cast<uint64_t>(s);
}

[[gnu::always_inline]] inline simde__m128 LoadGuestBeVecF32Natural(const uint8_t* p) noexcept {
  const simde__m128i bswap32 =
      simde_mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
  return simde_mm_castsi128_ps(simde_mm_shuffle_epi8(
      simde_mm_loadu_si128(reinterpret_cast<const simde__m128i*>(p)), bswap32));
}

[[gnu::always_inline]] inline void StoreGuestBeVecF32Natural(uint8_t* p, simde__m128 v) noexcept {
  const simde__m128i bswap32 =
      simde_mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
  simde_mm_storeu_si128(reinterpret_cast<simde__m128i*>(p),
                        simde_mm_shuffle_epi8(simde_mm_castps_si128(v), bswap32));
}

[[gnu::always_inline]] inline uint32_t LoadUnalignedU32(const uint8_t* p) noexcept {
  uint32_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

struct BiquadCascade {
  double c0, c1, c2, c3, c4;
  double s0, s1, s2, s3;

  [[gnu::always_inline]] inline double Step(double x) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
    const double y1 = double(float(REX_FMA(x, c0, s0)));
    const double y2 = double(float(REX_FMA(y1, c0, s2)));
    const double p1 = double(float(y1 * c3));
    const double p2 = double(float(y1 * c4));
    const double p3 = double(float(y2 * c3));
    const double p4 = double(float(y2 * c4));
    s0 = double(float(double(float(REX_FMA(x, c1, -p1))) + s1));
    s1 = double(float(REX_FMA(x, c2, -p2)));
    s2 = double(float(double(float(REX_FMA(y1, c1, -p3))) + s3));
    s3 = double(float(REX_FMA(y1, c2, -p4)));
    return y2;
  }
};

inline float FlushSubnormalState(double s, float zero_const) noexcept {
  const float f = float(s);
  return (std::bit_cast<uint32_t>(f) & 0x7F800000u) == 0u ? zero_const : f;
}

}  // namespace

//=============================================================================
// sub_821B0310 (#20 overall): XAudio2 mono BE int16 -> aligned BE float
// 8-sample linear resampler with per-sample linear gain ramp.
// Replaces 16 lvlx + VectorMaskL table shuffles + SIMDe stack spills per 8
// samples with 8 unaligned u32 pair loads + SSSE3 byte-swap/unpack in XMM.
//=============================================================================
REX_HOOK_RAW(sub_821B0310) {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
  const uint32_t src_init_ea = ctx.r3.u32;
  const uint32_t dst_init_ea = ctx.r5.u32;
  const int32_t count_init = ctx.r6.s32;
  const uint32_t state_ea = ctx.r7.u32;

  constexpr uint32_t kScaleToFpAddr = 0x820BEE08u;    // double 2^32
  constexpr uint32_t kScaleFromFpAddr = 0x820BEE00u;  // double 2^-32
  constexpr uint32_t kRamp4567Addr = 0x820BECB0u;     // float4 {4, 5, 6, 7}
  constexpr uint32_t kRamp0123Addr = 0x820BEC40u;     // float4 {0, 1, 2, 3}
  constexpr uint32_t kEightAddr = 0x820B7AACu;        // float 8.0f

  if (count_init <= 0 || (dst_init_ea & 15u) != 0u ||
      !IsContiguousGuestRange(state_ea, 52)) {
    __imp__sub_821B0310(ctx, base);
    return;
  }

  uint8_t* const state_ptr = REX_RAW_ADDR(state_ea);
  const uint8_t channels = state_ptr[13];
  if (channels == 0u) {
    __imp__sub_821B0310(ctx, base);
    return;
  }

  const uint32_t blocks = (static_cast<uint32_t>(count_init - 1) >> 3) + 1u;
  const uint64_t dst_span = static_cast<uint64_t>(blocks) * 32ull;
  if (!IsContiguousGuestRange(dst_init_ea, dst_span)) {
    __imp__sub_821B0310(ctx, base);
    return;
  }

  const float gain_cur = LoadBeF32(state_ptr + 36);
  const float gain_target = LoadBeF32(state_ptr + 40);
  const float pitch_step_f = LoadBeF32(state_ptr + 44);
  const float phase_frac_f = LoadBeF32(state_ptr + 48);

  const double scale_to_fp = LoadBeF64(REX_RAW_ADDR(kScaleToFpAddr));
  uint64_t phase = PpcFctidz(double(phase_frac_f) * scale_to_fp);
  const uint64_t step = PpcFctidz(double(pitch_step_f) * scale_to_fp);

  if (static_cast<int64_t>(phase) < 0 || static_cast<int64_t>(step) < 0) {
    __imp__sub_821B0310(ctx, base);
    return;
  }

  const uint64_t max_src_bytes =
      ((phase >> 32) + static_cast<uint64_t>(blocks) * 8ull * ((step >> 32) + 1ull) + 2ull) * 2ull;
  if (!IsContiguousGuestRange(src_init_ea, max_src_bytes)) {
    __imp__sub_821B0310(ctx, base);
    return;
  }

  // Push/pop stack check not required once in contiguous domain, except red-zone free.
  ctx.fpscr.disableFlushMode();
  const float gain_diff = float(double(gain_target) - double(gain_cur));
  StoreBeF32(state_ptr + 36, gain_target);

  const float count_f = float(double(static_cast<int64_t>(count_init)));
  const float gain_step = float(double(gain_diff) / double(count_f));
  const float eight_f = LoadBeF32(REX_RAW_ADDR(kEightAddr));
  const float gain_step8 = float(double(gain_step) * double(eight_f));

  const simde__m128 v_gain_cur = simde_mm_set1_ps(gain_cur);
  const simde__m128 v_gain_step = simde_mm_set1_ps(gain_step);
  const simde__m128 v_gain_step8 = simde_mm_set1_ps(gain_step8);
  const simde__m128 v_ramp0123 = LoadGuestBeVecF32Natural(REX_RAW_ADDR(kRamp0123Addr));
  const simde__m128 v_ramp4567 = LoadGuestBeVecF32Natural(REX_RAW_ADDR(kRamp4567Addr));

  ctx.fpscr.enableFlushModeUnconditional();
  simde__m128 gain_lo = REX_VMADDFP(v_gain_step, v_ramp0123, v_gain_cur);
  simde__m128 gain_hi = REX_VMADDFP(v_gain_step, v_ramp4567, v_gain_cur);

  const uint32_t step_lo = static_cast<uint32_t>(step);
  const uint32_t phase_lo = static_cast<uint32_t>(phase);
  simde__m128i frac_lo = simde_mm_setr_epi32(
      static_cast<int32_t>(phase_lo),
      static_cast<int32_t>(phase_lo + step_lo),
      static_cast<int32_t>(phase_lo + step_lo * 2u),
      static_cast<int32_t>(phase_lo + step_lo * 3u));
  simde__m128i frac_hi = simde_mm_setr_epi32(
      static_cast<int32_t>(phase_lo + step_lo * 4u),
      static_cast<int32_t>(phase_lo + step_lo * 5u),
      static_cast<int32_t>(phase_lo + step_lo * 6u),
      static_cast<int32_t>(phase_lo + step_lo * 7u));
  const simde__m128i frac_step8 = simde_mm_set1_epi32(static_cast<int32_t>(step_lo * 8u));

  const simde__m128i shuf_s0 =
      simde_mm_setr_epi8(1, 0, 5, 4, 9, 8, 13, 12, -1, -1, -1, -1, -1, -1, -1, -1);
  const simde__m128i shuf_s1 =
      simde_mm_setr_epi8(3, 2, 7, 6, 11, 10, 15, 14, -1, -1, -1, -1, -1, -1, -1, -1);
  const simde__m128 s16_scale = simde_mm_castsi128_ps(simde_mm_set1_epi32(0x38000000));   // 2^-15
  const simde__m128 frac_scale = simde_mm_castsi128_ps(simde_mm_set1_epi32(0x30000000));  // 2^-31

  uint32_t src_ea = src_init_ea;
  uint8_t* dst_ptr = REX_RAW_ADDR(dst_init_ea);
  int32_t rem = count_init;

  do {
    const uint8_t* const src_ptr = REX_RAW_ADDR(src_ea);
    const uint32_t o0 = static_cast<uint32_t>(phase >> 32) << 1; phase += step;
    const uint32_t o1 = static_cast<uint32_t>(phase >> 32) << 1; phase += step;
    const uint32_t o2 = static_cast<uint32_t>(phase >> 32) << 1; phase += step;
    const uint32_t o3 = static_cast<uint32_t>(phase >> 32) << 1; phase += step;
    const uint32_t o4 = static_cast<uint32_t>(phase >> 32) << 1; phase += step;
    const uint32_t o5 = static_cast<uint32_t>(phase >> 32) << 1; phase += step;
    const uint32_t o6 = static_cast<uint32_t>(phase >> 32) << 1; phase += step;
    const uint32_t o7 = static_cast<uint32_t>(phase >> 32) << 1; phase += step;

    const simde__m128i pairs_lo = simde_mm_setr_epi32(
        static_cast<int32_t>(LoadUnalignedU32(src_ptr + o0)),
        static_cast<int32_t>(LoadUnalignedU32(src_ptr + o1)),
        static_cast<int32_t>(LoadUnalignedU32(src_ptr + o2)),
        static_cast<int32_t>(LoadUnalignedU32(src_ptr + o3)));
    const simde__m128i pairs_hi = simde_mm_setr_epi32(
        static_cast<int32_t>(LoadUnalignedU32(src_ptr + o4)),
        static_cast<int32_t>(LoadUnalignedU32(src_ptr + o5)),
        static_cast<int32_t>(LoadUnalignedU32(src_ptr + o6)),
        static_cast<int32_t>(LoadUnalignedU32(src_ptr + o7)));

    const simde__m128 s0_lo = simde_mm_mul_ps(
        simde_mm_cvtepi32_ps(simde_mm_cvtepi16_epi32(simde_mm_shuffle_epi8(pairs_lo, shuf_s0))),
        s16_scale);
    const simde__m128 s1_lo = simde_mm_mul_ps(
        simde_mm_cvtepi32_ps(simde_mm_cvtepi16_epi32(simde_mm_shuffle_epi8(pairs_lo, shuf_s1))),
        s16_scale);
    const simde__m128 s0_hi = simde_mm_mul_ps(
        simde_mm_cvtepi32_ps(simde_mm_cvtepi16_epi32(simde_mm_shuffle_epi8(pairs_hi, shuf_s0))),
        s16_scale);
    const simde__m128 s1_hi = simde_mm_mul_ps(
        simde_mm_cvtepi32_ps(simde_mm_cvtepi16_epi32(simde_mm_shuffle_epi8(pairs_hi, shuf_s1))),
        s16_scale);

    // (u32 >> 1) has bit 31 cleared, so signed cvtepi32_ps is bit-identical to cvtepu32_ps.
    const simde__m128 f_lo =
        simde_mm_mul_ps(simde_mm_cvtepi32_ps(simde_mm_srli_epi32(frac_lo, 1)), frac_scale);
    const simde__m128 f_hi =
        simde_mm_mul_ps(simde_mm_cvtepi32_ps(simde_mm_srli_epi32(frac_hi, 1)), frac_scale);

    src_ea += (static_cast<uint32_t>(phase >> 32) << 1);
    phase &= 0xFFFFFFFFull;

    const simde__m128 base_lo = simde_mm_mul_ps(s0_lo, gain_lo);
    const simde__m128 diff_lo = simde_mm_sub_ps(s1_lo, s0_lo);
    const simde__m128 fg_lo = simde_mm_mul_ps(f_lo, gain_lo);
    const simde__m128 out_lo = REX_VMADDFP(diff_lo, fg_lo, base_lo);

    const simde__m128 base_hi = simde_mm_mul_ps(s0_hi, gain_hi);
    const simde__m128 diff_hi = simde_mm_sub_ps(s1_hi, s0_hi);
    const simde__m128 fg_hi = simde_mm_mul_ps(f_hi, gain_hi);
    const simde__m128 out_hi = REX_VMADDFP(diff_hi, fg_hi, base_hi);

    StoreGuestBeVecF32Natural(dst_ptr, out_lo);
    StoreGuestBeVecF32Natural(dst_ptr + 16, out_hi);

    rem -= 8;
    gain_lo = simde_mm_add_ps(gain_lo, v_gain_step8);
    gain_hi = simde_mm_add_ps(gain_hi, v_gain_step8);
    dst_ptr += 32;
    frac_lo = simde_mm_add_epi32(frac_lo, frac_step8);
    frac_hi = simde_mm_add_epi32(frac_hi, frac_step8);
  } while (rem > 0);

  const uint32_t dst_end_ea = dst_init_ea + blocks * 32u;
  const uint32_t src_base_ea = LoadBeU32(state_ptr + 0);
  const uint32_t src_max = LoadBeU32(state_ptr + 4);
  const uint32_t stride_bytes = __builtin_rotateleft32(static_cast<uint32_t>(channels), 1);
  const uint32_t src_consumed = (src_ea - src_base_ea) / stride_bytes;
  StoreBeU32(state_ptr + 8, std::min(src_consumed, src_max));

  const uint32_t dst_base_ea = LoadBeU32(state_ptr + 20);
  const uint32_t dst_max = LoadBeU32(state_ptr + 24);
  const uint32_t dst_produced = (dst_end_ea - dst_base_ea) >> 2;
  StoreBeU32(state_ptr + 28, std::min(dst_produced, dst_max));

  ctx.fpscr.disableFlushModeUnconditional();
  const double scale_from_fp = LoadBeF64(REX_RAW_ADDR(kScaleFromFpAddr));
  const float new_phase_frac = float(double(static_cast<uint32_t>(phase)) * scale_from_fp);
  StoreBeF32(state_ptr + 48, new_phase_frac);
}

//=============================================================================
// sub_821A47C0 (#42 overall): XAudio2 mono BE int16 -> BE float general/boundary
// resampler with negative-phase history sample (52(r3)) and gain ramp.
//=============================================================================
REX_HOOK_RAW(sub_821A47C0) {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
  const uint32_t state_ea = ctx.r3.u32;
  if (!IsContiguousGuestRange(state_ea, 56)) {
    __imp__sub_821A47C0(ctx, base);
    return;
  }

  uint8_t* const state_ptr = REX_RAW_ADDR(state_ea);
  const uint8_t channels = state_ptr[13];
  if (channels == 0u) {
    __imp__sub_821A47C0(ctx, base);
    return;
  }

  const uint32_t src_base_ea = LoadBeU32(state_ptr + 0);
  const uint32_t src_total = LoadBeU32(state_ptr + 4);
  const uint32_t src_pos = LoadBeU32(state_ptr + 8);
  const uint32_t dst_base_ea = LoadBeU32(state_ptr + 20);
  const uint32_t dst_total = LoadBeU32(state_ptr + 24);
  const uint32_t dst_pos = LoadBeU32(state_ptr + 28);

  int32_t out_rem = static_cast<int32_t>(dst_total - dst_pos);
  const uint32_t src_rem_u32 = src_total - src_pos;
  const int32_t src_rem_s32 = static_cast<int32_t>(src_rem_u32);
  if (out_rem < 0 || src_rem_s32 <= 0) {
    __imp__sub_821A47C0(ctx, base);
    return;
  }

  const uint32_t dst_init_ea = dst_base_ea + ((dst_pos << 2) & 0xFFFFFFFCu);
  const uint32_t src_byte_off =
      static_cast<uint32_t>((static_cast<int32_t>(channels) * static_cast<int32_t>(src_pos)) << 1) &
      0xFFFFFFFEu;
  const uint32_t src_ea = src_base_ea + src_byte_off;

  if (!IsContiguousGuestRange(dst_init_ea, static_cast<uint64_t>(static_cast<uint32_t>(out_rem)) * 4ull) ||
      !IsContiguousGuestRange(src_ea, static_cast<uint64_t>(static_cast<uint32_t>(src_rem_s32)) * 2ull + 4ull)) {
    __imp__sub_821A47C0(ctx, base);
    return;
  }

  constexpr uint32_t kInvNumAddr = 0x820BED18u;   // double 1.0
  constexpr uint32_t kS16ScaleAddr = 0x820BECC4u; // float 2^-15

  ctx.fpscr.disableFlushMode();
  const float phase_frac_f = LoadBeF32(state_ptr + 48);
  const float pitch_step_f = LoadBeF32(state_ptr + 44);
  const float gain_cur_f = LoadBeF32(state_ptr + 36);
  const float gain_target_f = LoadBeF32(state_ptr + 40);

  constexpr double kScale = 4294967296.0;
  int64_t phase = static_cast<int64_t>(PpcFctidz(double(phase_frac_f) * kScale));
  const int64_t step = static_cast<int64_t>(PpcFctidz(double(pitch_step_f) * kScale));
  if (step < 0) {
    __imp__sub_821A47C0(ctx, base);
    return;
  }

  const double inv_scale = LoadBeF64(REX_RAW_ADDR(kInvNumAddr)) / kScale;

  ctx.fpscr.enableFlushModeUnconditional();
  const simde__m128 v_count = simde_mm_cvtepi32_ps(simde_mm_set1_epi32(out_rem));
  const simde__m128 v_inv_count = simde_mm_div_ps(simde_mm_set1_ps(1.0f), v_count);
  simde__m128 v_gain = simde_mm_set1_ps(gain_cur_f);
  const simde__m128 v_gain_step = simde_mm_mul_ps(
      simde_mm_sub_ps(simde_mm_set1_ps(gain_target_f), v_gain), v_inv_count);

  ctx.fpscr.disableFlushModeUnconditional();

  simde__m128i v_phase_lo = simde_mm_set1_epi32(static_cast<int32_t>(static_cast<uint32_t>(phase)));
  const simde__m128i v_step_lo = simde_mm_set1_epi32(static_cast<int32_t>(static_cast<uint32_t>(step)));
  const simde__m128i v_one_byte = simde_mm_set1_epi8(1);
  const uint8_t* const src_ptr = REX_RAW_ADDR(src_ea);
  uint8_t* dst_ptr = REX_RAW_ADDR(dst_init_ea);
  uint32_t dst_cur_ea = dst_init_ea;

  const simde__m128 v_zero = simde_mm_setzero_ps();
  const simde__m128 s16_scale = simde_mm_castsi128_ps(simde_mm_set1_epi32(0x38000000));
  const simde__m128 frac_scale = simde_mm_castsi128_ps(simde_mm_set1_epi32(0x30000000));

  if (phase < 0 && out_rem > 0) {
    ctx.fpscr.enableFlushModeUnconditional();
    const simde__m128 v_hist = simde_mm_set1_ps(LoadBeF32(state_ptr + 52));
    const simde__m128 v_s0_first =
        simde_mm_mul_ps(simde_mm_cvtepi32_ps(simde_mm_set1_epi32(LoadBeS16(src_ptr))), s16_scale);
    const simde__m128 v_pair = simde_mm_blend_ps(v_hist, v_s0_first, 0x8);

    do {
      const simde__m128 v_next_gain = simde_mm_add_ps(v_gain, v_gain_step);
      const simde__m128 v_neg_gain = simde_mm_sub_ps(v_zero, v_gain);
      const simde__m128 v_frac = simde_mm_mul_ps(
          rex::ppc::simde_mm_cvtepu32_ps_(rex::ppc::simde_mm_vsr(v_phase_lo, v_one_byte)),
          frac_scale);

      phase = static_cast<int64_t>(static_cast<uint64_t>(phase) + static_cast<uint64_t>(step));
      v_phase_lo = simde_mm_add_epi32(v_phase_lo, v_step_lo);
      --out_rem;

      const simde__m128 v_g_rot = simde_mm_castsi128_ps(
          simde_mm_alignr_epi8(simde_mm_castps_si128(v_gain), simde_mm_castps_si128(v_neg_gain), 12));
      const simde__m128 v_fg = simde_mm_mul_ps(v_frac, v_g_rot);
      const simde__m128 v_weights = simde_mm_castsi128_ps(
          simde_mm_alignr_epi8(simde_mm_castps_si128(v_fg), simde_mm_castps_si128(v_gain), 8));
      const simde__m128 v_res = simde_mm_dp_ps(v_pair, v_weights, 0xEF);

      StoreBeF32(dst_ptr, simde_mm_cvtss_f32(v_res));
      v_gain = v_next_gain;
      dst_ptr += 4;
      dst_cur_ea += 4;
    } while (phase < 0 && out_rem > 0);
  }

  const int64_t sign_mask = phase >> 63;
  const int64_t idx_start = (phase >> 32) - sign_mask;
  const int64_t last_pair_idx = static_cast<int64_t>(static_cast<int32_t>(src_rem_u32 - 1u));
  int64_t idx = idx_start;

  if (idx < last_pair_idx && out_rem != 0) {
    ctx.fpscr.enableFlushModeUnconditional();
    const simde__m128i pair_shuf =
        simde_mm_setr_epi8(0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 3, 2);
    int64_t cached_idx = -1;
    simde__m128 v_pair = v_zero;
    do {
      const simde__m128 v_next_gain = simde_mm_add_ps(v_gain, v_gain_step);
      const simde__m128 v_neg_gain = simde_mm_sub_ps(v_zero, v_gain);

      if (idx != cached_idx) {
        cached_idx = idx;
        const uint32_t off0 = (static_cast<uint32_t>(static_cast<int32_t>(idx)) << 1) & 0xFFFFFFFEu;
        const simde__m128i raw32 =
            simde_mm_cvtsi32_si128(static_cast<int32_t>(LoadUnalignedU32(src_ptr + off0)));
        const simde__m128i unpacked = simde_mm_srai_epi32(simde_mm_shuffle_epi8(raw32, pair_shuf), 16);
        v_pair = simde_mm_mul_ps(simde_mm_cvtepi32_ps(unpacked), s16_scale);
      }

      const simde__m128 v_frac = simde_mm_mul_ps(
          rex::ppc::simde_mm_cvtepu32_ps_(rex::ppc::simde_mm_vsr(v_phase_lo, v_one_byte)),
          frac_scale);

      phase = static_cast<int64_t>(static_cast<uint64_t>(phase) + static_cast<uint64_t>(step));
      v_phase_lo = simde_mm_add_epi32(v_phase_lo, v_step_lo);
      --out_rem;

      const simde__m128 v_g_rot = simde_mm_castsi128_ps(
          simde_mm_alignr_epi8(simde_mm_castps_si128(v_gain), simde_mm_castps_si128(v_neg_gain), 12));
      const simde__m128 v_fg = simde_mm_mul_ps(v_frac, v_g_rot);
      const simde__m128 v_weights = simde_mm_castsi128_ps(
          simde_mm_alignr_epi8(simde_mm_castps_si128(v_fg), simde_mm_castps_si128(v_gain), 8));
      const simde__m128 v_res = simde_mm_dp_ps(v_pair, v_weights, 0xEF);

      StoreBeF32(dst_ptr, simde_mm_cvtss_f32(v_res));
      v_gain = v_next_gain;
      dst_ptr += 4;
      dst_cur_ea += 4;
      idx = phase >> 32;
    } while (idx < last_pair_idx && out_rem != 0);
  }

  if (out_rem != 0) {
    if (idx == last_pair_idx) {
      const uint32_t last_off = (static_cast<uint32_t>(last_pair_idx) << 1) & 0xFFFFFFFEu;
      const int16_t last_s16 = LoadBeS16(src_ptr + last_off);
      ++idx;
      ctx.fpscr.disableFlushMode();
      const float s_f = float(double(static_cast<int64_t>(last_s16)));
      const float scale_f = LoadBeF32(REX_RAW_ADDR(kS16ScaleAddr));
      StoreBeF32(state_ptr + 52, float(double(s_f) * double(scale_f)));
    } else {
      const int64_t src_rem_ext = static_cast<int64_t>(src_rem_s32);
      if (idx > src_rem_ext) {
        const uint64_t diff_hi = static_cast<uint64_t>(idx - src_rem_ext) << 32;
        phase = static_cast<int64_t>(static_cast<uint64_t>(phase) + diff_hi);
      }
    }
  }

  StoreBeF32(state_ptr + 36, simde_mm_cvtss_f32(v_gain));

  const uint64_t idx_hi = static_cast<uint64_t>(idx) << 32;
  const int64_t rem_phase = static_cast<int64_t>(static_cast<uint64_t>(phase) - idx_hi);
  const uint32_t adv_bytes = (static_cast<uint32_t>(idx) << 1) & 0xFFFFFFFEu;
  const uint32_t stride_bytes = __builtin_rotateleft32(static_cast<uint32_t>(channels), 1);
  const uint32_t new_src_pos = ((adv_bytes - src_base_ea) + src_ea) / stride_bytes;

  ctx.fpscr.disableFlushMode();
  const float new_phase_f = float(double(rem_phase) * inv_scale);
  StoreBeF32(state_ptr + 48, new_phase_f);
  StoreBeU32(state_ptr + 8, std::min(new_src_pos, src_total));

  const uint32_t new_dst_pos = (dst_cur_ea - dst_base_ea) >> 2;
  StoreBeU32(state_ptr + 28, std::min(new_dst_pos, dst_total));
}

//=============================================================================
// sub_829321A0 (#28 overall): rage::audFilterEffect::Process
// 256-sample cascaded 4-pole LP + 4-pole HP IIR biquad voice filter.
// Keeps all 18 coefficients + delay states in registers across all 256 samples,
// eliminating 7,168 volatile stack movbe accesses and 2,048 MXCSR checks/call.
//=============================================================================
REX_HOOK_RAW(sub_829321A0) {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
  const uint32_t effect_ea = ctx.r3.u32;
  const uint64_t params_r4 = ctx.r4.u64;

  if (!IsContiguousGuestRange(effect_ea, 104)) {
    __imp__sub_829321A0(ctx, base);
    return;
  }

  ctx.fpscr.disableFlushMode();
  uint8_t* const eff = REX_RAW_ADDR(effect_ea);
  const uint32_t lp_cutoff_init = LoadBeU32(eff + 80);
  const uint32_t hp_cutoff_init = LoadBeU32(eff + 76);
  const bool lp_active = lp_cutoff_init < 23900u;
  const bool hp_active = hp_cutoff_init > 0u;

  if (!lp_active && !hp_active) {
    ctx.r3.s64 = 0;
    return;
  }

  const uint32_t prev_sp = ctx.r1.u32;
  const uint32_t frame_sp = prev_sp - 240u;
  if (!IsContiguousGuestRange(frame_sp, 240)) {
    __imp__sub_829321A0(ctx, base);
    return;
  }

  REX_STORE_U32(frame_sp, prev_sp);
  ctx.r1.u32 = frame_sp;

  // Query audio buffer descriptor into frame_sp + 80.
  ctx.r3.u64 = params_r4;
  ctx.r4.u64 = frame_sp + 80u;
  ctx.lr = 0x829321F8;
  sub_8218FB98(ctx, base);

  uint8_t* const frame_ptr = REX_RAW_ADDR(frame_sp);
  std::memcpy(frame_ptr + 144, eff + 4, 36);
  std::memcpy(frame_ptr + 96, eff + 40, 36);

  ctx.fpscr.disableFlushMode();
  constexpr uint32_t kZeroConstAddr = 0x82000A34u;  // -2113929216 + 2612
  const float zero_f = LoadBeF32(REX_RAW_ADDR(kZeroConstAddr));

  if (lp_active && eff[100] != 0u) {
    StoreBeF32(frame_ptr + 176, zero_f);
    StoreBeF32(frame_ptr + 168, zero_f);
    StoreBeF32(frame_ptr + 172, zero_f);
    StoreBeF32(frame_ptr + 164, zero_f);
  }
  if (hp_active && eff[101] != 0u) {
    StoreBeF32(frame_ptr + 128, zero_f);
    StoreBeF32(frame_ptr + 120, zero_f);
    StoreBeF32(frame_ptr + 124, zero_f);
    StoreBeF32(frame_ptr + 116, zero_f);
  }

  const uint32_t lp_cutoff = LoadBeU32(eff + 80);
  if (LoadBeU32(eff + 88) != lp_cutoff) {
    ctx.r3.u64 = effect_ea;
    ctx.r4.s64 = 1;
    ctx.r5.u64 = lp_cutoff;
    ctx.r6.u64 = frame_sp + 144u;
    ctx.lr = 0x82932294;
    sub_82932090(ctx, base);
    ctx.fpscr.disableFlushMode();
    std::memcpy(eff + 4, frame_ptr + 144, 20);
  }

  const uint32_t hp_cutoff = LoadBeU32(eff + 76);
  if (LoadBeU32(eff + 84) != hp_cutoff) {
    ctx.r3.u64 = effect_ea;
    ctx.r4.s64 = 0;
    ctx.r5.u64 = hp_cutoff;
    ctx.r6.u64 = frame_sp + 96u;
    ctx.lr = 0x829322DC;
    sub_82932090(ctx, base);
    ctx.fpscr.disableFlushMode();
    std::memcpy(eff + 40, frame_ptr + 96, 20);
  }

  const uint32_t buf_ea = LoadBeU32(frame_ptr + 88);
  StoreBeU32(eff + 88, LoadBeU32(eff + 80));
  StoreBeU32(eff + 84, LoadBeU32(eff + 76));
  eff[101] = hp_active ? 0u : 1u;
  eff[100] = lp_active ? 0u : 1u;

  BiquadCascade lp{
      double(LoadBeF32(frame_ptr + 144)), double(LoadBeF32(frame_ptr + 148)),
      double(LoadBeF32(frame_ptr + 152)), double(LoadBeF32(frame_ptr + 156)),
      double(LoadBeF32(frame_ptr + 160)), double(LoadBeF32(frame_ptr + 164)),
      double(LoadBeF32(frame_ptr + 168)), double(LoadBeF32(frame_ptr + 172)),
      double(LoadBeF32(frame_ptr + 176)),
  };
  BiquadCascade hp{
      double(LoadBeF32(frame_ptr + 96)),  double(LoadBeF32(frame_ptr + 100)),
      double(LoadBeF32(frame_ptr + 104)), double(LoadBeF32(frame_ptr + 108)),
      double(LoadBeF32(frame_ptr + 112)), double(LoadBeF32(frame_ptr + 116)),
      double(LoadBeF32(frame_ptr + 120)), double(LoadBeF32(frame_ptr + 124)),
      double(LoadBeF32(frame_ptr + 128)),
  };

  if (IsContiguousGuestRange(buf_ea, 1024)) {
    uint8_t* const samples = REX_RAW_ADDR(buf_ea);
    if (lp_active && hp_active) {
      for (uint32_t i = 0; i < 256; ++i) {
        double x = double(LoadBeF32(samples + i * 4u));
        x = lp.Step(x);
        x = hp.Step(x);
        StoreBeF32(samples + i * 4u, float(x));
      }
    } else if (lp_active) {
      for (uint32_t i = 0; i < 256; ++i) {
        double x = double(LoadBeF32(samples + i * 4u));
        x = lp.Step(x);
        StoreBeF32(samples + i * 4u, float(x));
      }
    } else {
      for (uint32_t i = 0; i < 256; ++i) {
        double x = double(LoadBeF32(samples + i * 4u));
        x = hp.Step(x);
        StoreBeF32(samples + i * 4u, float(x));
      }
    }
  } else {
    for (uint32_t i = 0; i < 256; ++i) {
      const uint32_t sample_ea = buf_ea + i * 4u;
      PPCRegister tmp{};
      tmp.u32 = REX_LOAD_U32(sample_ea);
      double x = double(tmp.f32);
      if (lp_active) x = lp.Step(x);
      if (hp_active) x = hp.Step(x);
      tmp.f32 = float(x);
      REX_STORE_U32(sample_ea, tmp.u32);
    }
  }

  StoreBeF32(eff + 24, FlushSubnormalState(lp.s0, zero_f));
  StoreBeF32(eff + 32, FlushSubnormalState(lp.s2, zero_f));
  StoreBeF32(eff + 28, FlushSubnormalState(lp.s1, zero_f));
  StoreBeF32(eff + 36, FlushSubnormalState(lp.s3, zero_f));
  StoreBeF32(eff + 60, FlushSubnormalState(hp.s0, zero_f));
  StoreBeF32(eff + 68, FlushSubnormalState(hp.s2, zero_f));
  StoreBeF32(eff + 64, FlushSubnormalState(hp.s1, zero_f));
  StoreBeF32(eff + 72, FlushSubnormalState(hp.s3, zero_f));

  ctx.r1.u32 = prev_sp;
  ctx.fpscr.disableFlushMode();
  ctx.r3.s64 = 0;
}

//=============================================================================
// sub_82934F00 (#36 overall): rage::audCompressorEffect::Process
// Handles both lookahead peak limiting (652(r31) != 0, 21-sample window max via
// SSE over a contiguous 276-float local window) and multi-channel RMS
// compression (652(r31) == 0, eliminating 1,344 MXCSR pipeline flushes and
// thousands of redundant volatile guest memory loads/stores).
//=============================================================================
REX_HOOK_RAW(sub_82934F00) {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
  const uint32_t effect_ea = ctx.r3.u32;
  const uint64_t params_r4 = ctx.r4.u64;

  if (!IsContiguousGuestRange(effect_ea, 660)) {
    __imp__sub_82934F00(ctx, base);
    return;
  }

  const uint32_t prev_sp = ctx.r1.u32;
  const uint32_t frame_sp = prev_sp - 272u;
  if (!IsContiguousGuestRange(frame_sp, 272)) {
    __imp__sub_82934F00(ctx, base);
    return;
  }

  constexpr uint32_t kTimerAddr = 0x831CC888u;        // -2095251456 - 14200
  constexpr uint32_t kTimerCountAddr = 0x831CC880u;   // -2095251456 - 14208
  constexpr uint32_t kLimiterScratch = 0x831CC480u;   // -2095251456 - 15232
  constexpr uint32_t kMinEnvConstAddr = 0x8200BA9Cu;  // -2113863680 - 17764
  constexpr uint32_t kOneConstAddr = 0x82000D48u;     // -2113929216 + 3400
  constexpr uint32_t kZeroConstAddr = 0x82000A34u;    // -2113929216 + 2612
  constexpr uint32_t kRmsFloorAddr = 0x820A13ECu;     // -2113273856 + 5100

  REX_STORE_U32(frame_sp, prev_sp);
  ctx.r1.u32 = frame_sp;

  ctx.r3.u64 = params_r4;
  ctx.r4.u64 = frame_sp + 80u;
  ctx.lr = 0x82934F24;
  sub_8218FB98(ctx, base);

  ctx.r3.u64 = kTimerAddr;
  ctx.lr = 0x82934F34;
  sub_8286A2E8(ctx, base);

  uint8_t* const eff = REX_RAW_ADDR(effect_ea);
  uint8_t* const frame_ptr = REX_RAW_ADDR(frame_sp);
  const uint8_t num_channels = frame_ptr[81];
  const uint32_t base_buf_ea = LoadBeU32(frame_ptr + 88);

  if (num_channels > 0u &&
      !IsContiguousGuestRange(base_buf_ea, static_cast<uint64_t>(num_channels) * 1024ull)) {
    // Restore stack before delegating to the generated implementation's slow path
    // is unsafe after sub_8286A2E8; finish via safe fallback only if needed.
    ctx.r1.u32 = prev_sp;
    ctx.r3.u64 = effect_ea;
    ctx.r4.u64 = params_r4;
    __imp__sub_82934F00(ctx, base);
    return;
  }

  if (eff[652] != 0u) {
    // Lookahead peak limiter path.
    ctx.fpscr.disableFlushMode();
    const double attack = double(LoadBeF32(eff + 644));
    const double release = double(LoadBeF32(eff + 648));
    const double threshold = double(LoadBeF32(eff + 608));

    if (num_channels != 0u) {
      const double min_env = double(LoadBeF32(REX_RAW_ADDR(kMinEnvConstAddr)));
      const double one_d = double(LoadBeF32(REX_RAW_ADDR(kOneConstAddr)));
      const double makeup = double(LoadBeF32(eff + 612));
      const uint8_t chan_mask = eff[658];
      uint8_t* const scratch_be = REX_RAW_ADDR(kLimiterScratch);

      alignas(16) float win[276];
      alignas(16) float abs_win[276];
      alignas(16) float prefix_max[276];
      alignas(16) float suffix_max[276];
      alignas(16) float out_win[256];
      const simde__m128 abs_mask = simde_mm_castsi128_ps(simde_mm_set1_epi32(0x7FFFFFFF));

      for (uint32_t ch = 0; ch < num_channels; ++ch) {
        if ((chan_mask & (1u << (ch & 31u))) == 0u) {
          continue;
        }

        uint8_t* const delay_be = eff + 12u + ch * 80u;
        uint8_t* const env_be = eff + 492u + ch * 4u;
        uint8_t* const chan_be = REX_RAW_ADDR(base_buf_ea + ch * 1024u);

        double env = double(LoadBeF32(env_be));

        // Vectorized BE -> native float unpack + |x| + NaN detection across 20 + 256 samples.
        simde__m128 nan_acc = simde_mm_setzero_ps();
        for (uint32_t k = 0; k < 20u; k += 4u) {
          const simde__m128 v = LoadGuestBeVecF32Natural(delay_be + k * 4u);
          simde_mm_store_ps(win + k, v);
          simde_mm_store_ps(abs_win + k, simde_mm_and_ps(v, abs_mask));
          nan_acc = simde_mm_or_ps(nan_acc, simde_mm_cmpunord_ps(v, v));
        }
        for (uint32_t k = 0; k < 256u; k += 4u) {
          const simde__m128 v = LoadGuestBeVecF32Natural(chan_be + k * 4u);
          simde_mm_store_ps(win + 20u + k, v);
          simde_mm_store_ps(abs_win + 20u + k, simde_mm_and_ps(v, abs_mask));
          nan_acc = simde_mm_or_ps(nan_acc, simde_mm_cmpunord_ps(v, v));
        }
        const bool any_nan = simde_mm_movemask_ps(nan_acc) != 0;

        if (!any_nan) {
          // Van Herk / Gil-Werman O(1)-per-sample sliding-window max for width W = 21:
          // max(abs_win[i .. i+20]) == max(suffix_max[i], prefix_max[i + 20]).
          constexpr uint32_t kW = 21u;
          constexpr uint32_t kN = 276u;
          for (uint32_t k = 0; k < kN; ++k) {
            prefix_max[k] = (k % kW == 0u) ? abs_win[k] : std::max(prefix_max[k - 1u], abs_win[k]);
          }
          suffix_max[kN - 1u] = abs_win[kN - 1u];
          for (uint32_t k = kN - 1u; k > 0u; --k) {
            const uint32_t idx = k - 1u;
            suffix_max[idx] =
                ((idx + 1u) % kW == 0u) ? abs_win[idx] : std::max(abs_win[idx], suffix_max[idx + 1u]);
          }
        }

        for (uint32_t i = 0; i < 256u; ++i) {
          const double delayed = double(win[i]);
          const double cur_abs = double(abs_win[20u + i]);
          const double coeff = (float(cur_abs - env) >= 0.0f) ? attack : release;

          double peak = cur_abs;
          if (!any_nan) {
            peak = double(std::max(suffix_max[i], prefix_max[i + 20u]));
          } else {
            // Exact PPC fsubs+fsel scan order when NaNs are present.
            for (uint32_t k = i; k < 20u; ++k) {
              const double cand = double(abs_win[k]);
              peak = double(float(peak - cand)) >= 0.0 ? peak : cand;
            }
            const uint32_t start_c = (i < 20u) ? 0u : (i - 20u);
            for (uint32_t k = start_c; k < i; ++k) {
              const double cand = double(abs_win[20u + k]);
              peak = double(float(peak - cand)) >= 0.0 ? peak : cand;
            }
          }

          const double one_minus_c = double(float(one_d - coeff));
          const double scaled_peak = double(float(peak * coeff));
          env = double(float(REX_FMA(one_minus_c, env, scaled_peak)));

          const double below_thr = double(float(threshold - env));
          double gain = one_d;
          if (!(below_thr >= 0.0)) {
            const double above_min = double(float(env - min_env));
            const double denom = (above_min >= 0.0) ? env : one_d;
            gain = double(float(threshold / denom));
            gain = (double(float(one_d - gain)) >= 0.0) ? gain : one_d;
          }
          out_win[i] = float(double(float(gain * makeup)) * delayed);
        }

        StoreBeF32(env_be, float(env));
        std::memcpy(delay_be, chan_be + 944u, 80u);
        for (uint32_t k = 0; k < 256u; k += 4u) {
          StoreGuestBeVecF32Natural(chan_be + k * 4u, simde_mm_load_ps(out_win + k));
        }
        std::memcpy(scratch_be, chan_be, 1024u);
      }
    }
  } else {
    // Multi-channel RMS compressor path.
    ctx.fpscr.disableFlushMode();
    const float rms_floor_f = LoadBeF32(REX_RAW_ADDR(kRmsFloorAddr));
    const float one_f = LoadBeF32(REX_RAW_ADDR(kOneConstAddr));
    const float zero_f = LoadBeF32(REX_RAW_ADDR(kZeroConstAddr));
    // Keep initial stack slots consistent if inspected.
    for (uint32_t k = 0; k < 4u; ++k) {
      StoreBeF32(frame_ptr + 112u + k * 4u, rms_floor_f);
      StoreBeF32(frame_ptr + 128u + k * 4u, one_f);
      StoreBeF32(frame_ptr + 96u + k * 4u, zero_f);
    }

    if (num_channels != 0u) {
      const float exp_param_f = LoadBeF32(eff + 596);
      const float scale_616_f = LoadBeF32(eff + 616);
      const double c604 = double(LoadBeF32(eff + 604));
      const double c600 = double(LoadBeF32(eff + 600));
      const double c592 = double(LoadBeF32(eff + 592));
      const double c588 = double(LoadBeF32(eff + 588));
      const double c612 = double(LoadBeF32(eff + 612));
      const uint8_t chan_mask = eff[658];

      // Precompute loop-invariant XMVectorPow constants once in XMM registers.
      ctx.fpscr.enableFlushModeUnconditional();
      const simde__m128 v_exp = simde_mm_set1_ps(exp_param_f);
      const simde__m128 v_scale616 = simde_mm_set1_ps(scale_616_f);
      const simde__m128 v_floor = simde_mm_set1_ps(rms_floor_f);
      const simde__m128 v_one = simde_mm_set1_ps(one_f);
      const simde__m128 v_zero = simde_mm_setzero_ps();

      const simde__m128i v_exp_i = rex::ppc::simde_mm_vctsxs(v_exp);
      const simde__m128 v_exp_trunc =
          simde_mm_round_ps(v_exp, SIMDE_MM_FROUND_TO_ZERO | SIMDE_MM_FROUND_NO_EXC);
      const simde__m128i v_odd = simde_mm_and_si128(v_exp_i, simde_mm_set1_epi32(1));
      const simde__m128 v_is_int = simde_mm_cmpeq_ps(v_exp, v_exp_trunc);
      const simde__m128i v_sign_bit = simde_mm_set1_epi32(static_cast<int32_t>(0x80000000u));
      const simde__m128i v_odd_sign = simde_mm_slli_epi32(v_odd, 31);
      const simde__m128 v_inf_bits = simde_mm_castsi128_ps(simde_mm_set1_epi32(0x7F800000));
      const simde__m128 v_pow_zero_exp = simde_mm_set1_ps(1.0f);
      const simde__m128 v_exp_eq_zero = simde_mm_cmpeq_ps(v_exp, v_zero);
      const simde__m128 v_exp_lt_zero = simde_mm_cmpgt_ps(v_zero, v_exp);

      alignas(16) float s_buf[256];
      alignas(16) float r_buf[256];
      alignas(16) float t_buf[256];

      for (uint32_t ch = 0; ch < num_channels; ++ch) {
        if ((chan_mask & (1u << (ch & 31u))) == 0u || ch == 3u) {
          continue;
        }

        uint8_t* const chan_be = REX_RAW_ADDR(base_buf_ea + ch * 1024u);
        uint8_t* const state_rms_be = eff + 516u + ch * 4u;
        uint8_t* const state_prev_be = eff + 540u + ch * 4u;
        uint8_t* const state_env_be = eff + 564u + ch * 4u;

        double rms = double(LoadBeF32(state_rms_be));
        double prev_target = double(LoadBeF32(state_prev_be));
        double smooth_env = double(LoadBeF32(state_env_be));

        // Pass 1 (IEEE non-FTZ mode, 1 MXCSR switch per channel instead of 64):
        // Vectorized BE -> native float unpack + scalar RMS envelope detection.
        ctx.fpscr.disableFlushMode();
        for (uint32_t blk = 0; blk < 64u; ++blk) {
          const uint32_t off = blk * 4u;
          const simde__m128 vs = LoadGuestBeVecF32Natural(chan_be + off * 4u);
          simde_mm_store_ps(s_buf + off, vs);

          rms = double(float(double(float(REX_FMA(rms, c604, std::fabs(double(s_buf[off + 0u]))))) * c600));
          r_buf[off + 0u] = float(rms);
          rms = double(float(double(float(REX_FMA(c604, rms, std::fabs(double(s_buf[off + 1u]))))) * c600));
          r_buf[off + 1u] = float(rms);
          rms = double(float(double(float(REX_FMA(c604, rms, std::fabs(double(s_buf[off + 2u]))))) * c600));
          r_buf[off + 2u] = float(rms);
          rms = double(float(double(float(REX_FMA(c604, rms, std::fabs(double(s_buf[off + 3u]))))) * c600));
          r_buf[off + 3u] = float(rms);
        }

        // Pass 2 (VMX FTZ mode, 1 MXCSR switch per channel instead of 448 in generated code):
        // 4-wide vectorized XMVectorPow curve across all 64 blocks.
        ctx.fpscr.enableFlushModeUnconditional();
        for (uint32_t blk = 0; blk < 64u; ++blk) {
          const uint32_t off = blk * 4u;
          simde__m128 vx = simde_mm_max_ps(simde_mm_load_ps(r_buf + off), v_floor);
          const simde__m128 vx_eq_zero = simde_mm_cmpeq_ps(vx, v_zero);
          const simde__m128 vx_lt_zero = simde_mm_cmpgt_ps(v_zero, vx);
          const simde__m128i vx_odd_sign =
              simde_mm_and_si128(simde_mm_and_si128(simde_mm_castps_si128(vx), v_sign_bit), v_odd_sign);
          const simde__m128 vx_abs =
              simde_mm_castsi128_ps(simde_mm_andnot_si128(v_sign_bit, simde_mm_castps_si128(vx)));

          alignas(16) float abs_lanes[4];
          simde_mm_store_ps(abs_lanes, vx_abs);
          abs_lanes[0] = std::log2f(abs_lanes[0]);
          abs_lanes[1] = std::log2f(abs_lanes[1]);
          abs_lanes[2] = std::log2f(abs_lanes[2]);
          abs_lanes[3] = std::log2f(abs_lanes[3]);
          const simde__m128 vlog = simde_mm_mul_ps(simde_mm_load_ps(abs_lanes), v_exp);

          const simde__m128 vn =
              simde_mm_round_ps(vlog, SIMDE_MM_FROUND_TO_NEG_INF | SIMDE_MM_FROUND_NO_EXC);
          const simde__m128 vf = simde_mm_sub_ps(vlog, vn);
          simde__m128 vp = simde_mm_set1_ps(1.8775767e-3f);
          vp = simde_mm_add_ps(simde_mm_mul_ps(vp, vf), simde_mm_set1_ps(8.9893397e-3f));
          vp = simde_mm_add_ps(simde_mm_mul_ps(vp, vf), simde_mm_set1_ps(5.5826318e-2f));
          vp = simde_mm_add_ps(simde_mm_mul_ps(vp, vf), simde_mm_set1_ps(2.4015361e-1f));
          vp = simde_mm_add_ps(simde_mm_mul_ps(vp, vf), simde_mm_set1_ps(6.9315308e-1f));
          vp = simde_mm_add_ps(simde_mm_mul_ps(vp, vf), simde_mm_set1_ps(1.0f));
          const simde__m128i vexp_bits = simde_mm_slli_epi32(
              simde_mm_add_epi32(simde_mm_cvttps_epi32(vn), simde_mm_set1_epi32(127)), 23);
          simde__m128 vpow = simde_mm_castsi128_ps(simde_mm_or_si128(
              simde_mm_castps_si128(simde_mm_mul_ps(vp, simde_mm_castsi128_ps(vexp_bits))),
              vx_odd_sign));

          const simde__m128 v_zero_or_exp0 = simde_mm_or_ps(vx_eq_zero, v_exp_eq_zero);
          const simde__m128 v_neg_nonint = simde_mm_andnot_ps(v_is_int, vx_lt_zero);
          const simde__m128 v_zero_pos_exp = simde_mm_andnot_ps(v_exp_lt_zero, vx_eq_zero);
          const simde__m128 v_special_mask = simde_mm_or_ps(v_neg_nonint, v_zero_or_exp0);
          const simde__m128 v_signed_zero = simde_mm_castsi128_ps(vx_odd_sign);
          const simde__m128 v_zero_res = simde_mm_or_ps(
              simde_mm_andnot_ps(v_zero_pos_exp, v_inf_bits),
              simde_mm_and_ps(v_zero_pos_exp, v_signed_zero));
          const simde__m128 v_special_val = simde_mm_or_ps(
              simde_mm_andnot_ps(v_exp_eq_zero, v_zero_res),
              simde_mm_and_ps(v_exp_eq_zero, v_pow_zero_exp));
          vpow = simde_mm_or_ps(
              simde_mm_andnot_ps(v_special_mask, vpow),
              simde_mm_and_ps(v_special_mask, v_special_val));
          vpow = simde_mm_max_ps(simde_mm_mul_ps(vpow, v_scale616), v_one);

          simde_mm_store_ps(t_buf + off, vpow);
        }

        // Pass 3 (IEEE non-FTZ mode, 1 MXCSR switch per channel):
        // Scalar attack/release smoothing + vectorized native -> BE float store.
        ctx.fpscr.disableFlushModeUnconditional();
        for (uint32_t blk = 0; blk < 64u; ++blk) {
          const uint32_t off = blk * 4u;
          const double t0 = double(t_buf[off + 0u]);
          const double t1 = double(t_buf[off + 1u]);
          const double t2 = double(t_buf[off + 2u]);
          const double t3 = double(t_buf[off + 3u]);

          const double d0 = double(float(t0 - prev_target));
          const double d1 = double(float(t1 - t0));
          const double d2 = double(float(t2 - t1));
          const double d3 = double(float(t3 - t2));

          double e_diff = double(float(t0 - smooth_env));
          double k_ar = (d0 >= 0.0) ? c588 : c592;
          smooth_env = double(float(REX_FMA(k_ar, e_diff, smooth_env)));
          const float o0 = float(double(float(c612 / smooth_env)) * double(s_buf[off + 0u]));

          e_diff = double(float(t1 - smooth_env));
          k_ar = (d1 >= 0.0) ? c588 : c592;
          smooth_env = double(float(REX_FMA(k_ar, e_diff, smooth_env)));
          const float o1 = float(double(float(c612 / smooth_env)) * double(s_buf[off + 1u]));

          e_diff = double(float(t2 - smooth_env));
          k_ar = (d2 >= 0.0) ? c588 : c592;
          smooth_env = double(float(REX_FMA(k_ar, e_diff, smooth_env)));
          const float o2 = float(double(float(c612 / smooth_env)) * double(s_buf[off + 2u]));

          e_diff = double(float(t3 - smooth_env));
          k_ar = (d3 >= 0.0) ? c588 : c592;
          smooth_env = double(float(REX_FMA(k_ar, e_diff, smooth_env)));
          const float o3 = float(double(float(c612 / smooth_env)) * double(s_buf[off + 3u]));

          StoreGuestBeVecF32Natural(chan_be + off * 4u, simde_mm_setr_ps(o0, o1, o2, o3));
          prev_target = t3;
        }

        StoreBeF32(state_rms_be, float(rms));
        StoreBeF32(state_prev_be, float(prev_target));
        StoreBeF32(state_env_be, float(smooth_env));
      }
      ctx.fpscr.disableFlushMode();
    }
  }

  ctx.r3.u64 = kTimerAddr;
  ctx.lr = 0x829354F0;
  sub_8286A308(ctx, base);

  uint8_t* const timer_cnt_ptr = REX_RAW_ADDR(kTimerCountAddr);
  const uint32_t next_cnt = LoadBeU32(timer_cnt_ptr) + 1u;
  StoreBeU32(timer_cnt_ptr, next_cnt);
  if (next_cnt == 1u) {
    ctx.r3.u64 = kTimerAddr;
    ctx.lr = 0x82935510;
    sub_8286A338(ctx, base);
    StoreBeU32(timer_cnt_ptr, 0u);
  }

  ctx.r3.s64 = 0;
  ctx.r1.u32 = prev_sp;
}
