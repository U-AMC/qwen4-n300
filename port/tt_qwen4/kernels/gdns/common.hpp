// A recurrent (Gated DeltaNet) layer for ONE token as one program on 64 cores (kgdns.GdnStep), state update included. This chip: 16 value heads h, 8 q/k heads
// h / 2, 128 channels each. x is on every core already (khc.HcStep, share=True).
//   cores 16..63: input columns j = 48 s + core - 16, s = 0..3:  p = x @ W[:, j]; j < 128 (q, k, v): silu(sum_k E_k tap_k), E = the last 3 inputs, p;
//                 j >= 128 (z): as it is. Row 0 goes to the head that needs it. Core 0, 1: the columns with alpha and beta of all heads.
//   cores 0..15, one head:   qn = q / |q| / sqrt(128), kn = k / |k|, e = exp(a softplus(alpha + dt)), b = sigmoid(beta)
//                 U = b (v - e kn S),  O = e qn S + (qn . kn) U,  S <- e S + kn^T U,  y = O / rms(O) * w * sigmoid(z)
//   all cores:    y of all heads (COORD collects and multicasts it) @ output column c, written packed (packed.hpp)
#pragma once
#include <cstdint>
#include "../step_api.hpp"
constexpr uint32_t GX = 8, NT = 64, COORD = 63, NHEAD = 16, NCOL = NT - NHEAD, SLOTS = 4, KT = 64, CH = 8, WIN = 194, CONV = 128, F = 4096;
constexpr uint32_t cb_xs = 0, cb_w = 1, cb_wo = 2, cb_H = 3, cb_T = 4, cb_p = 5, cb_c = 6, cb_qk = 7, cb_v = 8, cb_z = 9, cb_ab = 10, cb_S = 11, cb_So = 12, cb_nw = 13,
    cb_one = 14, cb_sq = 15, cb_inv = 16, cb_n = 17, cb_kT = 18, cb_qs = 19, cb_pp = 20, cb_eb = 21, cb_C = 22, cb_O = 23, cb_U = 24, cb_y = 25, cb_ys = 26, cb_o = 27,
    cb_Sx = 28, cb_s = 29;                                     // Sx: the memory of S, read exactly
constexpr uint32_t S_QK = 0, S_V = 1, S_Z = 2, S_AB = 3, S_Y = 4, S_OUT = 5;
#ifdef STAMPS
inline void stamp_at(uint32_t base, uint32_t k, uint32_t i) { reinterpret_cast<volatile uint32_t*>(base)[64 * k + i] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
#endif
inline uint32_t core_index() { return get_absolute_logical_y() * GX + get_absolute_logical_x(); }
