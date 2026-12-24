// A recurrent (Gated DeltaNet) layer for TWO tokens as one program on 64 cores (kgdn2.GdnPair): a token and a draft of the next one. Work split as in ../gdns/common.hpp.
// The state after one token and the state after both are written, S -> slot 0 and slot 1, the convolution's history to rows 0..2 and 8..10; which of them is right is known
// when the draft has been checked, and the next pass reads that one (sel: 0 or 1). So taking a draft back costs nothing.
//   n = q0, k0, q1, k1 (rows, normalized); A = n S; P = n n^T; s = 1 / sqrt(128)
//   U0 = b0 (v0 - e0 A1)                         O0 = s (e0 A0 + P01 U0)
//   U1 = b1 (v1 - e1 (e0 A3 + P31 U0))           O1 = s (e1 (e0 A2 + P21 U0) + P23 U1)
//   S1 = e0 S + k0^T U0                          S2 = e1 e0 S + k0^T e1 U0 + k1^T U1          all from the old S, through one table of coefficients (cb_C)
#pragma once
#include <cstdint>
#include "../step_api.hpp"
constexpr uint32_t GX = 8, NT = 64, COORD = 63, NHEAD = 16, NCOL = NT - NHEAD, SLOTS = 4, KT = 64, CH = 8, WIN = 194, CONV = 128, F = 4096, PR = 2, SLOT_ROW = 8;
constexpr uint32_t cb_xs = 0, cb_w = 1, cb_wo = 2, cb_H = 3, cb_T = 4, cb_p = 5, cb_c = 6, cb_qk = 7, cb_v = 8, cb_z = 9, cb_ab = 10, cb_S = 11, cb_So = 12, cb_nw = 13,
    cb_one = 14, cb_sq = 15, cb_inv = 16, cb_n = 17, cb_kT = 18, cb_qs = 19, cb_pp = 20, cb_eb = 21, cb_C = 22, cb_O = 23, cb_U = 24, cb_y = 25, cb_ys = 26, cb_o = 27,
    cb_Sx = 28, cb_s = 29, cb_pk = 30;                         // Sx: the memory of S, read exactly; pk: p again, for the compute kernel itself
constexpr uint32_t S_QK = 0, S_V = 1, S_Z = 2, S_AB = 3, S_Y = 4, S_OUT = 5, E_AT = 7 * 16 + 9;                                       // E_AT: a place in cb_C that meets only zeros
inline uint32_t core_index() { return get_absolute_logical_y() * GX + get_absolute_logical_x(); }
