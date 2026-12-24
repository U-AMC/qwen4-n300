// Hyper-connections for passes of 5..32 rows (khcx.HcWide): the write of one layer and the read of the next as one program on 64 cores. Core c keeps tile column c
// of the residual R (4 branches) in its own memory and works on that column; what travels is small.
//   write   R_b += y * 2 sigmoid(logit b), in place                          (WRITE; logits cc: a copy on every core)
//   norms   every core sends the row sums of its squares to COORD, which sends 1 / rms of every row and branch to all
//   d       = sum_b (R_b / rms_b) @ down_b: every core its share of the DN columns, core ADDER[n] adds up column n; columns 0..7 -> lo = silu(d), 8 -> the new cc
//   x       = sum_b sigmoid(lo @ up_b) * R_b / rms_b * w_b                   (lo and cc reach all cores by way of COORD)
// Meanwhile the weights of this step are on their way from DRAM. Defines: TR (rows), DN (9, or 8 without logits), NN (down columns a round), WRITE.
#pragma once
#include <cstdint>
#include "../step_api.hpp"
constexpr uint32_t GX = 8, NT = 64, COORD = 63, LRT = 8, F = 4096, KT = 64, CH = 8;
constexpr uint32_t cb_R = 0, cb_R2 = 1, cb_y = 2, cb_c = 3, cb_k = 4, cb_sq = 5, cb_g = 6, cb_gs = 7, cb_io = 8, cb_z = 9, cb_w = 10, cb_Rn = 11, cb_Rw = 12, cb_dn = 13,
    cb_dp = 14, cb_ds = 15, cb_do = 16, cb_dc = 17, cb_lo = 18, cb_up = 19, cb_xa = 20, cb_xo = 21, cb_s = 22;      // R2: the memory of R, for the new values
// constant tiles in cb_k: E_b = ones in rows b and 16 + b (a logit comes in two parts, khc.two_parts); S_b = ones in row b; W = ones at (b, row) with row % 4 = b
constexpr uint32_t K_E = 0, K_S = 4, K_W = 8, K_ALL = 9;
constexpr uint32_t S_G = 0, S_Z = 1, S_D = 2, S_L = 3, S_LO = 4;
#ifdef STAMPS
inline void stamp_at(uint32_t base, uint32_t k, uint32_t i) { reinterpret_cast<volatile uint32_t*>(base)[64 * k + i] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
#endif
// the down columns go out in groups of NN; every core starts with another group, so that all collecting cores receive at the same time
inline uint32_t group(uint32_t c, uint32_t k) { return (c + k) % (DN / NN) * NN; }
inline uint32_t core_index() { return get_absolute_logical_y() * GX + get_absolute_logical_x(); }
// The core that adds up down column n: one in every row and column of the grid (the ninth half a row away from the fourth), because what 64 cores send to one
// row of cores shares that row's links. khcx.ADDERS is the same list.
constexpr uint32_t ADDER[9] = {7, 14, 21, 28, 35, 42, 49, 56, 24};
inline uint32_t column_of(uint32_t c) {                        // the down column core c adds up, or DN
    for (uint32_t n = 0; n < DN; n++)
        if (ADDER[n] == c) return n;
    return DN;
}
