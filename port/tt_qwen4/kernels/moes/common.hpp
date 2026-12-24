// Routed experts for passes of at most 4 rows (kmoes.MoeStep), one program on 64 cores. For every active expert j of this chip:
//   h_j = silu(x @ gate_j) * (x @ up_j) * w_j(row)       work item (j, c) = tile column c of 16: one core, items dealt out in turn
//   y  += h_j @ down_j                                   core n = tile column n of 64, all experts
// x and the control words (which experts, their weights) are already on every core (khc.HcStep, router). Of h only the rows in use travel: to COORD,
// which multicasts all of h once. x and h are in tiles of 4 rows. Slot PER_CHIP is the shared expert, BFP8 weights of its own.
#pragma once
#include <cstdint>

constexpr uint32_t GX = 8, NT = 64, KT = 64, FT = 16, COORD = 63, CH = 8, MOST = 8 * PR + 1;       // CH: weight tiles a push
constexpr uint32_t cb_x = 0, cb_g = 1, cb_u = 2, cb_w = 3, cb_d = 4, cb_d8 = 5, cb_hs = 6, cb_h = 7, cb_y = 8, cb_g8 = 9, cb_u8 = 10, cb_s = 11;
constexpr uint32_t S_H = 0, S_HS = 1;
typedef volatile uint32_t* words;

#ifdef STAMPS
inline void stamp_at(uint32_t base, uint32_t k, uint32_t i) { reinterpret_cast<words>(base)[64 * k + i] = *reinterpret_cast<words>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
#endif
inline uint32_t core_index() { return get_absolute_logical_y() * GX + get_absolute_logical_x(); }
struct Ctl {                                                   // see route.hpp: make_ctl
    words p;
    uint32_t count() const { return p[0]; }
    uint32_t slot(uint32_t j) const { return p[2 + j]; }
    uint32_t weight(uint32_t j, uint32_t r) const { return p[2 + MOST + j * PR + r]; }
};
