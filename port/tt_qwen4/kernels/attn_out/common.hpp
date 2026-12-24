// Attention layer for ONE token, last program on 64 cores (kattn.AttnOut): attention over up to 2,080 keys, output gate, output projection. The queries
// (one head a row) and the gates are on the cores already (attn_in). 8 heads of 256 channels, one K/V head.
//   core i: keys 32 i .. 32 i + 31 (core 0 also the last 32): e = exp(q K^T / 16), 0 behind the last key; parts e V (8 tiles) and e 1 (row sums)
//   core 8 h + t: adds the 64 parts of head h, tile column t, and of its row sum: y = sum / row sum * sigmoid(gate)
//   all cores: y of all heads (COORD collects and multicasts it) @ output column, written packed (packed.hpp)
// No maximum is taken out of the exponent: |q K^T / 16| < 76 for the norm weights of this model, so 2,080 times exp() stays below the fp32 limit.
// SPARSE: the keys are blocks of 4 positions of the 8-bit caches (kvw/rows.cpp); COORD chooses them from the lists of qsag/score_select.cpp and
// multicasts their numbers. Otherwise tile row i of the bf16 caches.
#pragma once
#include <cstdint>
#include "../step_api.hpp"
constexpr uint32_t GX = 8, NT = 64, COORD = 63, KT = 64, CH = 8, F = 4096;       // define ROWS: tile rows of keys (65)
constexpr uint32_t cb_aq = 0, cb_K = 1, cb_V = 2, cb_w = 3, cb_m = 4, cb_e = 5, cb_P = 6, cb_one = 7, cb_sy = 8, cb_sz = 9, cb_ag = 10, cb_yb = 11, cb_ys = 12,
    cb_o = 13, cb_s = 14, cb_l = 15;
constexpr uint32_t S_IDX = 0, S_P = 1, S_Y = 2, S_OUT = 3, S_CHOSEN = 4;       // CHOSEN: COORD's reader has the block numbers, its writer sends them
#ifdef STAMPS
inline void stamp_at(uint32_t base, uint32_t k, uint32_t i) { reinterpret_cast<volatile uint32_t*>(base)[64 * k + i] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
#endif
inline uint32_t core_index() { return get_absolute_logical_y() * GX + get_absolute_logical_x(); }
