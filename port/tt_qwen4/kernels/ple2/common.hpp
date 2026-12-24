// End of the n-gram layer for a token and a draft (kple.PleConv), one program: out = R + gv + silu(sum of 4 taps: row t - 9, t - 6, t - 3, t of nrm, times their weights).
// 4 branches x 64 tile columns = 256 items, core c does c, c + 64, ... All of it on the vector unit, so nothing is rounded on the way.
// hist keeps the 9 rows before this pass and the 2 of this pass: its rows are off .. off + 8 of what the pass before left there, off = the tokens kept of that pass (sel, word 1),
// 0 after a settle. So a commit has nothing to do.
#pragma once
#include <cstdint>
#include "../step_api.hpp"
constexpr uint32_t GX = 8, NT = 64, ITEMS = 256, F = 4096, PR = 2, TAPS = 4, HIST = 9, KT = 64, CH = 8;
constexpr uint32_t cb_T = 0, cb_W = 1, cb_g = 2, cb_R = 3, cb_o = 4, cb_s = 5;                  // taps: rows 0, 1; weights: both rows the same; g: gv; s: scratch, 2 tiles + 1
inline uint32_t core_index() { return get_absolute_logical_y() * GX + get_absolute_logical_x(); }
inline uint32_t row_at(uint32_t r) { return r / 16 * 2048 + r % 16 * 64; }                      // of the left face; the right one is 1024 further
