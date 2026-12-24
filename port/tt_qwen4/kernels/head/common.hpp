// The output table for at most 4 rows (khead.HeadStep), one program on 64 cores: logits = x @ w, and the BEST largest of each row.
// khc.HcStep(share=True) comes right before: x is on every core as bf16 tiles of 4 rows. Core c does the columns c, c + 64, ..: it reads a column of w (64 tiles), multiplies,
// and its writer keeps the largest values of each row. COORD merges the 64 lists -> one page: for each row BEST keys, then BEST columns (vocabulary index on this chip), no order.
// A key is the float's bits, with the lower 31 turned over if it is negative: keys compare as signed integers.
#pragma once
#include <cstdint>
#include "../step_api.hpp"
constexpr uint32_t GX = 8, NT = 64, COORD = 63, KT = 64, CH = 16, BEST = 32, PR = ROWS;
constexpr uint32_t cb_xs = 0, cb_w = 1, cb_o = 2, cb_s = 3;     // s: my lists (PR x 2 BEST words), then on COORD the lists of all cores
constexpr uint32_t S_IN = 0;
inline uint32_t core_index() { return get_absolute_logical_y() * GX + get_absolute_logical_x(); }
