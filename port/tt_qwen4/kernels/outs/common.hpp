// Output projection of a layer for passes of at most 4 rows (kouts.OutStep), one program on 64 cores: y = heads @ w, this chip's heads (KT tiles).
// Core c turns heads tile c (and c + 64, ..) into bf16 and sends the rows in use to COORD, which multicasts all of them once, as tiles of 4 rows;
// meanwhile it reads its weight column c; the result is written packed (packed.hpp).
#pragma once
#include <cstdint>
constexpr uint32_t GX = 8, NT = 64, COORD = 63, CH = 8;
constexpr uint32_t cb_in = 0, cb_b = 1, cb_xs = 2, cb_w = 3, cb_y = 4;
constexpr uint32_t S_X = 0, S_ALL = 1;
inline uint32_t core_index() { return get_absolute_logical_y() * GX + get_absolute_logical_x(); }
