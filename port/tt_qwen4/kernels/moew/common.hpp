// Routed experts for passes of 5..32 rows (kmoew.MoeWide), one program on 64 cores. For every active expert j of this chip:
//   h_j = silu(x @ gate_j) * (x @ up_j) * w_j(row)       work item (j, c) = tile column c of 16: one core, items dealt out in turn
//   y  += h_j @ down_j                                   core n = tile column n of 64, all experts
// ROOT reads x and the control row once and multicasts them. The h tiles go to a buffer spread over the cores (hbuf, page = item); each core reports the
// rounds it has finished to ROOT, which multicasts h in batches of BE experts, in expert order, as soon as a batch is complete: a ring of RB batches on every
// core, a slot is used again when all cores have finished with it. Meanwhile the readers keep the memory busy with the weights that come next.
#pragma once
#include <cstdint>
#include "../step_api.hpp"

constexpr uint32_t GX = 8, NT = 64, KT = 64, FT = 16, ROOT = 63, CH = 8, BE = 4, RB = 3, HB = 2048;       // CH: weight tiles a push; HB: bytes of an h tile
constexpr uint32_t CTL_WORDS = 1024, CTL_SLOTS = 2, CTL_ROWS = 258;                                       // the control row: route_merge.cpp
constexpr uint32_t cb_x = 0, cb_g = 1, cb_u = 2, cb_w = 3, cb_ctl = 4, cb_d = 5, cb_d8 = 6, cb_h = 7, cb_hr = 8, cb_g8 = 9, cb_u8 = 10, cb_y = 11, cb_s = 12;
constexpr uint32_t S_X = 0, S_BATCH = 1, S_FREE = 2, S_READ = 3;           // x is here; batches of h that are here; (ROOT) cores that have freed a slot, summed; (ROOT) x is read, the writer sends it
constexpr uint32_t ITEM_BATCH = BE * FT;                       // h tiles a batch = one round of items
#ifdef STAMPS
inline void stamp_at(uint32_t base, uint32_t k, uint32_t i) { reinterpret_cast<volatile uint32_t*>(base)[64 * k + i] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
#endif
inline uint32_t core_index() { return get_absolute_logical_y() * GX + get_absolute_logical_x(); }
