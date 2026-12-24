// Attention output: one tile row of keys or values (32 positions x 256 channels) into cb.
#pragma once
#include "common.hpp"
#include "../step_dm.hpp"

#ifdef SPARSE
#include "../kvw/tile_row.hpp"
#else
template <typename A>
inline void tile_row(const A& a, uint32_t cb, uint32_t j) {
    cb_reserve_back(cb, 8);
    for (uint32_t t = 0; t < 8; t++) noc_async_read(a.get_noc_addr(8 * j + t), get_write_ptr(cb) + t * 2048, 2048);
    noc_async_read_barrier();
    cb_push_back(cb, 8);
}
#endif
