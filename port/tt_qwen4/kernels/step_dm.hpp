// Helpers of the data-movement kernels for few rows. Common args 0..5 of the kernel: mcast corners (x0 y0 x1 y1), COORD (x y).
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"
#include "cast.hpp"

typedef volatile tt_l1_ptr uint32_t* words;
inline uint32_t arg(uint32_t i) { return get_common_arg_val<uint32_t>(i); }
inline words sem(uint32_t i) { return reinterpret_cast<words>(get_semaphore(i)); }
inline uint64_t others(uint32_t a) {                           // the same address on the other 63 cores
    return noc_index == 0 ? get_noc_multicast_addr(arg(0), arg(1), arg(2), arg(3), a) : get_noc_multicast_addr(arg(2), arg(3), arg(0), arg(1), a);
}
inline void raise_all(uint32_t i) {                            // the end of a transaction (cast.hpp); arrives after the data
    cast_flag(get_semaphore(i), others(get_semaphore(i)), 1);
}
template <typename A>
inline void stream(const A& a, uint32_t cb, uint32_t page, uint32_t step, uint32_t tb) {       // KT tiles: page, page + step, ...
    for (uint32_t k = 0; k < KT; k += CH) {
        cb_reserve_back(cb, CH);
        for (uint32_t t = 0; t < CH; t++) noc_async_read(a.get_noc_addr(page + (k + t) * step), get_write_ptr(cb) + t * tb, tb);
        noc_async_read_barrier();
        cb_push_back(cb, CH);
    }
}
