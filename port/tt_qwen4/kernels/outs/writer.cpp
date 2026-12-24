// Common args: mcast corners (x0 y0 x1 y1), COORD (x y), address of y.
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"
#include "common.hpp"
#include "../cast.hpp"
#include "../packed.hpp"

inline uint32_t arg(uint32_t i) { return get_common_arg_val<uint32_t>(i); }
inline volatile uint32_t* sem(uint32_t i) { return reinterpret_cast<volatile uint32_t*>(get_semaphore(i)); }
inline uint64_t others(uint32_t a) {                           // the same address on the other 63 cores
    return noc_index == 0 ? get_noc_multicast_addr(arg(0), arg(1), arg(2), arg(3), a) : get_noc_multicast_addr(arg(2), arg(3), arg(0), arg(1), a);
}

void kernel_main() {
    constexpr auto y_a = TensorAccessorArgs<0>();
    const uint32_t c = core_index(), xs = get_write_ptr(cb_xs);
    const uint64_t to_coord = get_noc_addr(arg(4), arg(5), 0);
    cb_reserve_back(cb_xs, KT);
    for (uint32_t k = c; k < KT; k += NT) {
        cb_wait_front(cb_b, 1);
        for (uint32_t r = 0; r < PR; r++)
            for (uint32_t f = 0; f < 2; f++) noc_async_write(get_read_ptr(cb_b) + f * 512 + r * 32, to_coord + xs + k * 256 + f * 128 + r * 32, 32);
        noc_async_write_barrier();
        cb_pop_front(cb_b, 1);
        noc_semaphore_inc(to_coord + get_semaphore(S_X), 1);
    }
    if (c == COORD) {
        noc_semaphore_wait(sem(S_X), KT);
        cast_begin();
        cast(xs, others(xs), KT * 256, true);
        cast_flag(get_semaphore(S_ALL), others(get_semaphore(S_ALL)), 1);
    }
    noc_semaphore_wait(sem(S_ALL), 1);
    cb_push_back(cb_xs, KT);
    cb_wait_front(cb_y, 1);
    pk_write(TensorAccessor(y_a, arg(6), PK_PAGE), get_read_ptr(cb_y), c, PR);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
