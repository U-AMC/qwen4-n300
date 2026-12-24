// Experts, reader: the gate columns of this core's work items, then the down columns of all experts, ahead of time as far as the buffer goes.
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"
#include "common.hpp"

#ifdef STAMPS
#define STAMP(i) stamp_at(get_write_ptr(cb_s), 0, i)
#else
#define STAMP(i)
#endif

template <typename A>
inline void stream(const A& a, uint32_t cb, uint32_t page, uint32_t step, uint32_t n, uint32_t tb) {       // n tiles: page, page + step, ...
    for (uint32_t k = 0; k < n; k += CH) {
        cb_reserve_back(cb, CH);
#ifndef SKIP_READ
        for (uint32_t t = 0; t < CH; t++) noc_async_read(a.get_noc_addr(page + (k + t) * step), get_write_ptr(cb) + t * tb, tb);
        noc_async_read_barrier();
#endif
        cb_push_back(cb, CH);
    }
}

void kernel_main() {
    STAMP(0);
    constexpr auto g_a = TensorAccessorArgs<0>();
    constexpr auto d_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto gs_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();
    constexpr auto ds_a = TensorAccessorArgs<gs_a.next_compile_time_args_offset()>();
    const uint32_t core = core_index(), tb = get_tile_size(cb_g), t8 = get_tile_size(cb_g8);
    const auto g = TensorAccessor(g_a, get_common_arg_val<uint32_t>(1), tb);
    const auto d = TensorAccessor(d_a, get_common_arg_val<uint32_t>(2), tb);
    const auto gs = TensorAccessor(gs_a, get_common_arg_val<uint32_t>(3), t8);
    const auto ds = TensorAccessor(ds_a, get_common_arg_val<uint32_t>(4), t8);
    const Ctl ctl{reinterpret_cast<words>(get_common_arg_val<uint32_t>(0))};
    cb_reserve_back(cb_x, KT);
    cb_push_back(cb_x, KT);
    const uint32_t count = ctl.count();
    for (uint32_t i = core; i < count * FT; i += NT) {
        const uint32_t e = ctl.slot(i / FT), c = i % FT;
        if (e == PER_CHIP) stream(gs, cb_g8, c, 2 * FT, KT, t8);
        else stream(g, cb_g, e * KT * 2 * FT + c, 2 * FT, KT, tb);
    }
    STAMP(1);
    for (uint32_t j = 0; j < count; j++) {
        const uint32_t e = ctl.slot(j);
        if (e == PER_CHIP) stream(ds, cb_d8, core, NT, FT, t8);
        else stream(d, cb_d, e * FT * NT + core, NT, FT, tb);
    }
    STAMP(2);
}
