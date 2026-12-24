// Wide experts, reader: x and the control row (ROOT reads them, its writer multicasts them), the gate columns of this core's items, then the down column of every expert,
// ahead of time as far as the buffers go. Common args: mcast corners, ROOT, then addresses: x, ctl, gate|up, down, shared gate|up, shared down.
#include "common.hpp"
#include "../step_dm.hpp"

template <typename A>
inline void tiles(const A& a, uint32_t cb, uint32_t page, uint32_t step, uint32_t n, uint32_t tb) {       // n tiles: page, page + step, ...
    for (uint32_t k = 0; k < n; k += CH) {
        cb_reserve_back(cb, CH);
        for (uint32_t t = 0; t < CH; t++) noc_async_read(a.get_noc_addr(page + (k + t) * step), get_write_ptr(cb) + t * tb, tb);
        noc_async_read_barrier();
        cb_push_back(cb, CH);
    }
}

void kernel_main() {
    constexpr auto x_a = TensorAccessorArgs<0>();
    constexpr auto c_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto g_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto d_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto gs_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();
    constexpr auto ds_a = TensorAccessorArgs<gs_a.next_compile_time_args_offset()>();
    const uint32_t core = core_index(), tb = get_tile_size(cb_g), t8 = get_tile_size(cb_g8), x = get_write_ptr(cb_x), c = get_write_ptr(cb_ctl);
    const auto g = TensorAccessor(g_a, arg(8), tb);
    const auto d = TensorAccessor(d_a, arg(9), tb);
    const auto gs = TensorAccessor(gs_a, arg(10), t8);
    const auto ds = TensorAccessor(ds_a, arg(11), t8);
    cb_reserve_back(cb_x, KT);
    cb_reserve_back(cb_ctl, 1);
    if (core == ROOT) {
        const auto xa = TensorAccessor(x_a, arg(6), 2048);
        for (uint32_t t = 0; t < KT; t++) noc_async_read(xa.get_noc_addr(t), x + t * 2048, 2048);
        noc_async_read(TensorAccessor(c_a, arg(7), CTL_WORDS * 4).get_noc_addr(0), c, CTL_WORDS * 4);
        noc_async_read_barrier();
        noc_semaphore_set(sem(S_READ), 1);
    }
    noc_semaphore_wait(sem(S_X), 1);
    cb_push_back(cb_x, KT);
    cb_push_back(cb_ctl, 1);
    const words ctl = reinterpret_cast<words>(c);
    const uint32_t count = ctl[0];
    for (uint32_t i = core; i < count * FT; i += NT) {
        const uint32_t e = ctl[CTL_SLOTS + i / FT];
        if (e == PER_CHIP) tiles(gs, cb_g8, i % FT, 2 * FT, KT, t8);
        else tiles(g, cb_g, e * KT * 2 * FT + i % FT, 2 * FT, KT, tb);
    }
    for (uint32_t j = 0; j < count; j++) {
        const uint32_t e = ctl[CTL_SLOTS + j];
        if (e == PER_CHIP) tiles(ds, cb_d8, core, NT, FT, t8);
        else tiles(d, cb_d, e * FT * NT + core, NT, FT, tb);
    }
}
