// Experts, writer: the up columns of this core's work items (on the other NoC than the reader), their routing weights, then h: the rows in use of every
// item -> COORD, which multicasts all of h; then the output tile. Common args: ctl, mcast corners (x0 y0 x1 y1), COORD (x y), addresses of up, shared up, y.
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"
#include "common.hpp"
#include "../cast.hpp"
#include "../packed.hpp"

#ifdef STAMPS
#define STAMP(i) stamp_at(get_write_ptr(cb_s), 1, i)
#else
#define STAMP(i)
#endif
inline uint32_t arg(uint32_t i) { return get_common_arg_val<uint32_t>(i); }
inline words sem(uint32_t i) { return reinterpret_cast<words>(get_semaphore(i)); }
inline uint64_t others(uint32_t a) {                           // the same address on the other 63 cores
    return noc_index == 0 ? get_noc_multicast_addr(arg(1), arg(2), arg(3), arg(4), a) : get_noc_multicast_addr(arg(3), arg(4), arg(1), arg(2), a);
}

void kernel_main() {
    STAMP(0);
    constexpr auto g_a = TensorAccessorArgs<0>();
    constexpr auto gs_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto y_a = TensorAccessorArgs<gs_a.next_compile_time_args_offset()>();
    const uint32_t core = core_index(), tb = get_tile_size(cb_u), t8 = get_tile_size(cb_u8);
    const auto g = TensorAccessor(g_a, arg(7), tb);
    const auto gs = TensorAccessor(gs_a, arg(8), t8);
    const Ctl ctl{reinterpret_cast<words>(arg(0))};
    const uint64_t to_coord = get_noc_addr(arg(5), arg(6), 0);
    const uint32_t hs = get_write_ptr(cb_hs), items = ctl.count() * FT;
    cb_reserve_back(cb_hs, items);
    uint32_t m = 0;
    for (uint32_t i = core; i < items; i += NT, m++) {
        const uint32_t j = i / FT, c = i % FT, e = ctl.slot(j), cb = e == PER_CHIP ? cb_u8 : cb_u, t = e == PER_CHIP ? t8 : tb;
        cb_reserve_back(cb_w, 1);                              // the weight of each row, in all 32 columns
        for (uint32_t r = 0; r < PR; r++)
            for (uint32_t f = 0; f < 2; f++)
                for (uint32_t q = 0; q < 16; q++) reinterpret_cast<words>(get_write_ptr(cb_w) + f * 1024 + r * 64)[q] = ctl.weight(j, r);
        cb_push_back(cb_w, 1);
        for (uint32_t k = 0; k < KT; k += CH) {
            cb_reserve_back(cb, CH);
#ifndef SKIP_READ
            for (uint32_t q = 0; q < CH; q++) {
                const uint32_t page = (k + q) * 2 * FT + FT + c;
                noc_async_read(e == PER_CHIP ? gs.get_noc_addr(page) : g.get_noc_addr(e * KT * 2 * FT + page), get_write_ptr(cb) + q * t, t);
            }
            noc_async_read_barrier();
#endif
            cb_push_back(cb, CH);
        }
        cb_wait_front(cb_h, 1);                                // bf16: 32 bytes a row and face
        for (uint32_t r = 0; r < PR; r++)
            for (uint32_t f = 0; f < 2; f++) noc_async_write(get_read_ptr(cb_h) + f * 512 + r * 32, to_coord + hs + i * 256 + f * 128 + r * 32, 32);
        noc_async_write_barrier();
        cb_pop_front(cb_h, 1);
        noc_semaphore_inc(to_coord + get_semaphore(S_H), 1);
        STAMP(1 + m);
    }
    if (core == COORD) {
        noc_semaphore_wait(sem(S_H), items);
        STAMP(5);
        cast_begin();
        cast(hs, others(hs), items * 256, true);
        cast_flag(get_semaphore(S_HS), others(get_semaphore(S_HS)), 1);
    }
    noc_semaphore_wait(sem(S_HS), 1);
    STAMP(6);
    cb_push_back(cb_hs, items);
    cb_wait_front(cb_y, 1);
    STAMP(7);
#ifdef STAMPS
    noc_async_write(get_write_ptr(cb_s), TensorAccessor(y_a, arg(9), 4096).get_noc_addr(core), 1024);
#elif defined(PACKED)
    pk_write(TensorAccessor(y_a, arg(9), PK_PAGE), get_read_ptr(cb_y), core, PR);
#else
    noc_async_write(get_read_ptr(cb_y), TensorAccessor(y_a, arg(9), 4096).get_noc_addr(core), 4096);
#endif
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
