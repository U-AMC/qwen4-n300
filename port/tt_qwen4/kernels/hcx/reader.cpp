// Wide hyper-connection step, reader: this column of the increment, of the norm weights and of the down weights; then hands over what other cores send.
// Common args: addresses of wfull, dnw, y.
#include "common.hpp"
#include "../step_dm.hpp"
#ifdef STAMPS
#define STAMP(i) stamp_at(get_write_ptr(cb_s), 0, i)
#else
#define STAMP(i)
#endif
inline void arrived(uint32_t s, uint32_t n, uint32_t cb, uint32_t tiles) {
    cb_reserve_back(cb, tiles);
    noc_semaphore_wait_min(sem(s), n);
    cb_push_back(cb, tiles);
}

void kernel_main() {
    STAMP(0);
    constexpr auto w_a = TensorAccessorArgs<0>();
    constexpr auto d_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    const uint32_t c = core_index(), td = get_tile_size(cb_dn);
    const auto w = TensorAccessor(w_a, arg(0), F);
    const auto d = TensorAccessor(d_a, arg(1), td);
#ifdef WRITE
    constexpr auto y_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();
    cb_reserve_back(cb_y, 1);
    const uint32_t y = get_write_ptr(cb_y);
    noc_async_read(TensorAccessor(y_a, arg(2), F).get_noc_addr(c), y, F);
    noc_async_read_barrier();
    for (uint32_t r = TR; r < 32; r++)                         // nothing is ever written to the rows not in use
        for (uint32_t f = 0; f < 2; f++)
            for (uint32_t i = 0; i < 16; i++) reinterpret_cast<words>(y)[(r / 16 * 2 + f) * 256 + r % 16 * 16 + i] = 0;
    cb_push_back(cb_y, 1);
#endif
    STAMP(1);
    cb_reserve_back(cb_w, 4);
    for (uint32_t b = 0; b < 4; b++) noc_async_read(w.get_noc_addr(b * NT + c), get_write_ptr(cb_w) + b * F, F);
    cb_reserve_back(cb_dn, 4 * DN);
    for (uint32_t n = 0, o = get_write_ptr(cb_dn); n < DN; n += NN)
        for (uint32_t b = 0; b < 4; b++)
            for (uint32_t q = 0; q < NN; q++, o += td) noc_async_read(d.get_noc_addr((b * NT + c) * DN + n + q), o, td);
    noc_async_read_barrier();
    cb_push_back(cb_w, 4);
    cb_push_back(cb_dn, 4 * DN);
    STAMP(2);
    arrived(S_Z, 1, cb_z, 1);
    STAMP(3);
    if (column_of(c) < DN) arrived(S_D, NT, cb_ds, NT);
    STAMP(4);
    arrived(S_LO, 1, cb_lo, LRT);
    STAMP(5);
}
