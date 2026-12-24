// Wide hyper-connection step, writer: this column of the up weights; everything that leaves the core. Common args: mcast corners, COORD (step_dm.hpp), then
// addresses: up, x; from index 8: xy of the adding cores. The cc buffer is cb_c.
#include "common.hpp"
#include "../step_dm.hpp"
#ifdef STAMPS
#define STAMP(i) stamp_at(get_write_ptr(cb_s), 1, i)
#else
#define STAMP(i)
#endif
inline uint64_t adder(uint32_t n, uint32_t a) { return get_noc_addr(arg(8 + 2 * n), arg(9 + 2 * n), a); }

void kernel_main() {
    STAMP(0);
    constexpr auto u_a = TensorAccessorArgs<0>();
    constexpr auto x_a = TensorAccessorArgs<u_a.next_compile_time_args_offset()>();
    const uint32_t c = core_index(), tu = get_tile_size(cb_up), gs = get_write_ptr(cb_gs), ds = get_write_ptr(cb_ds), lo = get_write_ptr(cb_lo), z = get_write_ptr(cb_z);
    const uint32_t cc = get_read_ptr(cb_c);
    const auto u = TensorAccessor(u_a, arg(6), tu);
    const uint64_t coord = get_noc_addr(arg(4), arg(5), 0);
    cb_reserve_back(cb_up, 4 * LRT);
    for (uint32_t t = 0; t < 4 * LRT; t++) noc_async_read(u.get_noc_addr(t * NT + c), get_write_ptr(cb_up) + t * tu, tu);
    cb_wait_front(cb_g, 1);                                    // rows 0..3 = branches, columns = rows of the pass
    const uint32_t g = get_read_ptr(cb_g), q = c % 8 * 4;
    for (uint32_t f = 0; f < 2; f++) noc_async_write(g + f * 1024, coord + gs + c / 8 * F + (q / 16 * 2 + f) * 1024 + q % 16 * 64, 256);
    noc_async_write_barrier();
    noc_semaphore_inc(coord + get_semaphore(S_G), 1);
    STAMP(1);
    if (c == COORD) {
        noc_semaphore_wait_min(sem(S_G), NT);
        cb_reserve_back(cb_gs, 8);
        cb_push_back(cb_gs, 8);
        cb_wait_front(cb_io, 1);
        const words i = reinterpret_cast<words>(get_read_ptr(cb_io)), o = reinterpret_cast<words>(z);
        for (uint32_t r = 0; r < 32; r++)                      // (branch, row) -> (row, branch)
            for (uint32_t b = 0; b < 4; b++) o[r / 16 * 512 + r % 16 * 16 + b] = i[r / 16 * 256 + b * 16 + r % 16];
        (void)o[512 + 15 * 16 + 3];
        cast_begin();
        cast(z, others(z), 3072, true);
        raise_all(S_Z);
    }
    noc_async_read_barrier();
    cb_push_back(cb_up, 4 * LRT);
    STAMP(2);
    for (uint32_t i = 0; i < DN / NN; i++) {
        const uint32_t n = group(c, i);
        cb_wait_front(cb_dp, NN);
        for (uint32_t k = 0; k < NN; k++) noc_async_write(get_read_ptr(cb_dp) + k * F, adder(n + k, ds + c * F), F);
        noc_async_write_barrier();
        for (uint32_t k = 0; k < NN; k++) noc_semaphore_inc(adder(n + k, get_semaphore(S_D)), 1);
        cb_pop_front(cb_dp, NN);
    }
    STAMP(3);
    const uint32_t own = column_of(c);
    if (own < DN) {
        const uint32_t o = own < LRT ? cb_do : cb_dc;
        cb_wait_front(o, 1);
        noc_async_write(get_read_ptr(o), coord + (own < LRT ? lo + own * 2048 : cc), own < LRT ? 2048 : F);
        noc_async_write_barrier();
        noc_semaphore_inc(coord + get_semaphore(S_L), 1);
    }
    if (c == COORD) {
        noc_semaphore_wait_min(sem(S_L), DN);
        cast_begin();
        cast(lo, others(lo), LRT * 2048, true);
        if (DN > LRT) cast(cc, others(cc), F, true);
        raise_all(S_LO);
    }
    STAMP(4);
    cb_wait_front(cb_xo, 1);
    STAMP(5);
#ifdef STAMPS
    noc_async_write(get_write_ptr(cb_s), TensorAccessor(x_a, arg(7), F).get_noc_addr(c), 1024);
#else
    noc_async_write(get_read_ptr(cb_xo), TensorAccessor(x_a, arg(7), F).get_noc_addr(c), F);
#endif
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
