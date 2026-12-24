// Hyper-connection step, reader: the increment, and the weights of this column from DRAM. The constants, the residual and the inject logits are
// already in this core's memory (khc.HcStep).
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"
#include "common.hpp"
#include "../packed.hpp"

#ifdef STAMPS
#define STAMP(i) stamp_at(get_write_ptr(cb_s), 0, i)
#else
#define STAMP(i)
#endif

template <typename A>
inline void rd(const A& a, uint32_t cb, uint32_t at, uint32_t page, uint32_t tb) { noc_async_read(a.get_noc_addr(page), get_write_ptr(cb) + at * tb, tb); }
inline void here(uint32_t cb, uint32_t n) { cb_reserve_back(cb, n); cb_push_back(cb, n); }

void kernel_main() {
    STAMP(0);
    constexpr auto d_a = TensorAccessorArgs<0>();
    constexpr auto w_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();
    constexpr auto u_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    const uint32_t c = core_index(), F = 4096, td = get_tile_size(cb_dn), tu = get_tile_size(cb_up);
    const auto d = TensorAccessor(d_a, get_common_arg_val<uint32_t>(0), td);
    const auto w = TensorAccessor(w_a, get_common_arg_val<uint32_t>(1), F);
    const auto u = TensorAccessor(u_a, get_common_arg_val<uint32_t>(2), tu);
    here(cb_k, K_ALL);
    here(cb_R, 4);
#ifdef WRITE
    constexpr auto y_a = TensorAccessorArgs<u_a.next_compile_time_args_offset()>();
    here(cb_c, 1);
    const auto y = TensorAccessor(y_a, get_common_arg_val<uint32_t>(3), F);
    cb_reserve_back(cb_y, YP);
#ifdef PACKED                                                  // YP parts, one from each chip, rows in use only
    for (uint32_t p = 0; p < YP; p++)
        for (uint32_t r = 0; r < PR; r++)
            for (uint32_t f = 0; f < 2; f++) noc_async_read(y.get_noc_addr(p * 2 * PR + pk_page(r, c), pk_at(c, f)), get_write_ptr(cb_y) + p * F + f * 1024 + r * 64, 64);
#else
    rd(y, cb_y, 0, c, F);
#endif
    noc_async_read_barrier();
    for (uint32_t f = 0; f < 2 * YP; f++) {                    // the increment has no meaning in rows PR..3: zero, so that nothing is added there
        volatile uint32_t* z = reinterpret_cast<volatile uint32_t*>(get_write_ptr(cb_y) + f / 2 * F + f % 2 * 1024);
        for (uint32_t i = 16 * PR; i < 64; i++) z[i] = 0;
    }
    cb_push_back(cb_y, YP);
#endif
    STAMP(1);
    cb_reserve_back(cb_w, 4);
    for (uint32_t b = 0; b < 4; b++)                           // rows 0..3 of the two upper faces are all that is used
        for (uint32_t f = 0; f < 2; f++) noc_async_read(w.get_noc_addr(b * NT + c, f * 1024), get_write_ptr(cb_w) + b * F + f * 1024, 256);
#ifdef SKIP_READ
#define rd(...)
#endif
    for (uint32_t g = 0; g < DN / NN; g++) {                   // down weights by matmul group: 4 branches x NN tiles
        cb_reserve_back(cb_dn, 4 * NN);
        for (uint32_t b = 0; b < 4; b++)
            for (uint32_t q = 0; q < NN; q++) rd(d, cb_dn, b * NN + q, (b * NT + c) * DN + g * NN + q, td);
        noc_async_read_barrier();
        if (g == 0) cb_push_back(cb_w, 4);
        cb_push_back(cb_dn, 4 * NN);
        STAMP(2 + g);
    }
    for (uint32_t b = 0; b < 4; b++) {
        cb_reserve_back(cb_up, LRT);
        for (uint32_t t = 0; t < LRT; t++) rd(u, cb_up, t, (b * LRT + t) * NT + c, tu);
        noc_async_read_barrier();
        cb_push_back(cb_up, LRT);
        STAMP(5 + b);
    }
#ifdef ROUTE
    const auto t = TensorAccessor(TensorAccessorArgs<RT_ARGS>(), get_common_arg_val<uint32_t>(4), F);
    cb_reserve_back(cb_rt, DN);
    for (uint32_t n = 0; n < DN; n++) rd(t, cb_rt, n, c * DN + n, F);
    noc_async_read_barrier();
    cb_push_back(cb_rt, DN);
#endif
}
