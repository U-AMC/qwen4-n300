// N-gram layer, reader. Common args: addresses of hist, nrm, gv, R, sel, 4 x weights.
#include "common.hpp"
#include "../step_dm.hpp"

void kernel_main() {
    constexpr auto h_a = TensorAccessorArgs<0>();
    constexpr auto n_a = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto g_a = TensorAccessorArgs<n_a.next_compile_time_args_offset()>();
    constexpr auto r_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto s_a = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    constexpr auto w_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();            // the same for the 4 weights
    const auto hist = TensorAccessor(h_a, arg(0), F);
    const auto nrm = TensorAccessor(n_a, arg(1), F);
    const auto gv = TensorAccessor(g_a, arg(2), F);
    const auto R = TensorAccessor(r_a, arg(3), F);
    const uint32_t old = get_write_ptr(cb_s), now = old + F, sc = now + F;                      // hist as it is, and as it will be
    noc_async_read(TensorAccessor(s_a, arg(4), 32).get_noc_addr(0), sc, 32);
    noc_async_read_barrier();
    const uint32_t off = reinterpret_cast<words>(sc)[1];
    const words z = reinterpret_cast<words>(now);
    for (uint32_t i = 0; i < F / 4; i++) z[i] = 0;
    for (uint32_t j = core_index(); j < ITEMS; j += NT) {
        cb_reserve_back(cb_T, TAPS);
        cb_reserve_back(cb_W, TAPS);
        cb_reserve_back(cb_g, 1);
        cb_reserve_back(cb_R, 1);
        const uint32_t T = get_write_ptr(cb_T), W = get_write_ptr(cb_W);
        noc_async_read(hist.get_noc_addr(j), old, F);
        noc_async_read(gv.get_noc_addr(j), get_write_ptr(cb_g), F);
        noc_async_read(R.get_noc_addr(j), get_write_ptr(cb_R), F);
        for (uint32_t f = 0; f < 2; f++) {
            noc_async_read(nrm.get_noc_addr(j, f * 1024), now + row_at(HIST) + f * 1024, PR * 64);
            for (uint32_t k = 0; k < TAPS; k++)
                for (uint32_t r = 0; r < PR; r++) noc_async_read(TensorAccessor(w_a, arg(5 + k), F).get_noc_addr(j, f * 1024), W + k * F + f * 1024 + r * 64, 64);
        }
        noc_async_read_barrier();
        cb_push_back(cb_W, TAPS);
        cb_push_back(cb_g, 1);
        cb_push_back(cb_R, 1);
        const words a = reinterpret_cast<words>(old), b = reinterpret_cast<words>(now), t = reinterpret_cast<words>(T);
        for (uint32_t f = 0; f < 2; f++) {
            for (uint32_t r = 0; r < HIST; r++) {
                const uint32_t from = (row_at(r + off) + f * 1024) / 4, to = (row_at(r) + f * 1024) / 4;
                for (uint32_t i = 0; i < 16; i++) b[to + i] = a[from + i];
            }
            for (uint32_t k = 0; k < TAPS; k++)
                for (uint32_t r = 0; r < PR; r++) {
                    const uint32_t from = (row_at(3 * k + r) + f * 1024) / 4, to = (k * F + f * 1024 + r * 64) / 4;
                    for (uint32_t i = 0; i < 16; i++) t[to + i] = b[from + i];
                }
        }
        (void)t[(TAPS - 1) * F / 4 + 256 + 31];                // read back: in L1 before anyone else looks
        (void)b[(row_at(HIST - 1) + 1024) / 4 + 15];
        cb_push_back(cb_T, TAPS);
        noc_async_write(now, hist.get_noc_addr(j), F);
        noc_async_write_barrier();                             // the scratch is used again
    }
}
