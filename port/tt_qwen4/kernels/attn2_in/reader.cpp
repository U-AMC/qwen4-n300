// Attention input, reader. Common args: addresses of W, the 4 norm weights (q, k, indexer q, indexer key), rope rows, block rope rows, position.
#include "common.hpp"
#include "../step_dm.hpp"

inline void fill_rows(uint32_t tile, uint32_t from, uint32_t first, uint32_t rows) {           // 32 floats at from -> rows first.. of an fp32 tile
    const uint32_t* s = reinterpret_cast<const uint32_t*>(from);
    asm volatile("" ::: "memory");
    for (uint32_t f = 0; f < 2; f++)
        for (uint32_t r = first; r < first + rows; r++) {
            uint32_t* d = reinterpret_cast<uint32_t*>(tile + f * 1024 + r * 64);
            for (uint32_t i = 0; i < 16; i++) d[i] = s[16 * f + i];
        }
}

void kernel_main() {
    constexpr auto w_a = TensorAccessorArgs<0>();
    constexpr auto n_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto r_a = TensorAccessorArgs<n_a.next_compile_time_args_offset()>();
    constexpr auto b_a = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    constexpr auto p_a = TensorAccessorArgs<b_a.next_compile_time_args_offset()>();
    const uint32_t c = core_index(), tb = get_tile_size(cb_w);
    if (c < NN) {
        if (c == 2) return;                                    // the value needs neither norm nor position
#ifdef DRAFT
        if (c > 2) return;
#endif
        const uint32_t n = width(c), rows = c == 0 ? 8 : c == 3 ? 4 : 1, two = c == 4 ? 1 : PR, s = get_write_ptr(cb_s), D = n * 32 * 4;      // D: bytes of a row of a head
        const auto nw = TensorAccessor(n_a, arg(c < 2 ? 1 + c : c), F);
        noc_async_read(TensorAccessor(p_a, arg(7), 32).get_noc_addr(0), s, 32);
        for (uint32_t t = 0; t < n; t++)
            for (uint32_t f = 0; f < 2; f++) noc_async_read(nw.get_noc_addr(t, f * 1024), s + 512 + t * 128 + f * 64, 64);
        noc_async_read_barrier();
        const uint32_t pos = reinterpret_cast<words>(s)[0], at = c < 3 ? 0 : 2 * 1024;         // rope row: cos | sin of 256 channels, cos | sin of 128
        for (uint32_t r = 0; r < two; r++)
            for (uint32_t k = 0; k < 2; k++) {                 // the first 64 channels of cos, of sin; the others do not turn
                if (c == 4) noc_async_read(TensorAccessor(b_a, arg(6), 1024).get_noc_addr(pos / 4 % 8, k * D), s + 2048 + k * 256, 256);
                else noc_async_read(TensorAccessor(r_a, arg(5), 3072).get_noc_addr(r, at + k * D), s + 2048 + r * 512 + k * 256, 256);
            }
        noc_async_read_barrier();
        cb_reserve_back(cb_nw, n);
        for (uint32_t t = 0; t < n; t++) fill_rows(get_write_ptr(cb_nw) + t * F, s + 512 + t * 128, 0, two * rows);
        cb_push_back(cb_nw, n);
        cb_reserve_back(cb_ro, 4);
        for (uint32_t r = 0; r < two; r++)
            for (uint32_t t = 0; t < 4; t++) fill_rows(get_write_ptr(cb_ro) + t * F, s + 2048 + r * 512 + t * 128, r * rows, rows);
        asm volatile("" ::: "memory");
        cb_push_back(cb_ro, 4);
        if (c == 4) {                                          // row 0: a quarter of rows 0..3
            cb_reserve_back(cb_pool, 1);
            words z = reinterpret_cast<words>(get_write_ptr(cb_pool));
            for (uint32_t i = 0; i < 512; i++) z[i] = 0;
            z[0] = z[1] = 0x3e803e80u;                         // bf16
            cb_push_back(cb_pool, 1);
        }
        return;
    }
    const auto w = TensorAccessor(w_a, arg(0), tb);
    for (uint32_t u = c - NN; u < ITEMS; u += NCOL) stream(w, cb_w, item(u).j, WIN, tb);
}
