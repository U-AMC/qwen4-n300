// Sparse attention gather: 8 blocks of the 8-bit cache -> one row of Bfp8_b tiles (tile row j of row r, K/V head h -> user NKV * r + h of dst,
// Bfp8_b TILE [NKV * T, 1, SG, W]). Same items as reader.cpp. The cache keeps the bytes as a tile does (kvw/rows.cpp), so this only moves words:
// tile = 64 exponents (16 a face), then 4 faces of 16 x 16 bytes; block s of 8 fills rows 4 s .. 4 s + 3.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

static inline void copy64(const uint32_t* s, uint32_t* d) {
    for (uint32_t k = 0; k < 2; k++, s += 8, d += 8) {
        const uint32_t a0 = s[0], a1 = s[1], a2 = s[2], a3 = s[3], a4 = s[4], a5 = s[5], a6 = s[6], a7 = s[7];
        d[0] = a0; d[1] = a1; d[2] = a2; d[3] = a3; d[4] = a4; d[5] = a5; d[6] = a6; d[7] = a7;
    }
}

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0), ROWS = get_compile_time_arg_val(1), SGT = get_compile_time_arg_val(2);
    constexpr uint32_t NKV = get_compile_time_arg_val(3), TB = 1088, BB = 136 * WT, G = 2 * WT;
    constexpr auto d_a = TensorAccessorArgs<4>();
    const auto da = TensorAccessor(d_a, get_arg_val<uint32_t>(0), TB);
    const uint32_t n_items = get_arg_val<uint32_t>(1), o_l1 = get_write_ptr(2);
    for (uint32_t it = 0; it < n_items; it++) {
        const uint32_t u = NKV * get_arg_val<uint32_t>(2 + 4 * it) + get_arg_val<uint32_t>(3 + 4 * it);
        for (uint32_t j = get_arg_val<uint32_t>(4 + 4 * it); j < ROWS; j += get_arg_val<uint32_t>(5 + 4 * it)) {
            cb_wait_front(1, 1);
            asm volatile("" ::: "memory");
            const uint32_t w = get_read_ptr(1);
            for (uint32_t s = 0; s < 8; s++) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(w + s * BB);
                const uint32_t half = s / 4 * 2, fr = s % 4;                  // upper or lower faces; 4 rows inside the face
                for (uint32_t g = 0; g < G; g++)
                    copy64(src + 16 * g, reinterpret_cast<uint32_t*>(o_l1 + g / 2 * TB + 64 + (half + g % 2) * 256 + fr * 64));
                const uint32_t* e = src + 16 * G;                             // exponents: [row i][group g] -> 4 rows of a group in one word
                for (uint32_t g = 0; g < G; g += 4) {
                    const uint32_t a = e[g / 4], b = e[G / 4 + g / 4], c = e[G / 2 + g / 4], d = e[3 * G / 4 + g / 4];
                    uint32_t* t0 = reinterpret_cast<uint32_t*>(o_l1 + g / 2 * TB + half * 16 + fr * 4);
                    uint32_t* t1 = t0 + TB / 4;
                    t0[0] = (a & 0xFF) | (b & 0xFF) << 8 | (c & 0xFF) << 16 | d << 24;
                    t0[4] = (a >> 8 & 0xFF) | (b & 0xFF00) | (c & 0xFF00) << 8 | (d & 0xFF00) << 16;
                    t1[0] = (a >> 16 & 0xFF) | (b >> 8 & 0xFF00) | (c & 0xFF0000) | (d & 0xFF0000) << 8;
                    t1[4] = a >> 24 | (b >> 16 & 0xFF00) | (c >> 8 & 0xFF0000) | (d & 0xFF000000);
                }
            }
            asm volatile("" ::: "memory");
            (void)*reinterpret_cast<volatile uint32_t*>(o_l1 + (WT - 1) * TB + TB - 4);
            for (uint32_t c = 0; c < WT; c++) noc_async_write(o_l1 + c * TB, da.get_noc_addr((u * SGT + j) * WT + c), TB);
            noc_async_write_barrier();
            cb_pop_front(1, 1);
        }
    }
}
