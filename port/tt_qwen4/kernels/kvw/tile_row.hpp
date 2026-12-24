// 8 blocks of the 8-bit caches (4 positions x 256 channels each, kvw/rows.cpp) -> one tile row of keys or values: 8 Bfp8_b tiles.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t BB = 1088, G = 16;                          // bytes a block of 4 positions, groups of 16 channels
// 2 N words from src: the first N to dst, the rest `face` bytes behind (one row of a tile lies in two faces)
template <uint32_t N>
inline void copy_face_rows(uint32_t src, uint32_t dst, uint32_t face) {
    const uint32_t* a = reinterpret_cast<const uint32_t*>(src);
    for (uint32_t f = 0; f < 2; f++, a += N, dst += face)
        for (uint32_t i = 0; i < N; i++) reinterpret_cast<volatile uint32_t*>(dst)[i] = a[i];
}
// tmp: 8 blocks. fetch() asks for the chosen blocks 8 j .. 8 j + 7 (ids: n of them), arrange() makes the tiles from them after a barrier and needs one itself.
// Zeros where there is no block: old memory could read as infinity, and 0 x infinity is not 0.
template <typename A>
inline void fetch(const A& a, uint32_t tmp, const volatile uint16_t* ids, uint32_t n, uint32_t j) {
    const uint32_t have = n > 8 * j ? (n - 8 * j < 8 ? n - 8 * j : 8) : 0;
    for (uint32_t s = 0; s < have; s++) noc_async_read(a.get_noc_addr(ids[8 * j + s]), tmp + s * BB, BB);
    volatile uint32_t* z = reinterpret_cast<volatile uint32_t*>(tmp + have * BB);
    for (uint32_t i = 0; i < (8 - have) * BB / 4; i++) z[i] = 0;
    if (have < 8) (void)z[(8 - have) * BB / 4 - 1];
}
// The mantissas of 4 positions x 16 channels are 64 bytes in a row in both places: this core's NoC copies them, much faster than its processor would.
inline void arrange(uint32_t tmp, uint32_t o) {
    asm volatile("" ::: "memory");
    noc_async_read_one_packet_set_state(get_noc_addr(tmp), 64);
    for (uint32_t s = 0; s < 8; s++) {
        const uint32_t src = tmp + s * BB, half = s / 4 * 2, fr = s % 4;                       // upper or lower faces; 4 rows inside the face
        const uint32_t d = o + 64 + half * 256 + fr * 64;
        for (uint32_t g = 0; g < G; g += 2) {
            noc_async_read_one_packet_with_state(src + 64 * g, d + g / 2 * 1088);
            noc_async_read_one_packet_with_state(src + 64 * g + 64, d + g / 2 * 1088 + 256);
        }
        const uint32_t* e = reinterpret_cast<const uint32_t*>(src) + 16 * G;                   // exponents: [row][group] -> 4 rows of a group in one word
        for (uint32_t g = 0; g < G; g += 4) {
            const uint32_t a_ = e[g / 4], b = e[G / 4 + g / 4], c = e[G / 2 + g / 4], d = e[3 * G / 4 + g / 4];
            uint32_t* t0 = reinterpret_cast<uint32_t*>(o + g / 2 * 1088 + half * 16 + fr * 4);
            uint32_t* t1 = t0 + 1088 / 4;
            t0[0] = (a_ & 0xFF) | (b & 0xFF) << 8 | (c & 0xFF) << 16 | d << 24;
            t0[4] = (a_ >> 8 & 0xFF) | (b & 0xFF00) | (c & 0xFF00) << 8 | (d & 0xFF00) << 16;
            t1[0] = (a_ >> 16 & 0xFF) | (b >> 8 & 0xFF00) | (c & 0xFF0000) | (d & 0xFF0000) << 8;
            t1[4] = a_ >> 24 | (b >> 16 & 0xFF00) | (c >> 8 & 0xFF0000) | (d & 0xFF000000);
        }
    }
    asm volatile("" ::: "memory");
    (void)*reinterpret_cast<volatile uint32_t*>(o + 7 * 1088 + 60);                            // read back: in L1 before anyone is told
}
template <typename A>
inline void tile_row(const A& a, uint32_t cb, uint32_t tmp, const volatile uint16_t* ids, uint32_t n, uint32_t j) {
    cb_reserve_back(cb, 8);
    fetch(a, tmp, ids, n, j);
    noc_async_read_barrier();
    arrange(tmp, get_write_ptr(cb));
    noc_async_read_barrier();
    cb_push_back(cb, 8);
}
// tile rows j0 .. j1 - 1, while the blocks of the next one are on their way; tmp: 2 x 8 blocks
template <typename A, typename F>
inline void tile_rows(const A& a, uint32_t cb, uint32_t tmp, const volatile uint16_t* ids, uint32_t n, uint32_t j0, uint32_t j1, F before) {
    if (j0 >= j1) return;
    fetch(a, tmp, ids, n, j0);
    noc_async_read_barrier();
    for (uint32_t j = j0, k = 0; j < j1; j++, k ^= 1) {
        before(j);
        cb_reserve_back(cb, 8);
        if (j + 1 < j1) fetch(a, tmp + (k ^ 1) * 8 * BB, ids, n, j + 1);
        arrange(tmp + k * 8 * BB, get_write_ptr(cb));
        noc_async_read_barrier();
        cb_push_back(cb, 8);
    }
}
