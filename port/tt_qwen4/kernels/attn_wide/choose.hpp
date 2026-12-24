// The blocks a row attends to: the best K by score (equal scores: lower number first), then the unfinished one. From the lists of qsag/score_select.cpp.
#pragma once
#include "common.hpp"
#include "../qsag/topk.hpp"
struct Scores {                                                // entries are (score, block)
    const uint32_t* p;
    uint32_t operator[](uint32_t i) const { return p[2 * i]; }
};
constexpr uint32_t MOST = LISTS * LEN, L_CAND = BINS * 4, L_HEAD = (L_CAND + MOST * 2 + 63) / 64 * 64, L_ENTRY = L_HEAD + LISTS * 32;      // cb_l, + MOST * 8

// ids: in any order, but the unfinished block last; only among blocks of equal score does their order count
template <typename A>
inline uint32_t choose(const A& lists, uint32_t page, uint32_t work, uint32_t cbk, uint32_t vis, uint32_t ids_at) {
    volatile uint16_t* const out = reinterpret_cast<volatile uint16_t*>(ids_at);
    const uint32_t head = work + L_HEAD, entries = work + L_ENTRY;
    for (uint32_t p = 0; p < LISTS; p++) noc_async_read(lists.get_noc_addr(page + p), head + p * 32, 32);
    noc_async_read_barrier();
    const uint32_t* at[LISTS];
    uint32_t count[LISTS], x = 0, real = 0;
    for (uint32_t p = 0; p < LISTS; p++) {                     // the lists one behind the other, each filled up to 32 bytes with scores of 0
        const uint32_t c = *reinterpret_cast<volatile uint32_t*>(head + p * 32), bytes = (8 * c + 31) / 32 * 32;
        at[p] = reinterpret_cast<const uint32_t*>(entries + x);
        count[p] = c;
        if (c) noc_async_read(lists.get_noc_addr(page + p) + 32, entries + x, bytes);
        x += bytes;
        real += c;
    }
    noc_async_read_barrier();
    asm volatile("" ::: "memory");
    for (uint32_t p = 0; p < LISTS; p++)
        for (uint32_t i = count[p]; i % 4; i++) reinterpret_cast<volatile uint32_t*>(const_cast<uint32_t*>(at[p]))[2 * i] = 0;
    asm volatile("" ::: "memory");
    uint32_t n = 0;
    Cut cut{0, 0xFFFFFFFFu};                                   // everything there is
    // the entries added above cannot change the cut: there are more than K real ones, so if it falls on 0 it counts how many zeros are needed
    if (real > TOPK) cut = nth_largest(Scores{reinterpret_cast<const uint32_t*>(entries)}, x / 8, TOPK, reinterpret_cast<uint32_t*>(work), reinterpret_cast<uint16_t*>(work + L_CAND));
    if (cut.need == 0xFFFFFFFFu) {
        for (uint32_t p = 0; p < LISTS; p++) {
            const uint32_t* a = at[p];
            for (const uint32_t* const e = a + 2 * count[p]; a < e; a += 2)
                if (a[0] >= cut.v) out[n++] = a[1];
        }
    } else {                                                   // some of the blocks that score cut.v: those with the lowest numbers
        const uint32_t* end[LISTS];
        for (uint32_t p = 0; p < LISTS; p++) end[p] = at[p] + 2 * count[p];
        for (uint32_t c = 0, p = 0; c * 32 < cbk; c++) {
            const uint32_t* a = at[p];
            for (; a < end[p] && a[1] / 32 == c; a += 2) {
                if (a[0] > cut.v) out[n++] = a[1];
                else if (a[0] == cut.v && cut.need > 0) { out[n++] = a[1]; cut.need--; }
            }
            at[p] = a;
            if (++p == LISTS) p = 0;
        }
    }
    if (vis > 4 * cbk) out[n++] = cbk;
    return n;
}
