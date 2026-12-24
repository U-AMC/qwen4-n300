// Sparse attention for the TR rows (tokens) of a prompt pass, one program on 64 cores (kattnw.AttnWide), after qsag/score_*.cpp. A row has 8 query heads
// and one K/V head of 256 channels, and attends to the 4 K + 3 keys at most it chooses itself: ROWS tile rows of 8 blocks.
//   work item (r, j) = tile row j of row r's keys: e = exp(q K^T / 16), 0 behind the last key; parts e V (8 tiles) and e 1 (row sums). The TR x ROWS items lie
//   in one line, cut into 64 even pieces: a core meets at most two rows ("segments"), a row at most PARTS neighbouring cores.
//   home(r), the first of row r's cores, chooses the blocks, sends their numbers to the others, adds up their parts: y = sum / row sum * sigmoid(gate),
//   and writes row r of the output. No row waits for another.
// cb_l, where a home chooses, and cb_V share their memory: at 245,760 positions the lists alone may take 330 KB.
// No maximum is taken out of the exponent, as in attn_out/common.hpp.
#pragma once
#include <cstdint>
#include "../step_api.hpp"
constexpr uint32_t GX = 8, NT = 64, KT = 64, CH = 8, F = 4096, ITEMS = TR * ROWS;      // defines: TR, ROWS, PARTS, TOPK (K), LISTS, LEN (lists a row, entries a list)
constexpr uint32_t cb_aq = 0, cb_K = 1, cb_V = 2, cb_m = 3, cb_e = 4, cb_P = 5, cb_one = 6, cb_sy = 7, cb_ag = 8, cb_o = 9, cb_s = 10, cb_l = 11, cb_t = 12;
constexpr uint32_t S_ID0 = 0, S_ID1 = 1, S_PART = 2;           // the block numbers of segment 0, 1 are here; (home) parts that are here
// cb_s: 2 x 1,152 B block numbers as 16 bits, how many at 1,144 and the number of keys at 1,148; then 16 blocks of scratch for the reader and for the writer
constexpr uint32_t IDS = 1152, AT_N = 1144, AT_KEYS = 1148, TMP_R = 2 * IDS, TMP_W = TMP_R + 16 * 1088, S_SIZE = TMP_W + 16 * 1088;
#ifdef STAMPS
inline void stamp_at(uint32_t base, uint32_t k, uint32_t i) { reinterpret_cast<volatile uint32_t*>(base)[64 * k + i] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
#endif
inline uint32_t core_index() { return get_absolute_logical_y() * GX + get_absolute_logical_x(); }
inline uint32_t first(uint32_t c) { return (c * ITEMS + NT - 1) / NT; }        // first item of core c; item i belongs to core i * NT / ITEMS
inline uint32_t home(uint32_t r) { return r * NT / TR; }
inline uint32_t last(uint32_t r) { return (r * ROWS + ROWS - 1) * NT / ITEMS; }
struct Seg { uint32_t r, j0, j1; };
struct Work {
    uint32_t n = 0, own = 2;                                   // segments; which of them is the row this core is home of (2: none)
    Seg s[2];
    Work(uint32_t c) {
        for (uint32_t i = first(c), e = first(c + 1); i < e;) {
            const uint32_t r = i / ROWS, end = (r + 1) * ROWS < e ? (r + 1) * ROWS : e;
            s[n] = {r, i - r * ROWS, end - r * ROWS};
            if (s[n].j0 == 0) own = n;
            n++;
            i = end;
        }
    }
};
