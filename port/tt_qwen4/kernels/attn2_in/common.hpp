// Attention layer for a token and a draft, first program on 64 cores (kattn2.AttnPair): everything that comes from the layer's input x (on every core already:
// khc.HcStep, share=True), and the caches. This chip: 8 query heads of 256 channels, one K/V head; the indexer (4 heads of 128, one raw key) whole.
//   cores 5..63: items u = 59 s + core - 5, s = 0..2: tile column j of the input projection, row 0 sent on to where it is needed
//   core 0: queries, one head a row: x / rms(x) * w, rotary -> aq, in bf16 on all cores      core 1: the key, the same -> K caches
//   core 2: the value -> V caches                                                           core 3: indexer queries, one head a row -> iq
//   core 4: raw indexer key -> ring of the last 32; mean of the 4 of its block, norm, rotary (of the block's first position) -> block keys
//   core 8 h + t: gets the output gate of head h, tile column t, for the next program
// Token 1 is always `step` rows below token 0: 8 for the queries, 4 for the indexer's, else 1. Positions: cur[0], cur[1].
// One block key is enough: that of token 0's block. If token 1 starts the next block, that one is not complete, and only complete blocks are used.
// DRAFT (the draft layer itself): only the bf16 caches; no 8-bit pages, ring or block keys.
#pragma once
#include <cstdint>
#include "../step_api.hpp"
constexpr uint32_t GX = 8, NT = 64, COORD = 0, NN = 5, NCOL = NT - NN, SLOTS = 3, ITEMS = 164, PR = 2, KT = 64, CH = 8, WIN = 164, F = 4096, F16 = 2048;
constexpr uint32_t cb_xs = 0, cb_w = 1, cb_c = 2, cb_in = 3, cb_nw = 4, cb_ro = 5, cb_sq = 6, cb_inv = 7, cb_one = 8, cb_o = 9, cb_oq = 10, cb_ring = 11, cb_pool = 12,
    cb_raw = 13, cb_aq = 14, cb_ag = 15, cb_s = 16, cb_mean = 17;
constexpr uint32_t S_IN = 0;
inline uint32_t core_index() { return get_absolute_logical_y() * GX + get_absolute_logical_x(); }
struct Item { uint32_t j, core, tile, row, step; };            // weight column; core, tile and row that get the result of token 0, rows from there to token 1
inline Item item(uint32_t u) {
    if (u < 64) return {u / 8 * 16 + u % 8, 0, u % 8, u / 8, 8};                                  // queries
    if (u < 72) return {128 + u - 64, 1, u - 64, 0, 1};                                           // key
    if (u < 80) return {136 + u - 72, 2, u - 72, 0, 1};                                           // value
    if (u < 96) return {144 + u - 80, 3, (u - 80) % 4, (u - 80) / 4, 4};                          // indexer queries
    if (u < 100) return {160 + u - 96, 4, u - 96, 0, 1};                                          // raw indexer key
    return {(u - 100) / 8 * 16 + 8 + (u - 100) % 8, NT, 0, 0, 1};                                 // gates: core u - 100
}
inline uint32_t width(uint32_t c) { return c < 3 ? 8 : 4; }    // tiles of what core c < 5 works on
