// Attention layer for a token and a draft, last program on 64 cores (kattn2.AttnPair): attention over up to 2,080 keys, output gate, output projection. The queries
// (one head a row) and the gates are on the cores already (attn_in). 8 heads of 256 channels, one K/V head.
//   Rows of the queries: 0..7 token 0, 8..15 token 1 (the draft). An item = a tile row j of keys (core j % 64): all rows attend to it (dense), or only those of one token, whose
//   own choice of blocks it holds (SPARSE: two items a j).
//   e = exp(q K^T / 16), 0 for the keys a row must not see; parts e V (8 tiles) and e 1 (row sums), added up over the items of a core
//   core 8 h + t: adds the 64 parts of head h, tile column t, and of its row sum, for each token: y = sum / row sum * sigmoid(gate)
//   all cores: y of all heads (COORD collects and multicasts it) @ output column, written packed (packed.hpp)
// SPARSE: the keys are blocks of 4 positions of the 8-bit caches; COORD chooses those of token 0, SECOND those of token 1 and sends them to COORD, which multicasts both.
#pragma once
#include <cstdint>
#include "../step_api.hpp"
constexpr uint32_t GX = 8, NT = 64, COORD = 63, SECOND = 62, PR = 2, KT = 64, CH = 8, F = 4096;       // define ROWS: tile rows of keys (65)
constexpr uint32_t cb_aq = 0, cb_K = 1, cb_V = 2, cb_w = 3, cb_m = 4, cb_e = 5, cb_P = 6, cb_one = 7, cb_sy = 8, cb_sz = 9, cb_ag = 10, cb_yb = 11, cb_ys = 12,
    cb_o = 13, cb_s = 14, cb_l = 15, cb_sel = 16;       // sel: tile r = ones in row r
constexpr uint32_t S_IDX = 0, S_P = 1, S_Y = 2, S_OUT = 3, S_CHOSEN = 4, S_SECOND = 5;       // CHOSEN: COORD's reader has the block numbers, its writer sends them
inline uint32_t core_index() { return get_absolute_logical_y() * GX + get_absolute_logical_x(); }
// scratch (cb_s, 5 tiles): the block numbers of each token (16 bits; their count at 1,144), then a row of qcols for each and 8 blocks, for the reader and for the writer
constexpr uint32_t IDS = 1152, IDS_N = 1144, S_RD = PR * IDS, S_WR = S_RD + PR * 128 + 8 * 1088, FLAG = 512;                // FLAG: word of a mask tile: 0 no keys, 1 mask, 2 all of them
#ifdef SPARSE
constexpr uint32_t PER_J = PR;
#else
constexpr uint32_t PER_J = 1;
#endif
