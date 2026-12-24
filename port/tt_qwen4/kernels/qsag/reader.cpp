// Sparse attention, long contexts: choose the blocks of a row and read their keys (or values). Work item (r, h, part, parts): row r, K/V head h,
// and every parts-th tile row starting at part, so that several cores can share a row.
// Block list = the top K blocks by score (index order; ties: lower index), then the unfinished tail block cb if vis > 4 cb.
// lists: the candidates of score_select.cpp; qcols: row-major fp32 [1,1,32,32] (col 0 vis, col 2 complete blocks cb).
// src: the 8-bit cache of kvw/rows.cpp, one page per block of 4 positions. Every item pushes its share of the (K + 8) / 8 tile rows, 8 pages each;
// missing blocks are zero.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"
#include "topk.hpp"

constexpr uint32_t FST = 224;                              // bytes of a list read at once: its count and 24 entries

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0), NBLK = get_compile_time_arg_val(1), K = get_compile_time_arg_val(2);
    constexpr uint32_t P = get_compile_time_arg_val(3), W = get_compile_time_arg_val(4);     // lists a row, most entries a list
    constexpr auto m_a = TensorAccessorArgs<5>();
    constexpr auto q_a = TensorAccessorArgs<m_a.next_compile_time_args_offset()>();
    constexpr auto s_a = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    constexpr uint32_t BB = 136 * WT, ROWS = (K + 8) / 8;     // bytes a block; tile rows a user
    const auto ma = TensorAccessor(m_a, get_arg_val<uint32_t>(0), (2 * W + 8) * 4);
    const auto qa = TensorAccessor(q_a, get_arg_val<uint32_t>(1), 128);
    const auto sa = TensorAccessor(s_a, get_arg_val<uint32_t>(2), BB);
    const uint32_t n_items = get_arg_val<uint32_t>(3);
    constexpr uint32_t MAX = P * W;                        // most candidates of a row
    const uint32_t q_l1 = get_write_ptr(0), h_l1 = q_l1 + 128, i_l1 = h_l1 + BINS * 4;
    const uint32_t f_l1 = (i_l1 + (K + 1) * 4 + 63) / 64 * 64, r_l1 = f_l1 + P * FST;
    const uint32_t d_l1 = r_l1 + MAX * 4, c_l1 = d_l1 + MAX * 4, x_l1 = (c_l1 + MAX * 2 + 63) / 64 * 64;
    uint32_t* const hist = reinterpret_cast<uint32_t*>(h_l1);
    uint32_t* const idx = reinterpret_cast<uint32_t*>(i_l1);
    uint32_t* const row = reinterpret_cast<uint32_t*>(r_l1);
    uint32_t* const ids = reinterpret_cast<uint32_t*>(d_l1);
    uint16_t* const cand = reinterpret_cast<uint16_t*>(c_l1);
    for (uint32_t it = 0; it < n_items; it++) {
        const uint32_t r = get_arg_val<uint32_t>(4 + 4 * it), h = get_arg_val<uint32_t>(5 + 4 * it);
        const uint32_t part = get_arg_val<uint32_t>(6 + 4 * it), parts = get_arg_val<uint32_t>(7 + 4 * it);
        noc_async_read(qa.get_noc_addr(r), q_l1, 128);
        noc_async_read_barrier();
        volatile float* qc = reinterpret_cast<volatile float*>(q_l1);
        const uint32_t vis = static_cast<uint32_t>(qc[0]), cbk = static_cast<uint32_t>(qc[2]);
        for (uint32_t p = 0; p < P; p++) noc_async_read(ma.get_noc_addr(r * P + p), f_l1 + p * FST, FST);
        noc_async_read_barrier();
        const uint32_t* at[P];                             // next entry and end of every list
        const uint32_t* end[P];
        uint32_t x = x_l1;
        for (uint32_t p = 0; p < P; p++) {
            uint32_t l = f_l1 + p * FST;
            const uint32_t c = *reinterpret_cast<volatile uint32_t*>(l), bytes = (32 + 8 * c + 31) / 32 * 32;
            if (bytes > FST) {                             // the rest of a long list
                noc_async_read(ma.get_noc_addr(r * P + p), x, bytes);
                l = x;
                x += (bytes + 63) / 64 * 64;
            }
            at[p] = reinterpret_cast<const uint32_t*>(l + 32);
            end[p] = at[p] + 2 * c;
        }
        noc_async_read_barrier();
        asm volatile("" ::: "memory");                    // the lists are read only after this point
        uint32_t n = 0, m = 0;
        for (uint32_t c = 0, p = 0; c * 32 < cbk; c++) {   // back into block order, one tile column of 32 blocks after the other
            const uint32_t* a = at[p];
            while (a < end[p] && a[1] / 32 == c) { row[m] = a[0]; ids[m++] = a[1]; a += 2; }
            at[p] = a;
            if (++p == P) p = 0;
        }
        top_k(row, m, K, hist, cand, [&](uint32_t b) { idx[n++] = ids[b]; });
        if (vis > 4 * cbk) idx[n++] = cbk;
        for (uint32_t j = part; j < ROWS; j += parts) {
            cb_reserve_back(1, 1);
            const uint32_t w = get_write_ptr(1);           // 8 blocks = 32 rows
            for (uint32_t s = 0; s < 8; s++) {
                if (8 * j + s < n) {
                    noc_async_read(sa.get_noc_addr(h * NBLK + idx[8 * j + s]), w + s * BB, BB);
                } else {
                    volatile uint32_t* z = reinterpret_cast<volatile uint32_t*>(w + s * BB);
                    for (uint32_t i = 0; i < BB / 4; i++) z[i] = 0;
                }
            }
            noc_async_read_barrier();
            cb_push_back(1, 1);
        }
    }
}
