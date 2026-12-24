// Block scores of the sparse attention, writer: keeps only the blocks that can be among the K best of a row, for reader.cpp to choose from.
// Of the P' cores with blocks for row r, each finds its own ceil(K / P')-th best score. At least K blocks score no less than the smallest of
// these, so nothing below that is needed. Core 0 collects the cores' values and sends the smallest back; the scores never leave the core.
// out: uint32 row-major [1,1,T*P,2C+8], page r * P + p = count, 7 unused, then count x (score bits, block) in block order. Blocks are dealt out
// in tile columns of 32: column c belongs to core c % P.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"
#include "topk.hpp"

void kernel_main() {
    constexpr uint32_t P = get_compile_time_arg_val(0), T = get_compile_time_arg_val(1), NC = get_compile_time_arg_val(2);
    constexpr uint32_t K = get_compile_time_arg_val(3), W = (NC + P - 1) / P * 32, C = W < K ? W : K;     // C: most entries a list
    constexpr auto q_a = TensorAccessorArgs<4>();
    constexpr auto o_a = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    const uint32_t p = get_arg_val<uint32_t>(0), x0 = get_arg_val<uint32_t>(1), y0 = get_arg_val<uint32_t>(2);
    const auto qa = TensorAccessor(q_a, get_arg_val<uint32_t>(3), 128);
    const auto oa = TensorAccessor(o_a, get_arg_val<uint32_t>(4), (2 * C + 8) * 4);
    const uint32_t q_l1 = get_write_ptr(5), my_l1 = q_l1 + T * 128, res_l1 = my_l1 + 128, in_l1 = res_l1 + 128, h_l1 = in_l1 + P * 128;
    const uint32_t c_l1 = h_l1 + BINS * 4, r_l1 = c_l1 + (W * 2 + 63) / 64 * 64, o_l1 = r_l1 + T * W * 4;
    uint32_t* const hist = reinterpret_cast<uint32_t*>(h_l1);
    uint16_t* const cand = reinterpret_cast<uint16_t*>(c_l1);
    uint32_t* const rows = reinterpret_cast<uint32_t*>(r_l1);
    for (uint32_t r = 0; r < T; r++) noc_async_read(qa.get_noc_addr(r), q_l1 + r * 128, 128);
    noc_async_read_barrier();
    uint32_t cb[32], n[32];                                // complete blocks of a row; how many of them this core has
    for (uint32_t r = 0; r < T; r++) {
        const uint32_t c = static_cast<uint32_t>(reinterpret_cast<volatile float*>(q_l1 + r * 128)[2]), full = c / 32;
        cb[r] = c < NC * 32 ? c : NC * 32;
        n[r] = (full > p ? (full - p + P - 1) / P : 0) * 32 + (full < NC && full % P == p ? c % 32 : 0);
    }
    const uint32_t last = (cb[T - 1] + 31) / 32, cols = last > p ? (last - p + P - 1) / P : 0;
    for (uint32_t i = 0; i < cols; i++) {
        cb_wait_front(16, 1);
        const uint32_t t = get_read_ptr(16);
        for (uint32_t r = 0; r < T; r++) {                 // row r of a tile: 16 values in each of two faces
            const volatile uint32_t* a = reinterpret_cast<volatile uint32_t*>(t + (r / 16) * 2048 + (r % 16) * 64);
            uint32_t* o = rows + r * W + i * 32;
            for (uint32_t j = 0; j < 16; j++) { o[j] = key_of(a[j]); o[16 + j] = key_of(a[256 + j]); }
        }
        cb_pop_front(16, 1);
    }
    volatile uint32_t* my = reinterpret_cast<volatile uint32_t*>(my_l1);
    for (uint32_t r = 0; r < T; r++) {
        const uint32_t full = cb[r] / 32, act = full < P ? full : P;       // P': cores with at least one whole tile column
        my[r] = 0xFFFFFFFFu;                                               // no say
        if (cb[r] <= K || act == 0) { my[r] = 0; continue; }               // every block is needed
        if (p >= act) continue;
        const uint32_t q = (K + act - 1) / act;
        my[r] = n[r] >= q ? nth_largest(rows + r * W, n[r], q, hist, cand).v : 0;
    }
    const uint32_t s_in = get_semaphore(0), s_go = get_semaphore(1);
    (void)my[T - 1];                                       // read back: in L1 before the NoC picks it up
    noc_async_write(my_l1, get_noc_addr(x0, y0, in_l1 + p * 128), 128);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(x0, y0, s_in), 1);
    if (p == 0) {
        noc_semaphore_wait(reinterpret_cast<volatile uint32_t*>(s_in), P);
        volatile uint32_t* res = reinterpret_cast<volatile uint32_t*>(res_l1);
        for (uint32_t r = 0; r < T; r++) {
            uint32_t m = 0xFFFFFFFFu;
            for (uint32_t i = 0; i < P; i++) {
                const uint32_t v = reinterpret_cast<volatile uint32_t*>(in_l1 + i * 128)[r];
                if (v < m) m = v;
            }
            res[r] = m;
        }
        (void)res[T - 1];
        for (uint32_t i = 1; i < P; i++) noc_async_write(res_l1, get_noc_addr(get_arg_val<uint32_t>(5 + 2 * i), get_arg_val<uint32_t>(6 + 2 * i), res_l1), 128);
        noc_async_write_barrier();
        for (uint32_t i = 1; i < P; i++) noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(5 + 2 * i), get_arg_val<uint32_t>(6 + 2 * i), s_go), 1);
    } else {
        noc_semaphore_wait(reinterpret_cast<volatile uint32_t*>(s_go), 1);
    }
    volatile uint32_t* res = reinterpret_cast<volatile uint32_t*>(res_l1);
    volatile uint32_t* out = reinterpret_cast<volatile uint32_t*>(o_l1);
    for (uint32_t r = 0; r < T; r++) {
        const uint32_t t = res[r];
        const uint32_t* x = rows + r * W;
        uint32_t m = 0, above = 0;
        auto take = [&](uint32_t b) {
            out[8 + 2 * m] = x[b];
            out[9 + 2 * m] = (p + b / 32 * P) * 32 + b % 32;
            m++;
        };
        for (uint32_t b = 0; b < n[r]; b++) above += x[b] >= t;
        if (above > K) top_k(x, n[r], K, hist, cand, take);                // many equal scores: this core's K best are enough
        else for (uint32_t b = 0; b < n[r]; b++) if (x[b] >= t) take(b);
        out[0] = m;
        (void)out[0];
        noc_async_write(o_l1, oa.get_noc_addr(r * P + p), (32 + 8 * m + 31) / 32 * 32);
        noc_async_write_barrier();
    }
    noc_async_atomic_barrier();
}
