// Attention output, reader: which keys; the keys and the mask; the weights of the output projection. Common args: mcast corners, COORD, then addresses:
// keys, output W, qcols, lists.
#include "keys.hpp"
#ifdef SPARSE
#include "../qsag/topk.hpp"

// the blocks a token attends to, in index order: the best K by score, then the unfinished one (as qsag/reader.cpp) -> ids; returns how many
template <typename A>
inline uint32_t choose(const A& lists, uint32_t first, uint32_t work, uint32_t cbk, uint32_t vis, uint32_t ids_at) {
    constexpr uint32_t K = get_compile_time_arg_val(0), P = get_compile_time_arg_val(1), W = get_compile_time_arg_val(2), FST = 224, MAX = P * W;       // FST: bytes of a list read at once
    const uint32_t f_l1 = work, r_l1 = f_l1 + P * FST, d_l1 = r_l1 + MAX * 4, h_l1 = d_l1 + MAX * 4, c_l1 = h_l1 + BINS * 4, x_l1 = (c_l1 + MAX * 2 + 63) / 64 * 64;
    uint32_t* const row = reinterpret_cast<uint32_t*>(r_l1);
    uint32_t* const ids = reinterpret_cast<uint32_t*>(d_l1);
    volatile uint16_t* const out = reinterpret_cast<volatile uint16_t*>(ids_at);
    for (uint32_t p = 0; p < P; p++) noc_async_read(lists.get_noc_addr(first + p), f_l1 + p * FST, FST);
    noc_async_read_barrier();
    const uint32_t* at[P];                                     // next entry and end of every list
    const uint32_t* end[P];
    uint32_t x = x_l1;
    for (uint32_t p = 0; p < P; p++) {
        uint32_t l = f_l1 + p * FST;
        const uint32_t c = *reinterpret_cast<volatile uint32_t*>(l), bytes = (32 + 8 * c + 31) / 32 * 32;
        if (bytes > FST) {                                     // the rest of a long list
            noc_async_read(lists.get_noc_addr(first + p), x, bytes);
            l = x;
            x += (bytes + 63) / 64 * 64;
        }
        at[p] = reinterpret_cast<const uint32_t*>(l + 32);
        end[p] = at[p] + 2 * c;
    }
    noc_async_read_barrier();
    asm volatile("" ::: "memory");
    uint32_t n = 0, m = 0;
    for (uint32_t c = 0, p = 0; c * 32 < cbk; c++) {           // back into block order, one tile column of 32 blocks after the other
        const uint32_t* a = at[p];
        while (a < end[p] && a[1] / 32 == c) { row[m] = a[0]; ids[m++] = a[1]; a += 2; }
        at[p] = a;
        if (++p == P) p = 0;
    }
    top_k(row, m, K, reinterpret_cast<uint32_t*>(h_l1), reinterpret_cast<uint16_t*>(c_l1), [&](uint32_t b) { out[n++] = ids[b]; });
    if (vis > 4 * cbk) out[n++] = cbk;
    return n;
}
#endif

void kernel_main() {
    constexpr auto k_a = TensorAccessorArgs<3>();
    constexpr auto w_a = TensorAccessorArgs<k_a.next_compile_time_args_offset()>();
    constexpr auto q_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto l_a = TensorAccessorArgs<q_a.next_compile_time_args_offset()>();
    const uint32_t c = core_index(), s = get_write_ptr(cb_s), qa = s + S_RD;
    const auto k = TensorAccessor(k_a, arg(6), get_tile_size(cb_K));
    for (uint32_t r = 0; r < PR; r++) noc_async_read(TensorAccessor(q_a, arg(8), 128).get_noc_addr(r), qa + r * 128, 128);
    noc_async_read_barrier();
    uint32_t keys[PR];                                         // that each token attends to
    for (uint32_t r = 0; r < PR; r++) keys[r] = static_cast<uint32_t>(reinterpret_cast<volatile float*>(qa + r * 128)[PER_J == 1 ? 0 : 3]);
#ifdef SPARSE
    constexpr uint32_t P = get_compile_time_arg_val(1);
    if (c >= SECOND) {
        const uint32_t r = COORD - c, ids = s + r * IDS;
        const volatile float* qc = reinterpret_cast<volatile float*>(qa + r * 128);
        reinterpret_cast<words>(ids + IDS_N)[0] = choose(TensorAccessor(l_a, arg(9), get_compile_time_arg_val(2) * 8 + 32), r * P, get_write_ptr(cb_l), static_cast<uint32_t>(qc[2]), static_cast<uint32_t>(qc[0]), ids);
        (void)reinterpret_cast<words>(ids + IDS_N)[0];         // read back: in L1 before the NoC picks it up
        if (c == COORD) noc_semaphore_set(sem(S_CHOSEN), 1);
        else {
            noc_async_write(ids, get_noc_addr(arg(4), arg(5), ids), IDS);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(arg(4), arg(5), get_semaphore(S_SECOND)), 1);
            noc_async_atomic_barrier();
        }
    }
    noc_semaphore_wait(sem(S_IDX), 1);
#endif
    for (uint32_t j = c; j < ROWS; j += NT)
        for (uint32_t i = 0; i < PER_J; i++) {
            uint32_t have[PR], most = 0, least = 32;
            for (uint32_t r = 0; r < PR; r++) {
                have[r] = PER_J == 1 || r == i ? (keys[r] > 32 * j ? (keys[r] - 32 * j < 32 ? keys[r] - 32 * j : 32) : 0) : 0;
                if (have[r] > most) most = have[r];
                if (have[r] < least) least = have[r];
            }
            cb_reserve_back(cb_m, 1);
            const words m = reinterpret_cast<words>(get_write_ptr(cb_m));
            if (most && least < 32)
                for (uint32_t r = 0; r < 8 * PR; r++)
                    for (uint32_t x = 0; x < 32; x++) m[(x < 16 ? 0 : 256) + 16 * r + x % 16] = x < have[r / 8] ? 0x3f800000u : 0;
            m[FLAG] = !most ? 0 : least < 32 ? 1 : 2;
            (void)m[FLAG];
            cb_push_back(cb_m, 1);
            if (!most) continue;
#ifdef SPARSE
            tile_row(k, cb_K, qa + PR * 128, reinterpret_cast<volatile uint16_t*>(s + i * IDS), reinterpret_cast<words>(s + i * IDS + IDS_N)[0], j);
#else
            tile_row(k, cb_K, j);
#endif
        }
    stream(TensorAccessor(w_a, arg(7), get_tile_size(cb_w)), cb_w, c, NT, get_tile_size(cb_w));
}
