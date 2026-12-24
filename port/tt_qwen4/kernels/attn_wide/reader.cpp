// Wide sparse attention, reader: the choice of the blocks for the row at home here; keys and masks. Common args: addresses of qcols
// (kqsa.QsaGather), lists, keys, spare; from index 4: xy of cores 0..63.
#include "choose.hpp"
#include "../step_dm.hpp"
#include "../kvw/tile_row.hpp"
#ifdef STAMPS
#define STAMP(i) stamp_at(get_write_ptr(cb_t), 0, i)
#else
#define STAMP(i)
#endif
inline uint64_t to(uint32_t c, uint32_t a) { return get_noc_addr(arg(4 + 2 * c), arg(5 + 2 * c), a); }

void kernel_main() {
    constexpr auto n_a = TensorAccessorArgs<0>();
    constexpr auto l_a = TensorAccessorArgs<n_a.next_compile_time_args_offset()>();
    constexpr auto k_a = TensorAccessorArgs<l_a.next_compile_time_args_offset()>();
    STAMP(0);
    const uint32_t c = core_index(), s = get_write_ptr(cb_s), tmp = s + TMP_R;
    const auto k = TensorAccessor(k_a, arg(2), 1088);
    const Work w(c);
    if (w.n == 0) return;
    if (w.own < 2) {
        const uint32_t r = w.s[w.own].r, ids = s + w.own * IDS;
        noc_async_read(TensorAccessor(n_a, arg(0), 128).get_noc_addr(r), tmp, 128);
        noc_async_read_barrier();
        const volatile float* qc = reinterpret_cast<volatile float*>(tmp);
        const uint32_t vis = static_cast<uint32_t>(qc[0]), cbk = static_cast<uint32_t>(qc[2]), keys = static_cast<uint32_t>(qc[3]);
        const uint32_t n = choose(TensorAccessor(l_a, arg(1), LEN * 8 + 32), r * LISTS, get_write_ptr(cb_l), cbk, vis, ids);
        reinterpret_cast<words>(ids + AT_N)[0] = n;
        reinterpret_cast<words>(ids + AT_KEYS)[0] = keys;
        (void)reinterpret_cast<words>(ids + AT_KEYS)[0];       // read back: in L1 before the NoC picks it up
        const uint32_t e = last(r);
        for (uint32_t u = c + 1; u <= e; u++) noc_async_write(ids, to(u, s), IDS);
        noc_async_write_barrier();
        for (uint32_t u = c + 1; u <= e; u++) noc_semaphore_inc(to(u, get_semaphore(S_ID0)), 1);       // for them it is always the first segment
        noc_semaphore_set(sem(S_ID0 + w.own), 1);
    }
    STAMP(2);
    for (uint32_t g = 0; g < w.n; g++) {
        const uint32_t ids = s + g * IDS;
        noc_semaphore_wait(sem(S_ID0 + g), 1);
        if (g == 0) STAMP(3);
        const uint32_t n = reinterpret_cast<words>(ids + AT_N)[0], keys = reinterpret_cast<words>(ids + AT_KEYS)[0];
        const uint32_t used = (keys + 31) / 32, end = used < w.s[g].j1 ? used : w.s[g].j1;
        auto mask = [&](uint32_t j) {                          // rows 0..7: 1 for the keys there are; element 0 of row 8: how many
            const uint32_t have = keys > 32 * j ? (keys - 32 * j < 32 ? keys - 32 * j : 32) : 0;
            cb_reserve_back(cb_m, 1);
            const words m = reinterpret_cast<words>(get_write_ptr(cb_m));
            if (have && have < 32)
                for (uint32_t r = 0; r < 8; r++)
                    for (uint32_t i = 0; i < 32; i++) m[(i < 16 ? 0 : 256) + 16 * r + i % 16] = i < have ? 0x3f800000u : 0;
            m[8 * 16] = have;
            cb_push_back(cb_m, 1);
        };
        tile_rows(k, cb_K, tmp, reinterpret_cast<volatile uint16_t*>(ids), n, w.s[g].j0, end, mask);
        for (uint32_t j = end > w.s[g].j0 ? end : w.s[g].j0; j < w.s[g].j1; j++) mask(j);
    }
    STAMP(4);
    noc_async_atomic_barrier();
}
