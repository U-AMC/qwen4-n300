// Wide experts, writer: the up columns of this core's items (on the other NoC than the reader), their routing weights, the h tiles -> hbuf; the exchange of h
// (common.hpp); then the output tile. Common args: mcast corners, ROOT, then addresses: gate|up, shared gate|up, hbuf, y, cnt (on every core; ROOT's: finished
// items of every round, all zero between programs).
#include "common.hpp"
#include "../step_dm.hpp"
#ifdef STAMPS
#define STAMP(i) stamp_at(get_write_ptr(cb_s), 1, i)
#else
#define STAMP(i)
#endif

struct Exchange {
    uint32_t core, items, batches, cnt, ring;
    uint32_t sent = 0, got = 0;                                // ROOT: batches sent; every core: batches handed to the compute kernel
    bool asked = false;
    uint32_t in_batch(uint32_t b) const { return items - b * ITEM_BATCH < ITEM_BATCH ? items - b * ITEM_BATCH : ITEM_BATCH; }
    uint32_t slot(uint32_t b) const { return ring + b % RB * ITEM_BATCH * HB; }
    template <typename A>
    bool send(const A& h) {                                    // ROOT: the next batch, if it is complete and its slot is free everywhere
        if (sent == batches) return false;
        const words done = reinterpret_cast<words>(cnt);
        const uint32_t n = in_batch(sent), a = slot(sent);
        if (done[sent] != n || (sent >= RB && *sem(S_FREE) < NT * (sent - RB + 1))) return false;
        done[sent] = 0;
        for (uint32_t i = 0; i < n; i++) noc_async_read(h.get_noc_addr(sent * ITEM_BATCH + i), a + i * HB, HB);
        noc_async_read_barrier();
        cast_begin();                                          // the batch before has arrived everywhere, and so has its flag
        cast(a, others(a), n * HB, true);
        sent++;
        cast_flag(get_semaphore(S_BATCH), others(get_semaphore(S_BATCH)), sent);
        noc_async_writes_flushed();
        return true;
    }
    bool take() {                                              // the next batch for this core, if it is here
        if (got == batches || !cb_pages_reservable_at_back(cb_hr, ITEM_BATCH)) return false;
        if (got >= RB && !asked) {
            noc_semaphore_inc(get_noc_addr(arg(4), arg(5), get_semaphore(S_FREE)), 1);
            asked = true;
        }
        if (*sem(S_BATCH) <= got) return false;
        cb_reserve_back(cb_hr, ITEM_BATCH);
        cb_push_back(cb_hr, ITEM_BATCH);
        got++;
        asked = false;
        return true;
    }
};

void kernel_main() {
    STAMP(0);
    constexpr auto g_a = TensorAccessorArgs<0>();
    constexpr auto gs_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto h_a = TensorAccessorArgs<gs_a.next_compile_time_args_offset()>();
    constexpr auto y_a = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    const uint32_t core = core_index(), tb = get_tile_size(cb_u), t8 = get_tile_size(cb_u8);
    const auto g = TensorAccessor(g_a, arg(6), tb);
    const auto gs = TensorAccessor(gs_a, arg(7), t8);
    const auto h = TensorAccessor(h_a, arg(8), HB);
    if (core == ROOT) {
        const uint32_t a = get_write_ptr(cb_x), b = get_write_ptr(cb_ctl);
        noc_semaphore_wait(sem(S_READ), 1);
        cast_begin();
        cast(a, others(a), KT * 2048, true);
        cast(b, others(b), CTL_WORDS * 4, true);
        raise_all(S_X);
    }
    cb_wait_front(cb_ctl, 1);
    const words ctl = reinterpret_cast<words>(get_read_ptr(cb_ctl));
    const uint32_t count = ctl[0], rows = ctl[1], items = count * FT;
    Exchange x{core, items, (items + ITEM_BATCH - 1) / ITEM_BATCH, arg(10), get_write_ptr(cb_hr)};
    for (uint32_t i = core; i < items; i += NT) {
        const uint32_t j = i / FT, c = i % FT, e = ctl[CTL_SLOTS + j], cb = e == PER_CHIP ? cb_u8 : cb_u, t = e == PER_CHIP ? t8 : tb;
        for (uint32_t k = 0; k < KT; k += CH) {
            cb_reserve_back(cb, CH);
            for (uint32_t q = 0; q < CH; q++) {
                const uint32_t page = (k + q) * 2 * FT + FT + c;
                noc_async_read(e == PER_CHIP ? gs.get_noc_addr(page) : g.get_noc_addr(e * KT * 2 * FT + page), get_write_ptr(cb) + q * t, t);
            }
            noc_async_read_barrier();
            cb_push_back(cb, CH);
        }
        cb_reserve_back(cb_w, 1);                              // fp32: the weight of each row in all 32 columns, 0 for the rows that did not choose j
        for (uint32_t r = 0; r < 32; r++) {
            uint32_t w = 0;
            if (r < rows)
                for (uint32_t p = 0; p < 10; p++)
                    if (ctl[CTL_ROWS + r * 20 + 2 * p] == j) { w = ctl[CTL_ROWS + r * 20 + 2 * p + 1]; break; }
            for (uint32_t f = 0; f < 2; f++) {
                words o = reinterpret_cast<words>(get_write_ptr(cb_w) + (r / 16 * 2 + f) * 1024 + r % 16 * 64);
                for (uint32_t q = 0; q < 16; q += 4) { o[q] = w; o[q + 1] = w; o[q + 2] = w; o[q + 3] = w; }
            }
        }
        cb_push_back(cb_w, 1);
        cb_wait_front(cb_h, 1);
        noc_async_write(get_read_ptr(cb_h), h.get_noc_addr(i), HB);
        noc_async_write_barrier();                             // the tile first, then the news of it
        cb_pop_front(cb_h, 1);
        noc_semaphore_inc(get_noc_addr(arg(4), arg(5), arg(10) + i / NT * 4), 1);
        if (core == ROOT) x.send(h);
    }
    STAMP(1);
    while (x.got < x.batches || (core == ROOT && x.sent < x.batches)) {
        if (core == ROOT) x.send(h);
        x.take();
    }
    STAMP(2);
    cb_wait_front(cb_y, 1);
    STAMP(3);
    const auto y = TensorAccessor(y_a, arg(9), 4096);
#ifdef STAMPS
    noc_async_write(get_write_ptr(cb_s), y.get_noc_addr(core), 1024);
#else
    noc_async_write(get_read_ptr(cb_y), y.get_noc_addr(core), 4096);
#endif
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
