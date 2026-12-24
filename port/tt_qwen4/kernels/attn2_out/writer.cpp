// Attention output, writer: the values, the exchange of the parts, the heads to all cores, the result. Common args: mcast corners, COORD, then
// addresses: values, y, qcols; from index 9: xy of cores 0..63.
#include "keys.hpp"
#include "../packed.hpp"

inline uint64_t to(uint32_t c, uint32_t a) { return get_noc_addr(arg(9 + 2 * c), arg(10 + 2 * c), a); }

void kernel_main() {
    constexpr auto v_a = TensorAccessorArgs<0>();
    constexpr auto y_a = TensorAccessorArgs<v_a.next_compile_time_args_offset()>();
    constexpr auto q_a = TensorAccessorArgs<y_a.next_compile_time_args_offset()>();
    const uint32_t c = core_index(), s = get_write_ptr(cb_s), sy = get_write_ptr(cb_sy), sz = get_write_ptr(cb_sz), ys = get_write_ptr(cb_ys);
    const uint32_t mine = s + S_WR, stack = c / 32 * F + c % 32 / 16 * 2048 + c % 16 * 64;     // my row in the stacks of parts
    const auto v = TensorAccessor(v_a, arg(6), get_tile_size(cb_V));
    for (uint32_t r = 0; r < PR; r++) noc_async_read(TensorAccessor(q_a, arg(8), 128).get_noc_addr(r), mine + r * 128, 128);
    noc_async_read_barrier();
    uint32_t keys[PR];
    for (uint32_t r = 0; r < PR; r++) keys[r] = static_cast<uint32_t>(reinterpret_cast<volatile float*>(mine + r * 128)[PER_J == 1 ? 0 : 3]);
#ifdef SPARSE
    if (c == COORD) {
        noc_semaphore_wait(sem(S_CHOSEN), 1);
        noc_semaphore_wait(sem(S_SECOND), 1);
        cast_begin();
        cast(s, others(s), PR * IDS, true);
        raise_all(S_IDX);
    }
    noc_semaphore_wait(sem(S_IDX), 1);
    for (uint32_t j = c; j < ROWS; j += NT)
        for (uint32_t i = 0; i < PR; i++)
            if (keys[i] > 32 * j) tile_row(v, cb_V, mine + PR * 128, reinterpret_cast<volatile uint16_t*>(s + i * IDS), reinterpret_cast<words>(s + i * IDS + IDS_N)[0], j);
#else
    const uint32_t most = keys[0] > keys[1] ? keys[0] : keys[1];
    for (uint32_t j = c; j < ROWS; j += NT)
        if (most > 32 * j) tile_row(v, cb_V, j);
#endif
    cb_reserve_back(cb_sy, 2 * PR);
    cb_reserve_back(cb_sz, 2 * PR);
    for (uint32_t t = 0; t < 9; t++) {                         // tiles 0..7: head h (a row), tile column t -> core 8 h + t; tile 8: row sums, for all 8
        cb_wait_front(cb_P, t + 1);
        const uint32_t p = get_read_ptr(cb_P) + t * F;
        for (uint32_t h = 0; h < 8; h++)
            for (uint32_t u = t < 8 ? t : 0; u < (t < 8 ? t + 1 : 8); u++)
                for (uint32_t r = 0; r < PR; r++)
                    for (uint32_t f = 0; f < 2; f++) noc_async_write(p + f * 1024 + (8 * r + h) * 64, to(8 * h + u, (t < 8 ? sy : sz) + r * 2 * F + stack + f * 1024), 64);
    }
    noc_async_write_barrier();
    for (uint32_t u = 0; u < NT; u++) noc_semaphore_inc(to(u, get_semaphore(S_P)), 1);
    noc_semaphore_wait_min(sem(S_P), NT);
    cb_push_back(cb_sy, 2 * PR);
    cb_push_back(cb_sz, 2 * PR);
    cb_wait_front(cb_yb, 1);                                   // bf16: 32 bytes a row and face; tiles of 4 rows
    const uint64_t to_coord = get_noc_addr(arg(4), arg(5), 0);
    for (uint32_t f = 0; f < 2; f++) noc_async_write(get_read_ptr(cb_yb) + f * 512, to_coord + ys + c * 256 + f * 128, 32 * PR);
    noc_async_write_barrier();
    noc_semaphore_inc(to_coord + get_semaphore(S_Y), 1);
    if (c == COORD) {
        noc_semaphore_wait_min(sem(S_Y), NT);
        cast_begin();
        cast(ys, others(ys), KT * 256, true);
        raise_all(S_OUT);
    }
    cb_reserve_back(cb_ys, KT);
    noc_semaphore_wait(sem(S_OUT), 1);
    cb_push_back(cb_ys, KT);
    cb_wait_front(cb_o, 1);
    pk_write(TensorAccessor(y_a, arg(7), PK_PAGE), get_read_ptr(cb_o), c, PR);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
