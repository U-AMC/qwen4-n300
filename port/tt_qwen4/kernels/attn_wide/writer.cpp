// Wide sparse attention, writer: the queries; the values; the parts of every segment to its home; there the gates and the row's output. Common args: addresses of
// values, gates (row-major fp32, page 8 r + h), y (bf16 TILE [1,1,32,2048], row r = the 8 heads side by side), queries (row-major bf16); from index 4: xy of cores 0..63.
#include "common.hpp"
#include "../step_dm.hpp"
#include "../kvw/tile_row.hpp"
#ifdef STAMPS
#define STAMP(i) stamp_at(get_write_ptr(cb_t), 1, i)
#else
#define STAMP(i)
#endif
inline uint64_t to(uint32_t c, uint32_t a) { return get_noc_addr(arg(4 + 2 * c), arg(5 + 2 * c), a); }

void kernel_main() {
    constexpr auto v_a = TensorAccessorArgs<0>();
    constexpr auto g_a = TensorAccessorArgs<v_a.next_compile_time_args_offset()>();
    constexpr auto y_a = TensorAccessorArgs<g_a.next_compile_time_args_offset()>();
    constexpr auto q_a = TensorAccessorArgs<y_a.next_compile_time_args_offset()>();
    STAMP(0);
    const uint32_t c = core_index(), s = get_write_ptr(cb_s), sy = get_write_ptr(cb_sy), tmp = s + TMP_W;
    const auto v = TensorAccessor(v_a, arg(0), 1088);
    const auto q = TensorAccessor(q_a, arg(3), 512);
    const auto ga = TensorAccessor(g_a, arg(1), 1024);
    const auto y = TensorAccessor(y_a, arg(2), 2048);
    const Work w(c);
    if (w.n == 0) return;
    cb_reserve_back(cb_one, 1);
    for (uint32_t i = 0; i < 1024; i++) reinterpret_cast<words>(get_write_ptr(cb_one))[i] = 0x3f800000u;
    cb_push_back(cb_one, 1);
    for (uint32_t g = 0; g < w.n; g++) {                       // 8 rows (heads) in tiles of 16
        cb_reserve_back(cb_aq, 8);
        for (uint32_t h = 0; h < 8; h++) noc_async_read(q.get_noc_addr(8 * w.s[g].r + h), tmp + h * 512, 512);
        noc_async_read_barrier();
        asm volatile("" ::: "memory");
        const uint32_t o = get_write_ptr(cb_aq);
        for (uint32_t h = 0; h < 8; h++)
            for (uint32_t t = 0; t < 8; t++)
                copy_face_rows<8>(tmp + h * 512 + t * 64, o + t * 1024 + h * 32, 512);
        cb_push_back(cb_aq, 8);
    }
    if (w.own < 2) {
        cb_reserve_back(cb_ag, 8);
        for (uint32_t h = 0; h < 8; h++) noc_async_read(ga.get_noc_addr(8 * w.s[w.own].r + h), tmp + h * 1024, 1024);
        noc_async_read_barrier();
        asm volatile("" ::: "memory");
        const uint32_t o = get_write_ptr(cb_ag);
        for (uint32_t h = 0; h < 8; h++)
            for (uint32_t t = 0; t < 8; t++) copy_face_rows<16>(tmp + h * 1024 + t * 128, o + t * F + h * 64, 1024);
        cb_push_back(cb_ag, 8);
    }
    if (w.own < 2) noc_semaphore_wait(sem(S_ID0 + w.own), 1);   // until then the reader works in the memory of cb_V (cb_l)
    for (uint32_t g = 0; g < w.n; g++) {
        const uint32_t ids = s + g * IDS;
        noc_semaphore_wait(sem(S_ID0 + g), 1);
        const uint32_t n = reinterpret_cast<words>(ids + AT_N)[0], keys = reinterpret_cast<words>(ids + AT_KEYS)[0];
        const uint32_t used = (keys + 31) / 32;
        tile_rows(v, cb_V, tmp, reinterpret_cast<volatile uint16_t*>(ids), n, w.s[g].j0, used < w.s[g].j1 ? used : w.s[g].j1, [](uint32_t) {});
    }
    STAMP(1);
    for (uint32_t g = 0; g < w.n; g++) {
        const uint32_t r = w.s[g].r, u = home(r), at = sy + (c - u) * 9 * F;
        cb_wait_front(cb_P, 9);
        const uint32_t p = get_read_ptr(cb_P);
        for (uint32_t t = 0; t < 9; t++)
            for (uint32_t f = 0; f < 2; f++) noc_async_write(p + t * F + f * 1024, to(u, at + t * F + f * 1024), 512);
        noc_async_write_barrier();
        cb_pop_front(cb_P, 9);
        noc_semaphore_inc(to(u, get_semaphore(S_PART)), 1);
    }
    STAMP(2);
    if (w.own < 2) {
        const uint32_t r = w.s[w.own].r;
        noc_semaphore_wait_min(sem(S_PART), last(r) - c + 1);
        STAMP(3);
        cb_reserve_back(cb_sy, PARTS * 9);
        cb_push_back(cb_sy, PARTS * 9);
        cb_wait_front(cb_o, 8);
        const uint32_t o = get_read_ptr(cb_o), row = r / 16 * 1024 + r % 16 * 32;
        for (uint32_t h = 0; h < 8; h++)
            for (uint32_t t = 0; t < 8; t++)
                for (uint32_t f = 0; f < 2; f++) noc_async_write(o + t * 2048 + f * 512 + h * 32, y.get_noc_addr(8 * h + t) + row + f * 512, 32);
    }
    STAMP(4);
#ifdef STAMPS
    noc_async_write(get_write_ptr(cb_t), ga.get_noc_addr(c), 1024);        // over the gates: only for timing
#endif
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
