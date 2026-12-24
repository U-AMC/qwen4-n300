// Attention input, writer: rows to the cores that work on them; then their results, the caches included. Common args: mcast corners, COORD, the
// xy of cores 0..63 (index 6 + 2 c), then addresses: position, dense K, dense V, 8-bit K, 8-bit V, ring of raw keys, block keys, iq.
#include "common.hpp"
#include "../step_dm.hpp"
#include "../kvw/pack16.hpp"

constexpr uint32_t A = 6 + 2 * NT;
inline uint64_t to(uint32_t c, uint32_t a) { return get_noc_addr(arg(6 + 2 * c), arg(7 + 2 * c), a); }

void kernel_main() {
    constexpr uint32_t SD = get_compile_time_arg_val(0);       // positions of the dense caches
    constexpr auto p_a = TensorAccessorArgs<1>();
    constexpr auto d_a = TensorAccessorArgs<p_a.next_compile_time_args_offset()>();
    constexpr auto b_a = TensorAccessorArgs<d_a.next_compile_time_args_offset()>();
    constexpr auto r_a = TensorAccessorArgs<b_a.next_compile_time_args_offset()>();
    constexpr auto k_a = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    constexpr auto i_a = TensorAccessorArgs<k_a.next_compile_time_args_offset()>();
    const uint32_t c = core_index(), in = get_write_ptr(cb_in), ag = get_write_ptr(cb_ag);
    cb_reserve_back(cb_xs, KT);
    cb_push_back(cb_xs, KT);
    if (c >= NN) {
        for (uint32_t u = c - NN; u < ITEMS; u += NCOL) {
            const Item it = item(u);
            cb_wait_front(cb_c, 1);
            const uint32_t t = get_read_ptr(cb_c), dst = it.core == NT ? u - 100 : it.core, a = it.core == NT ? ag : in + it.tile * F + it.row * 64;
            for (uint32_t f = 0; f < 2; f++) noc_async_write(t + f * 1024, to(dst, a + f * 1024), 64);
            noc_async_write_barrier();
            if (it.core != NT) noc_semaphore_inc(to(dst, get_semaphore(S_IN)), 1);
            cb_pop_front(cb_c, 1);
        }
        noc_async_atomic_barrier();
        return;
    }
    const uint32_t n = width(c), s = get_write_ptr(cb_s) + 3072;                               // the reader uses the rest of the scratch
    noc_async_read(TensorAccessor(p_a, arg(A), 32).get_noc_addr(0), s, 32);
    cb_reserve_back(cb_in, 8);
    noc_semaphore_wait_min(sem(S_IN), c == 0 ? 64 : c == 3 ? 16 : n);
    cb_push_back(cb_in, 8);
    noc_async_read_barrier();
    const uint32_t pos = reinterpret_cast<words>(s)[0];
    if (c == 0) {                                              // tiles of 16 rows in bf16: 2 x 512 bytes
        const uint32_t aq = get_write_ptr(cb_aq);
        cb_wait_front(cb_o, 8);
        for (uint32_t t = 0; t < 8; t++)
            for (uint32_t f = 0; f < 2; f++) noc_async_write(get_read_ptr(cb_o) + t * F16 + f * 512, get_noc_addr(aq + t * 1024 + f * 512), 256);
        cast_begin();
        cast(aq, others(aq), 8192, false);
    } else if (c < 3) {                                        // position pos of the bf16 tiles and of the 8-bit pages (kvw/rows.cpp)
        cb_wait_front(cb_o, 8);
        const uint32_t o = get_read_ptr(cb_o), q = s + 64, e = q + 256, i = 16 * (pos % 4);
        const auto dense = TensorAccessor(d_a, arg(A + c), F16);
        const auto pages = TensorAccessor(b_a, arg(A + 2 + c), 1088);
        if (pos < SD)
            for (uint32_t t = 0; t < 8; t++)
                for (uint32_t f = 0; f < 2; f++) noc_async_write(o + t * F16 + f * 512, dense.get_noc_addr(pos / 32 * 8 + t, pos % 32 / 16 * 1024 + f * 512 + pos % 16 * 32), 32);
        for (uint32_t g = 0; g < 16; g++)
            reinterpret_cast<uint8_t*>(e)[g] = pack16(reinterpret_cast<const uint16_t*>(o + g / 2 * F16 + g % 2 * 512), reinterpret_cast<uint8_t*>(q + 16 * g));
        asm volatile("" ::: "memory");
        (void)reinterpret_cast<volatile uint8_t*>(e)[15];                                      // read back: in L1 before the NoC picks it up
        for (uint32_t g = 0; g < 16; g++) noc_async_write(q + 16 * g, pages.get_noc_addr(pos / 4, 64 * g + i), 16);
        noc_async_write(e, pages.get_noc_addr(pos / 4, 1024 + i), 16);
    } else if (c == 3) {                                       // head h = page 4 h + t, row 0
        const auto iq = TensorAccessor(i_a, arg(A + 7), F);
        cb_wait_front(cb_oq, 4);
        for (uint32_t h = 0; h < 4; h++)
            for (uint32_t t = 0; t < 4; t++)
                for (uint32_t f = 0; f < 2; f++) noc_async_write(get_read_ptr(cb_oq) + t * F + f * 1024 + h * 64, iq.get_noc_addr(4 * h + t, f * 1024), 64);
    } else {
        const auto ring = TensorAccessor(r_a, arg(A + 5), F16);
        const auto keys = TensorAccessor(k_a, arg(A + 6), F16);
        const uint32_t b = pos / 4, row = b % 8 * 4, at = row / 16 * 1024 + row % 16 * 32;       // the block's 4 rows of the ring
        cb_reserve_back(cb_ring, 4);
        const uint32_t w = get_write_ptr(cb_ring);
        for (uint32_t t = 0; t < 4; t++)
            for (uint32_t f = 0; f < 2; f++) noc_async_read(ring.get_noc_addr(t, at + f * 512), w + t * F16 + f * 512, 128);
        cb_wait_front(cb_raw, 4);
        noc_async_read_barrier();
        for (uint32_t t = 0; t < 4; t++)
            for (uint32_t f = 0; f < 2; f++) {
                const uint32_t from = get_read_ptr(cb_raw) + t * F16 + f * 512;
                noc_async_write(from, ring.get_noc_addr(t, at + f * 512 + pos % 4 * 32), 32);
                noc_async_write(from, get_noc_addr(w + t * F16 + f * 512 + pos % 4 * 32), 32);
            }
        noc_async_write_barrier();
        cb_push_back(cb_ring, 4);
        cb_wait_front(cb_o, 4);
        for (uint32_t t = 0; t < 4; t++)
            for (uint32_t f = 0; f < 2; f++) noc_async_write(get_read_ptr(cb_o) + t * F16 + f * 512, keys.get_noc_addr(b / 32 * 4 + t, b % 32 / 16 * 1024 + f * 512 + b % 16 * 32), 32);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
