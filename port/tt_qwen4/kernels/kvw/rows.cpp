// Long-context K/V cache in 8 bits, one page per block of 4 positions (data movement only). An item = one row of this pass in one cache: read as
// bf16, packed to Bfp8_b groups (16 values share an exponent), written to position p = pos[POS_OFF + r * POS_STRIDE], i.e. page b * NBLK + p / 4.
// Page (1,088 bytes, G = 16 groups of 16 values, i = p % 4): bytes of group g, row i at 64 g + 16 i; exponent of group g, row i at 1024 + 16 i + g.
// So four rows of a group lie together, as in a tile face. src: bf16 row-major [1, T, B, 256]; cache: uint32 row-major [B, 1, NBLK, 272].
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"
#include "pack16.hpp"

void kernel_main() {
    constexpr uint32_t B = get_compile_time_arg_val(0), G = get_compile_time_arg_val(1), NBLK = get_compile_time_arg_val(2);
    constexpr uint32_t POS_STRIDE = get_compile_time_arg_val(3), POS_OFF = get_compile_time_arg_val(4), rowb = 32 * G, PAGE = 68 * G;
    constexpr auto s_a = TensorAccessorArgs<5>();
    constexpr auto c_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto p_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    const uint32_t p_bytes = get_arg_val<uint32_t>(1), n_items = get_arg_val<uint32_t>(2);
    const auto pa = TensorAccessor(p_a, get_arg_val<uint32_t>(0), p_bytes);
    const uint32_t p_l1 = get_write_ptr(3), r_l1 = p_l1 + 256, o_l1 = r_l1 + rowb, e_l1 = o_l1 + 16 * G;
    noc_async_read(pa.get_noc_addr(0), p_l1, p_bytes);
    noc_async_read_barrier();
    volatile int32_t* pos = reinterpret_cast<volatile int32_t*>(p_l1);
    for (uint32_t it = 0; it < n_items; it++) {
        const uint32_t b = get_arg_val<uint32_t>(3 + 4 * it), r = get_arg_val<uint32_t>(4 + 4 * it);
        const auto src = TensorAccessor(s_a, get_arg_val<uint32_t>(5 + 4 * it), rowb);
        const auto dst = TensorAccessor(c_a, get_arg_val<uint32_t>(6 + 4 * it), PAGE);
        const int32_t p = pos[POS_OFF + r * POS_STRIDE];
        if (p < 0) continue;
        noc_async_read(src.get_noc_addr(r * B + b), r_l1, rowb);
        noc_async_read_barrier();
        asm volatile("" ::: "memory");
        for (uint32_t g = 0; g < G; g++)
            reinterpret_cast<uint8_t*>(e_l1)[g] = pack16(reinterpret_cast<const uint16_t*>(r_l1) + 16 * g, reinterpret_cast<uint8_t*>(o_l1) + 16 * g);
        asm volatile("" ::: "memory");
        (void)reinterpret_cast<volatile uint8_t*>(e_l1)[G - 1];                 // read back: in L1 before the NoC picks it up
        const uint32_t page = b * NBLK + p / 4, i = 16 * (p % 4);
        for (uint32_t g = 0; g < G; g++) noc_async_write(o_l1 + 16 * g, dst.get_noc_addr(page, 64 * g + i), 16);
        noc_async_write(e_l1, dst.get_noc_addr(page, 64 * G + i), G);
        noc_async_write_barrier();
    }
}
