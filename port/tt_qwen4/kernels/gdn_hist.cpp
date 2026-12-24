// Conv history of a recurrent layer after a commit of n tokens (data movement only): rows n..n+2 of the pass's conv rows E become rows 0..2
// of hist, the rest stays zero. E, hist: fp32 TILE [1,1,32,W]. sel: fp32 row-major [1,1,32,32], row 0 holds a 1 in column n.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr auto e_a = TensorAccessorArgs<0>();
    constexpr auto h_a = TensorAccessorArgs<e_a.next_compile_time_args_offset()>();
    constexpr auto s_a = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr uint32_t TB = 4096, FACE = 1024, ROW = 64;
    const uint32_t j0 = get_arg_val<uint32_t>(0), n = get_arg_val<uint32_t>(1);
    const auto e = TensorAccessor(e_a, get_arg_val<uint32_t>(2), TB);
    const auto h = TensorAccessor(h_a, get_arg_val<uint32_t>(3), TB);
    const auto s = TensorAccessor(s_a, get_arg_val<uint32_t>(4), 128);
    const uint32_t in = get_write_ptr(0), out = in + n * TB;
    noc_async_read(s.get_noc_addr(0), in, 128);
    noc_async_read_barrier();
    volatile uint32_t* sel = reinterpret_cast<volatile uint32_t*>(in);
    uint32_t r0 = 0;
    while (r0 < 29 && sel[r0] == 0) r0++;
    volatile uint32_t* z = reinterpret_cast<volatile uint32_t*>(out);
    for (uint32_t i = 0; i < n * TB / 4; i++) z[i] = 0;
    for (uint32_t t = 0; t < n; t++) noc_async_read(e.get_noc_addr(j0 + t), in + t * TB, TB);
    noc_async_read_barrier();
    for (uint32_t t = 0; t < n; t++) {
        for (uint32_t j = 0; j < 3; j++) {
            const uint32_t r = r0 + j, so = (r / 16) * 2 * FACE + (r % 16) * ROW;
            for (uint32_t f = 0; f < 2; f++) {
                volatile uint32_t* a = reinterpret_cast<volatile uint32_t*>(in + t * TB + so + f * FACE);
                volatile uint32_t* b = reinterpret_cast<volatile uint32_t*>(out + t * TB + j * ROW + f * FACE);
                for (uint32_t i = 0; i < 16; i++) b[i] = a[i];
            }
        }
        noc_async_write(out + t * TB, h.get_noc_addr(j0 + t), TB);
    }
    noc_async_write_barrier();
}
