// out[r] = rows[r][ix[r]] for T rows (data movement only). rows: 32-bit row-major [1,1,T,V]; ix: uint32 row-major, one page or one a row;
// out: 32-bit row-major [1,1,1,32].
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0), V = get_compile_time_arg_val(1), IXR = get_compile_time_arg_val(2);   // rows a page of ix
    constexpr auto r_a = TensorAccessorArgs<3>();
    constexpr auto i_a = TensorAccessorArgs<r_a.next_compile_time_args_offset()>();
    constexpr auto o_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();
    const auto rows = TensorAccessor(r_a, get_arg_val<uint32_t>(0), V * 4);
    const auto ix = TensorAccessor(i_a, get_arg_val<uint32_t>(1), IXR * 4);
    const auto out = TensorAccessor(o_a, get_arg_val<uint32_t>(2), 128);
    const uint32_t i_l1 = get_write_ptr(0), o_l1 = i_l1 + 32 * 64, b_l1 = o_l1 + 128;
    for (uint32_t p = 0; p * IXR < T; p++) noc_async_read(ix.get_noc_addr(p), i_l1 + (IXR == 1 ? p * 64 : 0), IXR * 4);
    noc_async_read_barrier();
    volatile uint32_t* o = reinterpret_cast<volatile uint32_t*>(o_l1);
    for (uint32_t r = 0; r < 32; r++) o[r] = 0;
    for (uint32_t r = 0; r < T; r++) {
        const uint32_t c = *reinterpret_cast<volatile uint32_t*>(i_l1 + r * (IXR == 1 ? 64 : 4));
        noc_async_read(rows.get_noc_addr(r, c / 16 * 64), b_l1, 64);
        noc_async_read_barrier();
        o[r] = reinterpret_cast<volatile uint32_t*>(b_l1)[c % 16];
    }
    noc_async_write(o_l1, out.get_noc_addr(0), 128);
    noc_async_write_barrier();
}
