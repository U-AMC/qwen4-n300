// Block scores of the sparse attention, reader: the indexer queries (4 heads x 4 tiles, once), then the block keys of this core's tile columns
// p, p + P, ... (32 blocks each), as far as the last row of the pass sees complete blocks.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    constexpr uint32_t P = get_compile_time_arg_val(0), T = get_compile_time_arg_val(1), NC = get_compile_time_arg_val(2), TB = 4096, KB = get_compile_time_arg_val(3);
    constexpr auto i_a = TensorAccessorArgs<4>();
    constexpr auto b_a = TensorAccessorArgs<i_a.next_compile_time_args_offset()>();
    constexpr auto q_a = TensorAccessorArgs<b_a.next_compile_time_args_offset()>();
    const uint32_t p = get_arg_val<uint32_t>(0);
    const auto ia = TensorAccessor(i_a, get_arg_val<uint32_t>(1), TB);
    const auto ba = TensorAccessor(b_a, get_arg_val<uint32_t>(2), KB);
    const auto qa = TensorAccessor(q_a, get_arg_val<uint32_t>(3), 128);
    cb_reserve_back(2, 1);
    volatile uint32_t* head = reinterpret_cast<volatile uint32_t*>(get_write_ptr(2));
    noc_async_read(qa.get_noc_addr(T - 1), get_write_ptr(2), 128);
    cb_reserve_back(0, 16);
    for (uint32_t t = 0; t < 16; t++) noc_async_read(ia.get_noc_addr(t), get_write_ptr(0) + t * TB, TB);
    noc_async_read_barrier();
    const uint32_t cb = static_cast<uint32_t>(reinterpret_cast<volatile float*>(head)[2]), cols = (cb + 31) / 32;
    const uint32_t last = cols < NC ? cols : NC;
    head[0] = last > p ? (last - p + P - 1) / P : 0;       // tile columns of this core, for the compute kernel
    cb_push_back(2, 1);
    cb_push_back(0, 16);
    for (uint32_t c = p; c < last; c += P) {
        cb_reserve_back(1, 4);
        for (uint32_t k = 0; k < 4; k++) noc_async_read(ba.get_noc_addr(c * 4 + k), get_write_ptr(1) + k * KB, KB);
        noc_async_read_barrier();
        cb_push_back(1, 4);
    }
}
