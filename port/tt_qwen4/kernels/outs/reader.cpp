#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"
#include "common.hpp"

void kernel_main() {
    constexpr auto x_a = TensorAccessorArgs<0>();
    constexpr auto w_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    const uint32_t c = core_index(), tx = get_tile_size(cb_in), tw = get_tile_size(cb_w);
    const auto x = TensorAccessor(x_a, get_common_arg_val<uint32_t>(0), tx);
    const auto w = TensorAccessor(w_a, get_common_arg_val<uint32_t>(1), tw);
    for (uint32_t k = c; k < KT; k += NT) {
        cb_reserve_back(cb_in, 1);
        noc_async_read(x.get_noc_addr(k), get_write_ptr(cb_in), tx);
        noc_async_read_barrier();
        cb_push_back(cb_in, 1);
    }
    for (uint32_t k = 0; k < KT; k += CH) {
        cb_reserve_back(cb_w, CH);
        for (uint32_t t = 0; t < CH; t++) noc_async_read(w.get_noc_addr((k + t) * NT + c), get_write_ptr(cb_w) + t * tw, tw);
        noc_async_read_barrier();
        cb_push_back(cb_w, CH);
    }
}
