// N-gram layer, writer. Common arg: address of the result.
#include "common.hpp"
#include "../step_dm.hpp"

void kernel_main() {
    constexpr auto o_a = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(o_a, arg(0), F);
    for (uint32_t j = core_index(); j < ITEMS; j += NT) {
        cb_wait_front(cb_o, 1);
        noc_async_write(get_read_ptr(cb_o), out.get_noc_addr(j), F);
        noc_async_writes_flushed();
        cb_pop_front(cb_o, 1);
    }
    noc_async_write_barrier();
}
