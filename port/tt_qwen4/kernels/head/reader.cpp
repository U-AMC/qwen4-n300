// Output table, reader: the weight columns of this core. Compile args: columns, then the accessor. Common arg: address of w.
#include "common.hpp"
#include "../step_dm.hpp"

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr auto w_a = TensorAccessorArgs<1>();
    const uint32_t tb = get_tile_size(cb_w);
    const auto w = TensorAccessor(w_a, arg(0), tb);
    for (uint32_t j = core_index(); j < N; j += NT) stream(w, cb_w, j, N, tb);
}
