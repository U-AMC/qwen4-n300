// Output table, compute: one tile of logits a column. Compile arg: columns.
#include "common.hpp"
#include "../step_compute.hpp"

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_xs, cb_w, cb_o);
    matmul_init(cb_xs, cb_w, 0);
    cb_wait_front(cb_xs, KT);
    for (uint32_t j = core_index(); j < N; j += NT) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < KT; k += CH) {
            cb_wait_front(cb_w, CH);
            for (uint32_t t = 0; t < CH; t++) matmul_tiles(cb_xs, cb_w, k + t, t, 0);
            cb_pop_front(cb_w, CH);
        }
        tile_regs_commit();
        cb_reserve_back(cb_o, 1);
        tile_regs_wait();
        pack_tile(0, cb_o, 0);
        tile_regs_release();
        cb_push_back(cb_o, 1);
    }
}
