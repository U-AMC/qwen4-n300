// N-gram layer, compute. Rows 2.. of the taps are never written: R and gv are zero there, and the result is cleared below by the rows the vector unit works on (0..3) and R itself.
#include "common.hpp"
#include "../step_compute.hpp"

void kernel_main() {
    compute_kernel_hw_startup(cb_T, cb_W, cb_o);
    for (uint32_t j = core_index(); j < ITEMS; j += NT) {
        cb_wait_front(cb_T, TAPS);
        cb_wait_front(cb_W, TAPS);
        tile_regs_acquire();
        for (uint32_t k = 0; k < TAPS; k++) {
            load(cb_T, k, k ? 1 : 0);
            load(cb_W, k, 2);
            mul_binary_tile_init();
            mul(k ? 1 : 0, 2, k ? 1 : 0);
            if (k) {
                add_binary_tile_init();
                add(0, 1, 0);
            }
        }
        silu_tile_init();
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, 2), 0, UP));
        cb_wait_front(cb_g, 1);
        cb_wait_front(cb_R, 1);
        load(cb_g, 0, 1);
        load(cb_R, 0, 2);
        add_binary_tile_init();
        add(0, 1, 1);
        add(1, 2, 2);                                          // into R's register: its other rows stay as they are, zero
        store(cb_o, 1, 2);
        cb_pop_front(cb_T, TAPS);
        cb_pop_front(cb_W, TAPS);
        cb_pop_front(cb_g, 1);
        cb_pop_front(cb_R, 1);
    }
}
