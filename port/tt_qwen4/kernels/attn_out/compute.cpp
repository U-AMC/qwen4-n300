// Attention output, compute (common.hpp).
#include "common.hpp"
#include "../step_compute.hpp"
#include "api/compute/eltwise_unary/recip.h"

void kernel_main() {
    constexpr uint32_t SCALE = get_compile_time_arg_val(0);
    const uint32_t c = core_index();
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_aq, cb_K, cb_e);
    uint32_t n = 0;                                            // tile rows with keys
    for (uint32_t j = c; j < ROWS; j += NT) {
        cb_wait_front(cb_m, 1);
        const uint32_t have = read_tile_value(cb_m, 0, 8 * 16);
        if (have) {
            cb_wait_front(cb_K, 8);
            mm_begin(cb_aq, cb_K, 1);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 8; k++) matmul_tiles(cb_aq, cb_K, k, k, 0);
            cb_pop_front(cb_K, 8);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, SCALE);
            exp_tile_init();
            exp_tile(0);
            if (have < 32) {
                reconfig_full_operand(cb_m, cb_m);
                load(cb_m, 0, 1);
                mul_binary_tile_init();
                mul_binary_tile<DST_ACCUM_MODE, 4>(0, 1, 0, UP);
            }
            store(cb_e, 1);
            n++;
        }
        cb_pop_front(cb_m, 1);
    }
    if (n) {
        cb_wait_front(cb_e, n);
        cb_wait_front(cb_V, 8 * n);
        mm_begin(cb_e, cb_V);
    }
    for (uint32_t t = 0; t < 8; t += 4) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; j++)
            for (uint32_t k = 0; k < 4; k++) matmul_tiles(cb_e, cb_V, j, 8 * j + t + k, k);
        store(cb_P, 4);
    }
    mm_begin(cb_e, cb_one);
    tile_regs_acquire();
    for (uint32_t j = 0; j < n; j++) matmul_tiles(cb_e, cb_one, j, 0, 0);
    store(cb_P, 1);
    // the parts of all cores: what a matmul cuts off its factors is the same share of both sums, so it drops out
    cb_wait_front(cb_sy, 2);
    cb_wait_front(cb_sz, 2);
    pack_reconfig_data_format(cb_yb);
    mm_begin(cb_one, cb_sy);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 2; i++) {
        matmul_tiles(cb_one, cb_sy, 0, i, 0);
        matmul_tiles(cb_one, cb_sz, 0, i, 1);
    }
    recip_tile_init();
    recip_tile(1);
    reconfig_data_format_srca(cb_ag);
    load(cb_ag, 0, 2);
    sigmoid_tile_init();
    sigmoid_tile<UP, false, DST_ACCUM_MODE, 2>(2);
    mul_binary_tile_init();
    mul(0, 1, 0);
    mul(0, 2, 0);
    store(cb_yb, 1);
    pack_reconfig_data_format(cb_o);
    cb_wait_front(cb_ys, KT);
    column(cb_ys, cb_w);
    store(cb_o, 1);
}
