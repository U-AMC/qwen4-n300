// Wide sparse attention, compute (common.hpp).
#include "common.hpp"
#include "../step_compute.hpp"
#include "api/compute/eltwise_unary/recip.h"

#ifdef STAMPS
#define STAMP(i) do { UNPACK((stamp_at(get_local_cb_interface(cb_t).fifo_rd_ptr << 4, 2, i))); PACK((stamp_at(get_local_cb_interface(cb_t).fifo_wr_ptr << 4, 3, i))); } while (0)
#else
#define STAMP(i)
#endif

void kernel_main() {
    constexpr uint32_t SCALE = get_compile_time_arg_val(0);
    const Work w(core_index());
    if (w.n == 0) return;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_aq, cb_K, cb_e);
    cb_wait_front(cb_one, 1);
    STAMP(0);
    for (uint32_t g = 0; g < w.n; g++) {
        uint32_t n = 0;                                        // tile rows with keys
        cb_wait_front(cb_aq, 8);
        for (uint32_t j = w.s[g].j0; j < w.s[g].j1; j++) {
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
        cb_pop_front(cb_aq, 8);
        STAMP(1 + 3 * g);
        if (n) {
            cb_wait_front(cb_e, n);
            cb_wait_front(cb_V, 8 * n);
            STAMP(2 + 3 * g);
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
        if (n) {
            cb_pop_front(cb_e, n);
            cb_pop_front(cb_V, 8 * n);
        }
        STAMP(3 + 3 * g);
    }
    if (w.own == 2) return;
    // what a matmul cuts off its factors is the same share of both sums, so it drops out
    const uint32_t parts = last(w.s[w.own].r) - home(w.s[w.own].r) + 1;
    cb_wait_front(cb_ag, 8);
    cb_wait_front(cb_sy, PARTS * 9);
    STAMP(7);
    pack_reconfig_data_format(cb_o);
    reconfig_full_operand(cb_sy, cb_sy);
    for (uint32_t t = 0; t < 8; t++) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 2; i++) {                     // register 0: the sum, 1: its row sums
            load(cb_sy, i ? 8 : t, i);
            for (uint32_t p = 1; p < parts; p++) {
                load(cb_sy, p * 9 + (i ? 8 : t), 2);
                add_binary_tile_init();
                add_binary_tile<DstRoundingMode::Default, DST_ACCUM_MODE, 4>(i, 2, i, UP);
            }
        }
        recip_tile_init();
        recip_tile(1);
        load(cb_ag, t, 2);
        sigmoid_tile_init();
        sigmoid_tile<UP, false, DST_ACCUM_MODE, 4>(2);
        mul_binary_tile_init();
        mul_binary_tile<DST_ACCUM_MODE, 4>(0, 1, 0, UP);
        mul_binary_tile<DST_ACCUM_MODE, 4>(0, 2, 0, UP);
        store(cb_o, 1);
    }
    STAMP(8);
}
