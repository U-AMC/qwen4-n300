// Wide experts, compute (common.hpp). Fidelity HiFi3: BFP4 x bf16 loses 0.3 % there, 2 % at HiFi2.
#include "common.hpp"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#ifdef STAMPS
#define STAMP(i) do { UNPACK((stamp_at(get_local_cb_interface(cb_s).fifo_rd_ptr << 4, 2, i))); PACK((stamp_at(get_local_cb_interface(cb_s).fifo_wr_ptr << 4, 3, i))); } while (0)
#else
#define STAMP(i)
#endif

void kernel_main() {
    const uint32_t core = core_index();
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_g, cb_h);
    STAMP(0);
    cb_wait_front(cb_ctl, 1);
    cb_wait_front(cb_x, KT);
    STAMP(1);
    const uint32_t count = read_tile_value(cb_ctl, 0, 0);
    for (uint32_t i = core; i < count * FT; i += NT) {
        const bool shared = read_tile_value(cb_ctl, 0, CTL_SLOTS + i / FT) == PER_CHIP;
        const uint32_t g = shared ? cb_g8 : cb_g, u = shared ? cb_u8 : cb_u;
        reconfig_full_operand(g, cb_x);
        matmul_init(cb_x, g, 0);
        tile_regs_acquire();
        for (uint32_t k = 0; k < KT; k += CH) {
            cb_wait_front(g, CH);
            for (uint32_t t = 0; t < CH; t++) matmul_tiles(cb_x, g, k + t, t, 0);
            cb_pop_front(g, CH);
            cb_wait_front(u, CH);
            for (uint32_t t = 0; t < CH; t++) matmul_tiles(cb_x, u, k + t, t, 1);
            cb_pop_front(u, CH);
        }
        silu_tile_init();
        silu_tile(0);
        cb_wait_front(cb_w, 1);
        reconfig_data_format_srca(cb_w);
        copy_init(cb_w);
        copy_tile(cb_w, 0, 2);
        cb_pop_front(cb_w, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        mul_binary_tile(0, 2, 0);
        tile_regs_commit();
        cb_reserve_back(cb_h, 1);
        tile_regs_wait();
        pack_tile(0, cb_h, 0);
        tile_regs_release();
        cb_push_back(cb_h, 1);
    }
    STAMP(2);
    pack_reconfig_data_format(cb_y);
    reconfig_full_operand(cb_d, cb_hr);
    matmul_init(cb_hr, cb_d, 0);
    tile_regs_acquire();
    for (uint32_t j = 0; j < count; j++) {                     // a new matmul_init here would drop the sum so far: only the format of the weights changes
        if (j % BE == 0) cb_wait_front(cb_hr, ITEM_BATCH);
        const uint32_t d = read_tile_value(cb_ctl, 0, CTL_SLOTS + j) == PER_CHIP ? cb_d8 : cb_d;
        if (d != cb_d) reconfig_data_format_srca(cb_d, d);
        for (uint32_t k = 0; k < FT; k += CH) {
            cb_wait_front(d, CH);
            for (uint32_t t = 0; t < CH; t++) matmul_tiles(cb_hr, d, j % BE * FT + k + t, t, 0);
            cb_pop_front(d, CH);
        }
        if (d != cb_d) reconfig_data_format_srca(d, cb_d);
        if (j % BE == BE - 1 || j + 1 == count) cb_pop_front(cb_hr, ITEM_BATCH);
    }
    tile_regs_commit();
    cb_reserve_back(cb_y, 1);
    tile_regs_wait();
    pack_tile(0, cb_y, 0);
    tile_regs_release();
    cb_push_back(cb_y, 1);
    STAMP(3);
}
