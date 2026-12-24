#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "common.hpp"

inline void store(uint32_t cb) {
    tile_regs_commit();
    cb_reserve_back(cb, 1);
    tile_regs_wait();
    pack_tile(0, cb, 0);
    tile_regs_release();
    cb_push_back(cb, 1);
}

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_xs, cb_w, cb_b);
    reconfig_data_format_srca(cb_in);
    copy_init(cb_in);
    for (uint32_t k = core_index(); k < KT; k += NT) {
        cb_wait_front(cb_in, 1);
        tile_regs_acquire();
        copy_tile(cb_in, 0, 0);
        store(cb_b);
        cb_pop_front(cb_in, 1);
    }
    pack_reconfig_data_format(cb_y);
    reconfig_full_operand(cb_w, cb_xs);
    matmul_init(cb_xs, cb_w, 0);
    cb_wait_front(cb_xs, KT);
    tile_regs_acquire();
    for (uint32_t k = 0; k < KT; k += CH) {
        cb_wait_front(cb_w, CH);
        for (uint32_t t = 0; t < CH; t++) matmul_tiles(cb_xs, cb_w, k + t, t, 0);
        cb_pop_front(cb_w, CH);
    }
    store(cb_y);
}
