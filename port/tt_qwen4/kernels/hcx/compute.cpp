// Wide hyper-connection step, compute (common.hpp). R itself is only touched in fp32 (straight into the registers, SFPU). What a matmul cuts off its fp32 factors
// is made up for on average (SCALE_BITS, from khc.CUT).
#include "common.hpp"
#include "../step_compute.hpp"
#include "api/compute/eltwise_binary.h"
#ifdef STAMPS
#define STAMP(i) do { UNPACK((stamp_at(get_local_cb_interface(cb_s).fifo_rd_ptr << 4, 2, i))); PACK((stamp_at(get_local_cb_interface(cb_s).fifo_wr_ptr << 4, 3, i))); } while (0)
#else
#define STAMP(i)
#endif
inline void to_dest(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);
    load(cb, i, d);
}
inline void times(uint32_t a, uint32_t b, uint32_t o) { mul_binary_tile_init(); mul_binary_tile(a, b, o); }
inline void plus(uint32_t a, uint32_t b, uint32_t o) { add_binary_tile_init(); add_binary_tile(a, b, o); }
inline void two(uint32_t cb0, uint32_t cb1, uint32_t b) {      // registers 0, 1 -> tile b of cb0, cb1
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, cb0, b);
    pack_tile<true>(1, cb1, b);
    tile_regs_release();
}

void kernel_main() {
    constexpr uint32_t TWO_BITS = get_compile_time_arg_val(0), INVH_BITS = get_compile_time_arg_val(1), EPS_BITS = get_compile_time_arg_val(2), SCALE_BITS = get_compile_time_arg_val(3);
    const uint32_t c = core_index();
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_k, cb_k, cb_g);
    STAMP(0);
    cb_reserve_back(cb_sq, 4);
#ifdef WRITE
    constexpr uint32_t R = cb_R2;
    cb_wait_front(cb_y, 1);
    STAMP(1);
    cb_reserve_back(cb_R2, 4);
    for (uint32_t b = 0; b < 4; b++) {
        mm_begin(cb_c, cb_k);
        tile_regs_acquire();
        matmul_tiles(cb_c, cb_k, 0, K_E + b, 0);
        sigmoid_tile_init();
        sigmoid_tile(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, TWO_BITS);
        to_dest(cb_y, 0, 1);
        times(0, 1, 0);
        to_dest(cb_R, b, 1);
        plus(0, 1, 0);
        times(0, 0, 1);
        two(cb_R2, cb_sq, b);
    }
    cb_push_back(cb_R2, 4);
#else
    constexpr uint32_t R = cb_R;
    for (uint32_t b = 0; b < 4; b++) {
        tile_regs_acquire();
        to_dest(cb_R, b, 0);
        times(0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_sq, b);
        tile_regs_release();
    }
#endif
    cb_push_back(cb_sq, 4);
    cb_wait_front(cb_sq, 4);
    mm_begin(cb_k, cb_sq, 1);
    tile_regs_acquire();
    for (uint32_t b = 0; b < 4; b++) matmul_tiles(cb_k, cb_sq, K_S + b, b, 0);         // row b = the row sums of branch b
    store(cb_g, 1);
    STAMP(2);
    if (c == COORD) {
        cb_wait_front(cb_gs, 8);
        mm_begin(cb_k, cb_gs);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 8; i++) matmul_tiles(cb_k, cb_gs, K_W, i, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, INVH_BITS);
        add_unary_tile(0, EPS_BITS);
        rsqrt_tile_init();
        rsqrt_tile(0);
        store(cb_io, 1);
    }
#ifdef WRITE
    cb_wait_front(cb_R2, 4);
#endif
    cb_wait_front(cb_z, 1);
    cb_wait_front(cb_w, 4);
    STAMP(3);
    cb_reserve_back(cb_Rn, 4);
    cb_reserve_back(cb_Rw, 4);
    for (uint32_t b = 0; b < 4; b++) {
        mm_begin(cb_z, cb_k);
        tile_regs_acquire();
        matmul_tiles(cb_z, cb_k, 0, K_S + b, 0);               // 1 / rms of the row, in every column
        to_dest(R, b, 1);
        times(0, 1, 0);
        to_dest(cb_w, b, 1);
        times(0, 1, 1);
        two(cb_Rn, cb_Rw, b);
    }
    cb_push_back(cb_Rn, 4);
    cb_push_back(cb_Rw, 4);
    cb_wait_front(cb_Rn, 4);
    cb_wait_front(cb_dn, 4 * DN);
    STAMP(4);
    mm_begin(cb_Rn, cb_dn);
    for (uint32_t i = 0; i < DN / NN; i++) {
        const uint32_t n = group(c, i);
        tile_regs_acquire();
        for (uint32_t b = 0; b < 4; b++)
            for (uint32_t q = 0; q < NN; q++) matmul_tiles(cb_Rn, cb_dn, b, 4 * n + b * NN + q, q);
        store(cb_dp, NN);
    }
    STAMP(5);
    const uint32_t own = column_of(c);
    if (own < DN) {
        cb_wait_front(cb_ds, NT);
        STAMP(6);
        reconfig_data_format(cb_ds, cb_ds);
        add_init(cb_ds, cb_ds, true);
        tile_regs_acquire();
        for (uint32_t i = 0; i < NT; i += 2) add_tiles(cb_ds, cb_ds, i, i + 1, 0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, SCALE_BITS);
        if (own < LRT) {
            silu_tile_init();
            silu_tile(0);
        }
        const uint32_t o = own < LRT ? cb_do : cb_dc;
        pack_reconfig_data_format(o);
        store(o, 1);
        pack_reconfig_data_format(cb_xa);
    }
    cb_wait_front(cb_lo, LRT);
    STAMP(7);
    cb_wait_front(cb_up, 4 * LRT);
    cb_wait_front(cb_Rw, 4);
    for (uint32_t h = 0; h < 4; h += 2) {
        mm_begin(cb_lo, cb_up);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 2; i++)
            for (uint32_t k = 0; k < LRT; k++) matmul_tiles(cb_lo, cb_up, k, (h + i) * LRT + k, i);
        sigmoid_tile_init();
        sigmoid_tile(0);
        sigmoid_tile(1);
        to_dest(cb_Rw, h, 2);
        load(cb_Rw, h + 1, 3);
        times(0, 2, 0);
        times(1, 3, 1);
        plus(0, 1, 0);
        if (h) {
            cb_wait_front(cb_xa, 1);
            to_dest(cb_xa, 0, 1);
            plus(0, 1, 0);
        }
        store(h ? cb_xo : cb_xa, 1);
    }
    STAMP(8);
}
