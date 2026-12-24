// Recurrent layer, compute (common.hpp).
#include "common.hpp"
#include "../step_compute.hpp"
#ifdef STAMPS
#define STAMP(i) do { UNPACK((stamp_at(get_local_cb_interface(cb_s).fifo_rd_ptr << 4, 2, i))); PACK((stamp_at(get_local_cb_interface(cb_s).fifo_wr_ptr << 4, 3, i))); } while (0)
#else
#define STAMP(i)
#endif

constexpr uint32_t ONE = 0x3f800000u;
inline void squares(uint32_t cb) {                             // of 4 tiles -> cb_sq
    cb_wait_front(cb, 4);
    reconfig_full_operand(cb, cb);
    copy_init(cb);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 4; i++) copy_tile(cb, i, i);
    mul_binary_tile_init();
    for (uint32_t i = 0; i < 4; i++) mul(i, i, i);
    store(cb_sq, 4);
}
inline void inverse_norm(uint32_t pre, uint32_t eps) {         // 1 / sqrt(row sum of cb_sq * pre + eps), in all columns -> cb_inv
    cb_wait_front(cb_sq, 4);
    mm_begin(cb_sq, cb_one);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 4; i++) matmul_tiles(cb_sq, cb_one, i, 0, 0);
    cb_pop_front(cb_sq, 4);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, pre, UP);
    add_unary_tile(0, eps, UP);
    rsqrt_tile_init();
    rsqrt_tile(0, UP);
    store(cb_inv, 1);
    cb_wait_front(cb_inv, 1);
}

inline void head_core() {
    constexpr uint32_t PRE_L2 = get_compile_time_arg_val(0), PRE_RMS = get_compile_time_arg_val(1), EPS_L2 = get_compile_time_arg_val(2), EPS_RMS = get_compile_time_arg_val(3);
    // q in row 0, k in row 1: norms, qn . kn, both @ S
    squares(cb_qk);
    STAMP(1);
    inverse_norm(PRE_L2, EPS_L2);
    reconfig_full_operand(cb_qk, cb_qk);
    for (uint32_t i = 0; i < 4; i += 2) {
        tile_regs_acquire();
        copy_init(cb_qk);
        copy_tile(cb_qk, i, 0);
        copy_tile(cb_qk, i + 1, 1);
        load(cb_inv, 0, 2);
        mul_binary_tile_init();
        mul(0, 2, 0);
        mul(1, 2, 1);
        store(cb_n, 2);
    }
    cb_pop_front(cb_inv, 1);
    cb_wait_front(cb_n, 4);
    mm_begin(cb_n, cb_n, 1);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 4; i++) matmul_tiles(cb_n, cb_n, i, i, 0);
    store(cb_pp, 1);
    cb_wait_front(cb_S, 16);
    mm_begin(cb_n, cb_S);
    tile_regs_acquire();
    for (uint32_t j = 0; j < 4; j++)
        for (uint32_t i = 0; i < 4; i++) matmul_tiles(cb_n, cb_S, j, 4 * j + i, i);
    store(cb_qs, 4);
    // decay and write gate of this head: element 0 of the tiles alpha, dt, a, beta
    cb_wait_front(cb_ab, 4);
    reconfig_full_operand(cb_ab, cb_ab);
    tile_regs_acquire();
    load(cb_ab, 0, 0);
    copy_tile(cb_ab, 1, 1);
    copy_tile(cb_ab, 2, 2);
    copy_tile(cb_ab, 3, 3);
    add_binary_tile_init();
    add(0, 1, 0);
    softplus_tile_init();
    softplus_tile(0, ONE, ONE, 0x41a00000u);
    mul_binary_tile_init();
    mul(0, 2, 0);
    exp_tile_init();
    exp_tile(0);
    sigmoid_tile_init();
    sigmoid_tile(3);
    tile_regs_commit();
    cb_reserve_back(cb_eb, 2);
    tile_regs_wait();
    pack_tile(0, cb_eb, 0);
    pack_tile(3, cb_eb, 1);
    tile_regs_release();
    cb_push_back(cb_eb, 2);
    STAMP(2);
    // O (row 0) and U (row 1)
    cb_wait_front(cb_C, 2);
    cb_wait_front(cb_qs, 4);
    cb_wait_front(cb_v, 4);
    STAMP(3);
    mm_begin(cb_C, cb_qs);
    for (uint32_t t = 0; t < 2; t++) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4; i++) matmul_tiles(cb_C, cb_qs, t, i, i);
        for (uint32_t i = 0; i < 4; i++) matmul_tiles(cb_C, cb_v, t, i, i);
        store(t ? cb_U : cb_O, 4);
    }
    // S <- e S + kn^T U
    reconfig_data_format_srca(cb_n);
    transpose_init(cb_n);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 4; i++) transpose_tile(cb_n, i, i);
    store(cb_kT, 4);
    const uint32_t e = read_tile_value(cb_C, 0, 7 * 16 + 9);
    cb_wait_front(cb_kT, 4);
    cb_wait_front(cb_U, 4);
    cb_wait_front(cb_Sx, 16);
    for (uint32_t t = 0; t < 16; t += 2) {
        mm_begin(cb_kT, cb_U);
        tile_regs_acquire();
        matmul_tiles(cb_kT, cb_U, t / 4, t % 4, 0);
        matmul_tiles(cb_kT, cb_U, t / 4, t % 4 + 1, 1);
        reconfig_data_format_srca(cb_Sx);
        copy_init(cb_Sx);
        copy_tile(cb_Sx, t, 2);
        copy_tile(cb_Sx, t + 1, 3);
        binop_with_scalar_tile_init();
        mul_unary_tile(2, e);
        mul_unary_tile(3, e);
        add_binary_tile_init();
        add_binary_tile(0, 2, 0);
        add_binary_tile(1, 3, 1);
        store(cb_So, 2);
    }
    STAMP(4);
    // y
    squares(cb_O);
    inverse_norm(PRE_RMS, EPS_RMS);
    cb_wait_front(cb_nw, 4);
    cb_wait_front(cb_z, 4);
    STAMP(5);
    pack_reconfig_data_format(cb_y);
    reconfig_full_operand(cb_O, cb_O);
    for (uint32_t i = 0; i < 4; i += 2) {
        tile_regs_acquire();
        copy_init(cb_O);
        copy_tile(cb_O, i, 0);
        copy_tile(cb_O, i + 1, 1);
        load(cb_inv, 0, 2);
        mul_binary_tile_init();
        mul(0, 2, 0);
        mul(1, 2, 1);
        load(cb_nw, i, 2);
        copy_tile(cb_nw, i + 1, 3);
        mul_binary_tile_init();
        mul(0, 2, 0);
        mul(1, 3, 1);
        load(cb_z, i, 2);
        copy_tile(cb_z, i + 1, 3);
        sigmoid_tile_init();
        sigmoid_tile<UP, false, DST_ACCUM_MODE, 2>(2);
        sigmoid_tile<UP, false, DST_ACCUM_MODE, 2>(3);
        mul_binary_tile_init();
        mul(0, 2, 0);
        mul(1, 3, 1);
        store(cb_y, 2);
    }
    pack_reconfig_data_format(cb_o);
    STAMP(6);
}

void kernel_main() {
    const uint32_t c = core_index();
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_xs, cb_w, cb_c);
    STAMP(0);
    cb_wait_front(cb_xs, KT);
    if (c < NHEAD) {
        if (c < 2) {
            column(cb_xs, cb_w);
            store(cb_c, 1);
        }
        head_core();
    } else {
        for (uint32_t s = 0; s < SLOTS; s++) {
            const bool conv = s * NCOL + c - NHEAD < CONV;
            column(cb_xs, cb_w);
            if (conv) {                                        // register 1 = p tap_3 + sum of hist_k tap_k
                cb_wait_front(cb_H, 3);
                cb_wait_front(cb_T, 4);
                reconfig_data_format_srca(cb_T);
                load(cb_T, 3, 2);
                mul_binary_tile_init();
                mul(0, 2, 1);
                for (uint32_t k = 0; k < 3; k++) {
                    load(cb_H, k, 2);
                    load(cb_T, k, 3);
                    mul_binary_tile_init();
                    mul(2, 3, 2);
                    add_binary_tile_init();
                    add(1, 2, 1);
                }
                silu_tile_init();
                MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, 2), 1, UP));
                cb_pop_front(cb_H, 3);
                cb_pop_front(cb_T, 4);
                tile_regs_commit();
                cb_reserve_back(cb_c, 1);
                cb_reserve_back(cb_p, 1);
                tile_regs_wait();
                pack_tile(1, cb_c, 0);
                pack_tile(0, cb_p, 0);
                tile_regs_release();
                cb_push_back(cb_c, 1);
                cb_push_back(cb_p, 1);
            } else {
                store(cb_c, 1);
            }
            STAMP(1 + s);
        }
    }
    cb_wait_front(cb_ys, KT);
    STAMP(8);
    column(cb_ys, cb_wo);
    store(cb_o, 1);
    STAMP(9);
}
