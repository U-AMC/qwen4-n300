// Hyper-connection step, compute, for tile column c of the 2,048 channels and all 4 branches:
//   WRITE:  R_b = (R_b + y * 2 sigmoid(c_b)) for rows < PR       (exact fp32 on the SFPU)
//   inv_b = 1 / sqrt(mean(R_b^2) + eps)                         (each core sums its 32 channels, COORD adds the 64 parts)
//   Rn_b = R_b inv_b;  d = sum_b Rn_b @ down_b                  (each core its 32 channels; core n < DN adds the 64 parts of down column n)
//   lo = silu(d[0..255]), inject logits = d[256..287]
//   x = sum_b sigmoid(lo @ up_b) * Rn_b * w_b
// down holds the norm weight w already. Between the cores only the PR rows in use travel (writer.cpp).
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "common.hpp"

#ifdef STAMPS
#define STAMP(i) do { UNPACK((stamp_at(get_local_cb_interface(cb_s).fifo_rd_ptr << 4, 2, i))); PACK((stamp_at(get_local_cb_interface(cb_s).fifo_wr_ptr << 4, 3, i))); } while (0)
#else
#define STAMP(i)
#endif

// The registers hold 4 tiles, so the branches go through together, or two at a time: each round of load, compute and store has a fixed cost.
constexpr auto UP = VectorMode::R;                             // element-wise math on rows 0..3 only (2 steps in each of the two upper faces);
inline void mul(uint32_t a, uint32_t b, uint32_t o) { mul_binary_tile<DST_ACCUM_MODE, 2>(a, b, o, UP); }      // the rows below are zeros, or not used
inline void add(uint32_t a, uint32_t b, uint32_t o) { add_binary_tile<DstRoundingMode::Default, DST_ACCUM_MODE, 2>(a, b, o, UP); }
inline void sigmoid(uint32_t n) {
    sigmoid_tile_init();
    for (uint32_t i = 0; i < n; i++) sigmoid_tile<UP, false, DST_ACCUM_MODE, 2>(i);
}
#ifdef SKIP_MATH
#define matmul_tiles(...)
#endif

inline void mm_begin(uint32_t a, uint32_t b, uint32_t transpose = 0) {     // a @ b: b is read through SrcA
    reconfig_full_operand(b, a);
    matmul_init(a, b, transpose);
}
inline void store(uint32_t cb, uint32_t n) {                   // registers 0..n-1 -> the next n tiles of cb
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < n; i++) pack_tile(i, cb, i);
    tile_regs_release();
    cb_push_back(cb, n);
}

void kernel_main() {
    constexpr uint32_t TWO_BITS = get_compile_time_arg_val(0), INVH_BITS = get_compile_time_arg_val(1), EPS_BITS = get_compile_time_arg_val(2);
    STAMP(0);
    const uint32_t c = core_index();
    const bool coord = c == COORD, sums = c < DN;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_k, cb_k, cb_g);
    STAMP(1);
    cb_wait_front(cb_k, K_ALL);
    STAMP(2);
#ifdef WRITE
    cb_wait_front(cb_c, 1);
    cb_reserve_back(cb_coef, 4);
    mm_begin(cb_c, cb_k);
    tile_regs_acquire();
    for (uint32_t b = 0; b < 4; b++) matmul_tiles(cb_c, cb_k, 0, K_E + b, b);
    sigmoid(4);
    binop_with_scalar_tile_init();
    for (uint32_t b = 0; b < 4; b++) mul_unary_tile(b, TWO_BITS, UP);
    store(cb_coef, 4);
    STAMP(3);
    cb_wait_front(cb_coef, 4);
    cb_wait_front(cb_y, YP);                                   // rows >= PR are zero (reader)
    cb_reserve_back(cb_t, 4);
    reconfig_full_operand(cb_y, cb_coef);
    mul_bcast_cols_init(cb_y, cb_coef);
    tile_regs_acquire();
    for (uint32_t p = 0; p < YP; p++)                          // the FPU adds the product to the register: this sums the chips' parts of y
        for (uint32_t b = 0; b < 4; b++) mul_tiles_bcast_cols(cb_y, cb_coef, p, b, b);
    store(cb_t, 4);
    STAMP(4);
    cb_wait_front(cb_t, 4);
#endif
    cb_wait_front(cb_R, 4);
    cb_reserve_back(cb_R2, 4);                                 // the memory of cb_R: the residual is updated in place
    cb_reserve_back(cb_qh, 8);
    reconfig_data_format_srca(cb_R);                           // from here to the row sums all is fp32, straight into the registers
    for (uint32_t b = 0; b < 4; b += 2) {
        copy_init(cb_R);
        tile_regs_acquire();
        copy_tile(cb_R, b, 0);
        copy_tile(cb_R, b + 1, 2);
#ifdef WRITE
        copy_tile(cb_t, b, 1);
        copy_tile(cb_t, b + 1, 3);
        add_binary_tile_init();
        add(0, 1, 0);
        add(2, 3, 2);
#endif
        mul_binary_tile_init();
        mul(0, 0, 1);
        mul(2, 2, 3);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 2; i++) {
            pack_tile(2 * i, cb_R2, b + i);
            pack_tile(2 * i + 1, cb_q, b + i);
        }
        tile_regs_release();
    }
    cb_push_back(cb_R2, 4);
    cb_push_back(cb_qh, 8);
    STAMP(5);
    cb_wait_front(cb_qh, 8);
    cb_reserve_back(cb_g, 4);
    mm_begin(cb_qh, cb_k);
    tile_regs_acquire();
    for (uint32_t b = 0; b < 4; b++) matmul_tiles(cb_qh, cb_k, 2 * b, K_ONE, b);         // row sums of the squares
    store(cb_g, 4);
    STAMP(6);
    if (coord) {                                               // cb_gs: row c % 32 of tile c / 32 = core c's sums, column 4 r + b
        cb_wait_front(cb_gs, 2);
        cb_reserve_back(cb_q2, 1);
        mm_begin(cb_k, cb_gs);
        tile_regs_acquire();
        matmul_tiles(cb_k, cb_gs, K_ONE, 0, 0);
        matmul_tiles(cb_k, cb_gs, K_ONE, 1, 0);
        store(cb_q2, 1);
        cb_wait_front(cb_q2, 1);
        cb_reserve_back(cb_invo, 4);
        mm_begin(cb_k, cb_q2, 1);
        tile_regs_acquire();
        for (uint32_t b = 0; b < 4; b++) matmul_tiles(cb_k, cb_q2, K_M + b, 0, b);
        binop_with_scalar_tile_init();
        for (uint32_t b = 0; b < 4; b++) {
            mul_unary_tile(b, INVH_BITS, UP);
            add_unary_tile(b, EPS_BITS, UP);
        }
        rsqrt_tile_init();
        for (uint32_t b = 0; b < 4; b++) rsqrt_tile(b, UP);
        store(cb_invo, 4);
    }
    STAMP(7);
    cb_wait_front(cb_R2, 4);
    cb_wait_front(cb_inv, 4);
    STAMP(8);
    cb_wait_front(cb_w, 4);
    cb_reserve_back(cb_Rnh, 8);
    cb_reserve_back(cb_Rx, 4);
    reconfig_data_format_srca(cb_R2);
    for (uint32_t b = 0; b < 4; b += 2) {                      // Rn_b = R_b / rms, and Rn_b * w_b
        copy_init(cb_R2);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 2; i++) {
            copy_tile(cb_R2, b + i, 2 * i);
            copy_tile(cb_inv, b + i, 2 * i + 1);
        }
        mul_binary_tile_init();
        mul(0, 1, 0);
        mul(2, 3, 2);
        copy_init(cb_w);
        for (uint32_t i = 0; i < 2; i++) copy_tile(cb_w, b + i, 2 * i + 1);
        mul_binary_tile_init();
        mul(0, 1, 1);
        mul(2, 3, 3);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 2; i++) {
            pack_tile(2 * i, cb_Rn, b + i);
            pack_tile(2 * i + 1, cb_Rx, b + i);
        }
        tile_regs_release();
    }
    cb_push_back(cb_Rnh, 8);
    cb_push_back(cb_Rx, 4);
    STAMP(9);
    cb_wait_front(cb_Rnh, 8);
    mm_begin(cb_Rnh, cb_dn);
    for (uint32_t g = 0; g < DN / NN; g++) {
        cb_wait_front(cb_dn, 4 * NN);
        cb_reserve_back(cb_P, NN);
        tile_regs_acquire();
        for (uint32_t b = 0; b < 4; b++)
            for (uint32_t q = 0; q < NN; q++) matmul_tiles(cb_Rnh, cb_dn, 2 * b, b * NN + q, q);
        store(cb_P, NN);
        cb_pop_front(cb_dn, 4 * NN);
    }
    STAMP(10);
    if (sums) {                                                // cb_ps tile 2 r + c / 32, row c % 32 = core c's part of row r
        const uint32_t o = c < LRT ? cb_loo : cb_cco;
        cb_wait_front(cb_ps, 2 * PR);
        cb_reserve_back(o, 1);
        pack_reconfig_data_format(o);
        mm_begin(cb_k, cb_ps);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 2 * PR; i++) matmul_tiles(cb_k, cb_ps, K_S + i / 2, i, 0);
        if (c < LRT) {
            silu_tile_init();
            silu_tile(0);
        }
        store(o, 1);
        cb_pop_front(cb_ps, 2 * PR);
        pack_reconfig_data_format(cb_x);
    }
    STAMP(11);
    cb_wait_front(cb_loh, LRT);
    STAMP(12);
    cb_wait_front(cb_Rx, 4);
    for (uint32_t b = 0; b < 4; b += 2) {                      // x += sigmoid(lo @ up_b) * Rn_b * w_b
        const uint32_t o = b ? cb_xo : cb_x;
        cb_wait_front(cb_up, 2 * LRT);
        cb_reserve_back(o, 1);
        mm_begin(cb_loh, cb_up);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 2; i++)
            for (uint32_t t = 0; t < LRT; t++) matmul_tiles(cb_loh, cb_up, t, i * LRT + t, i);
        sigmoid(2);
        reconfig_data_format_srca(cb_Rx);
        copy_init(cb_Rx);
        copy_tile(cb_Rx, b, 2);
        copy_tile(cb_Rx, b + 1, 3);
        mul_binary_tile_init();
        mul(0, 2, 0);
        mul(1, 3, 1);
        if (b) {
            cb_wait_front(cb_x, 1);
            copy_init(cb_x);
            copy_tile(cb_x, 0, 2);
        }
        add_binary_tile_init();
        add(0, 1, 0);
        if (b) add(0, 2, 0);
#ifdef SHARE
        if (b) {                                               // the last one: x in fp32, and in bf16 for the next program
            cb_reserve_back(cb_xoh, 2);
            cb_reserve_back(cb_xb, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_xo, 0);
            pack_reconfig_data_format(cb_xb);
            pack_tile(0, cb_xb, 0);
            tile_regs_release();
            cb_push_back(cb_xo, 1);
            cb_push_back(cb_xoh, 2);
            cb_push_back(cb_xb, 1);
            pack_reconfig_data_format(cb_P);
        } else
#endif
        store(o, 1);
        cb_pop_front(cb_up, 2 * LRT);
        STAMP(13 + b / 2);
    }
#ifdef ROUTE
    cb_wait_front(cb_xoh, 2);
    cb_wait_front(cb_rt, DN);
    mm_begin(cb_xoh, cb_rt);
    for (uint32_t g = 0; g < DN / NN; g++) {
        cb_reserve_back(cb_P, NN);
        tile_regs_acquire();
        for (uint32_t q = 0; q < NN; q++) matmul_tiles(cb_xoh, cb_rt, 0, g * NN + q, q);
        store(cb_P, NN);
    }
    if (sums) {
        cb_wait_front(cb_ps, 2 * PR);
        cb_reserve_back(cb_lg, 1);
        mm_begin(cb_k, cb_ps);
        tile_regs_acquire();
        for (uint32_t i = 0; i < 2 * PR; i++) matmul_tiles(cb_k, cb_ps, K_S + i / 2, i, 0);
        store(cb_lg, 1);
    }
#endif
}
