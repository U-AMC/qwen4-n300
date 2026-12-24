// Helpers of the compute kernels for few rows (gdns, attn_in, attn_out). Include after the program's common.hpp (KT, CH).
#pragma once
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "api/compute/reconfig_data_format.h"

constexpr auto UP = VectorMode::R;                             // rows 0..3 only
inline void mul(uint32_t a, uint32_t b, uint32_t o) { mul_binary_tile<DST_ACCUM_MODE, 2>(a, b, o, UP); }
inline void add(uint32_t a, uint32_t b, uint32_t o) { add_binary_tile<DstRoundingMode::Default, DST_ACCUM_MODE, 2>(a, b, o, UP); }
inline void load(uint32_t cb, uint32_t i, uint32_t d) {        // exact: these buffers go straight into the registers
    copy_init(cb);
    copy_tile(cb, i, d);
}
inline void mm_begin(uint32_t a, uint32_t b, uint32_t transpose = 0) {     // a @ b: b is read through SrcA
    reconfig_full_operand(b, a);
    matmul_init(a, b, transpose);
}
inline void store(uint32_t cb, uint32_t n, uint32_t first = 0) {
    tile_regs_commit();
    cb_reserve_back(cb, n);
    tile_regs_wait();
    for (uint32_t i = 0; i < n; i++) pack_tile(first + i, cb, i);
    tile_regs_release();
    cb_push_back(cb, n);
}
inline void column(uint32_t x, uint32_t w) {                   // register 0 = all KT tiles of x @ the next weight column of w
    mm_begin(x, w);
    tile_regs_acquire();
    for (uint32_t k = 0; k < KT; k += CH) {
        cb_wait_front(w, CH);
        for (uint32_t t = 0; t < CH; t++) matmul_tiles(x, w, k + t, t, 0);
        cb_pop_front(w, CH);
    }
}
