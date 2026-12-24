// Attention input, compute (common.hpp).
#include "common.hpp"
#include "../step_compute.hpp"

template <int R> inline void mulr(uint32_t a, uint32_t b, uint32_t o) { mul_binary_tile<DST_ACCUM_MODE, R / 2>(a, b, o, UP); }     // rows 0..R-1
template <int R> inline void addr(uint32_t a, uint32_t b, uint32_t o) { add_binary_tile<DstRoundingMode::Default, DST_ACCUM_MODE, R / 2>(a, b, o, UP); }

// rows of n tiles: x / sqrt(mean(x^2) + eps) * w, then rotary on the first two tiles: t0 cos - t1 sin, t1 cos + t0 sin -> out
template <int R>
inline void norm_rope(uint32_t in, uint32_t n, uint32_t out) {
    const uint32_t pre = n == 8 ? get_compile_time_arg_val(0) : get_compile_time_arg_val(1);
    cb_wait_front(in, n);
    for (uint32_t i = 0; i < n; i += 4) {
        reconfig_full_operand(in, in);
        copy_init(in);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; k++) copy_tile(in, i + k, k);
        mul_binary_tile_init();
        for (uint32_t k = 0; k < 4; k++) mulr<R>(k, k, k);
        store(cb_sq, 4);
    }
    cb_wait_front(cb_sq, n);
    mm_begin(cb_sq, cb_one);
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; i++) matmul_tiles(cb_sq, cb_one, i, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, pre);
    add_unary_tile(0, get_compile_time_arg_val(2));
    rsqrt_tile_init();
    rsqrt_tile(0);
    store(cb_inv, 1);
    cb_wait_front(cb_inv, 1);
    cb_wait_front(cb_nw, n);
    cb_wait_front(cb_ro, 4);
    pack_reconfig_data_format(out);
    reconfig_full_operand(in, in);
    cb_reserve_back(out, n);
    for (uint32_t i = 0; i < n; i += 2) {
        tile_regs_acquire();
        load(in, i, 0);
        copy_tile(in, i + 1, 1);
        load(cb_inv, 0, 2);
        mul_binary_tile_init();
        mulr<R>(0, 2, 0);
        mulr<R>(1, 2, 1);
        load(cb_nw, i, 2);
        copy_tile(cb_nw, i + 1, 3);
        mul_binary_tile_init();
        mulr<R>(0, 2, 0);
        mulr<R>(1, 3, 1);
        uint32_t first = 0;
        if (i == 0) {
            load(cb_ro, 0, 2);
            copy_tile(cb_ro, 2, 3);
            mul_binary_tile_init();
            mulr<R>(0, 2, 2);
            mulr<R>(1, 3, 3);
            sub_binary_tile_init();
            sub_binary_tile(2, 3, 2);                          // t0 cos0 - t1 sin0
            load(cb_ro, 3, 3);
            mul_binary_tile_init();
            mulr<R>(0, 3, 0);
            load(cb_ro, 1, 3);
            mul_binary_tile_init();
            mulr<R>(1, 3, 1);
            add_binary_tile_init();
            addr<R>(0, 1, 3);                                     // t1 cos1 + t0 sin1
            first = 2;
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(first, out, i);
        pack_tile(first + 1, out, i + 1);
        tile_regs_release();
    }
    cb_push_back(out, n);
}
inline void to_bf16(uint32_t in, uint32_t n, uint32_t out) {
    cb_wait_front(in, n);
    pack_reconfig_data_format(out);
    reconfig_full_operand(in, in);
    copy_init(in);
    for (uint32_t i = 0; i < n; i += 4) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; k++) copy_tile(in, i + k, k);
        store(out, 4);
    }
}

void kernel_main() {
    const uint32_t c = core_index();
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_xs, cb_w, cb_c);
    if (c >= NN) {
        cb_wait_front(cb_xs, KT);
        for (uint32_t u = c - NN; u < ITEMS; u += NCOL) {
            column(cb_xs, cb_w);
            store(cb_c, 1);
        }
    }
#ifdef DRAFT
    else if (c > 2) return;
#endif
    else if (c == 2) {
        to_bf16(cb_in, 8, cb_o);
    } else if (c < 4) {
        if (c == 0) norm_rope<16>(cb_in, 8, cb_o);
        else norm_rope<8>(cb_in, width(c), c == 3 ? cb_oq : cb_o);
    } else {
        to_bf16(cb_in, 4, cb_raw);
        cb_wait_front(cb_ring, 4);
        cb_wait_front(cb_pool, 1);
        pack_reconfig_data_format(cb_mean);
        mm_begin(cb_pool, cb_ring);
        tile_regs_acquire();
        for (uint32_t t = 0; t < 4; t++) matmul_tiles(cb_pool, cb_ring, 0, t, t);
        store(cb_mean, 4);
        norm_rope<8>(cb_mean, 4, cb_o);
    }
}
