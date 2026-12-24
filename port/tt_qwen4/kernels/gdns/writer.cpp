// Recurrent layer, writer: everything between the cores, and the results. Common args: mcast corners (x0 y0 x1 y1), COORD (x y), the 16 head cores (x y),
// then addresses: hist, S, y, the constants of the heads (dt x 16, a x 16).
#include "common.hpp"
#include "../step_dm.hpp"
#include "../packed.hpp"
#ifdef STAMPS
#define STAMP(i) stamp_at(get_write_ptr(cb_s), 1, i)
#else
#define STAMP(i)
#endif

inline uint64_t head(uint32_t h, uint32_t a) { return get_noc_addr(arg(6 + 2 * h), arg(7 + 2 * h), a); }
inline void row_to(uint32_t src, uint32_t h, uint32_t cb, uint32_t tile, uint32_t row, uint32_t s) {      // row 0 of a tile -> a row of a tile of head h
    for (uint32_t f = 0; f < 2; f++) noc_async_write(src + f * 1024, head(h, get_write_ptr(cb) + tile * F + f * 1024 + row * 64), 64);
    noc_async_write_barrier();
    noc_semaphore_inc(head(h, get_semaphore(s)), 1);
}
inline void arrived(uint32_t s, uint32_t n, uint32_t cb) {     // the 4 tiles of cb are filled by n messages
    cb_reserve_back(cb, 4);
    noc_semaphore_wait_min(sem(s), n);
    cb_push_back(cb, 4);
}
union Num { uint32_t u; float f; };
inline float num(uint32_t cb, uint32_t tile, uint32_t i) { return Num{.u = reinterpret_cast<words>(get_read_ptr(cb) + tile * F)[i]}.f; }
inline uint32_t cut(float x) { return (Num{.f = x}.u + 0x1000u) & ~0x1fffu; }                  // rounded to the 10 bits that a matmul reads

void kernel_main() {
    STAMP(0);
    constexpr auto h_a = TensorAccessorArgs<0>();
    constexpr auto s_a = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();
    constexpr auto y_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto k_a = TensorAccessorArgs<y_a.next_compile_time_args_offset()>();
    const float LOSS = Num{.u = get_compile_time_arg_val(k_a.next_compile_time_args_offset())}.f;       // what cutting a factor to 10 bits loses on average
    const uint32_t c = core_index(), ys = get_write_ptr(cb_ys);
    const uint64_t to_coord = get_noc_addr(arg(4), arg(5), 0);
    cb_reserve_back(cb_xs, KT);
    cb_push_back(cb_xs, KT);
    if (c < NHEAD) {
        const uint32_t ab = get_write_ptr(cb_ab), sp = get_write_ptr(cb_s) + 2048;             // sp: 64 B alpha of all heads, 64 B beta, dt, a
        noc_async_read(TensorAccessor(k_a, arg(41), 128).get_noc_addr(0), sp + 128, 128);
        if (c < 2) {
            cb_wait_front(cb_c, 1);
            for (uint32_t h = 0; h < NHEAD; h++) noc_async_write(get_read_ptr(cb_c), head(h, sp + 64 * c), 64);
            noc_async_write_barrier();
            for (uint32_t h = 0; h < NHEAD; h++) noc_semaphore_inc(head(h, get_semaphore(S_AB)), 1);
            cb_pop_front(cb_c, 1);
        }
        noc_async_read_barrier();
        STAMP(1);
        arrived(S_QK, 8, cb_qk);
        STAMP(2);
        cb_reserve_back(cb_ab, 4);
        noc_semaphore_wait_min(sem(S_AB), 2);
        const words v = reinterpret_cast<words>(sp);
        reinterpret_cast<words>(ab)[0] = v[c];
        reinterpret_cast<words>(ab + F)[0] = v[32 + c];
        reinterpret_cast<words>(ab + 2 * F)[0] = v[48 + c];
        reinterpret_cast<words>(ab + 3 * F)[0] = v[16 + c];
        cb_push_back(cb_ab, 4);
        cb_wait_front(cb_pp, 1);
        cb_wait_front(cb_eb, 2);
        {   // tile 0: row 0 = O from rows (qn S, kn S, v); tile 1: row 1 = U, a little larger for what kn^T @ U loses
            const float s = 0.08838834764831845f, p = num(cb_pp, 0, 1) * (1 + 2 * LOSS), e = num(cb_eb, 0, 0) * (1 + 3 * LOSS), b = num(cb_eb, 1, 0), be = b * e, bv = b * (1 + LOSS), sp_ = s * p, u = 1 + 2 * LOSS;
            cb_reserve_back(cb_C, 2);
            const words C = reinterpret_cast<words>(get_write_ptr(cb_C));
            for (uint32_t i = 0; i < 2048; i++) C[i] = 0;
            C[0] = cut(s * e);
            C[1] = cut(-sp_ * be);
            C[2] = cut(sp_ * bv);
            C[1024 + 16 + 1] = cut(-be * u);
            C[1024 + 16 + 2] = cut(bv * u);
            C[7 * 16 + 9] = reinterpret_cast<words>(get_read_ptr(cb_eb))[0];                   // e for the state update: row 7, column 9: meets only zeros
            cb_push_back(cb_C, 2);
        }
        STAMP(3);
        arrived(S_V, 4, cb_v);
        STAMP(4);
        const auto S = TensorAccessor(s_a, arg(39), F);
        for (uint32_t t = 0; t < 16; t += 2) {
            cb_wait_front(cb_So, 2);
            for (uint32_t i = 0; i < 2; i++) noc_async_write(get_read_ptr(cb_So) + i * F, S.get_noc_addr(c * 16 + t + i), F);
            noc_async_writes_flushed();
            cb_pop_front(cb_So, 2);
        }
        STAMP(5);
        arrived(S_Z, 4, cb_z);
        STAMP(6);
        cb_wait_front(cb_y, 4);
        for (uint32_t t = 0; t < 4; t++)                       // bf16: 32 bytes a row and face; tiles of 4 rows
            for (uint32_t f = 0; f < 2; f++) noc_async_write(get_read_ptr(cb_y) + t * 2048 + f * 512, to_coord + ys + (4 * c + t) * 256 + f * 128, 32);
        noc_async_write_barrier();
        noc_semaphore_inc(to_coord + get_semaphore(S_Y), 1);
    } else {
        const auto hist = TensorAccessor(h_a, arg(38), F);
        for (uint32_t s = 0; s < SLOTS; s++) {
            const uint32_t j = s * NCOL + c - NHEAD;
            cb_wait_front(cb_c, 1);
            const uint32_t t = get_read_ptr(cb_c), q = j % 32;
            if (j < 64) {                                      // q (row 0) or k (row 1) of two value heads
                for (uint32_t i = 0; i < 2; i++) row_to(t, q / 4 * 2 + i, cb_qk, q % 4, j / 32, S_QK);
            } else if (j < CONV) {
                row_to(t, (j - 64) / 4, cb_v, j % 4, 2, S_V);
            } else {
                row_to(t, (j - CONV) / 4, cb_z, j % 4, 0, S_Z);
            }
            cb_pop_front(cb_c, 1);
            STAMP(1 + s);
            if (j < CONV) {
                cb_wait_front(cb_p, 1);
                for (uint32_t f = 0; f < 2; f++) noc_async_write(get_read_ptr(cb_p) + f * 1024, hist.get_noc_addr(j, f * 1024 + 2 * 64), 64);
                noc_async_writes_flushed();
                cb_pop_front(cb_p, 1);
            }
        }
        if (c == COORD) {
            noc_semaphore_wait_min(sem(S_Y), NHEAD);
            STAMP(7);
            cast_begin();
            cast(ys, others(ys), KT * 256, true);
            raise_all(S_OUT);
        }
    }
    cb_reserve_back(cb_ys, KT);
    noc_semaphore_wait(sem(S_OUT), 1);
    cb_push_back(cb_ys, KT);
    STAMP(8);
    cb_wait_front(cb_o, 1);
    STAMP(9);
#ifdef STAMPS
    noc_async_write(get_write_ptr(cb_s), TensorAccessor(y_a, arg(40), PK_PAGE).get_noc_addr(c), 1024);
#else
    pk_write(TensorAccessor(y_a, arg(40), PK_PAGE), get_read_ptr(cb_o), c, 1);
#endif
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
