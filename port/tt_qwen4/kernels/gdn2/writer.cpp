// Recurrent layer for two tokens, writer: everything between the cores, and the results. Common args: mcast corners (x0 y0 x1 y1), COORD (x y), the 16 head cores (x y),
// then addresses: hist, S slot 0, S slot 1, y, the constants of the heads (dt x 16, a x 16).
#include "common.hpp"
#include "../step_dm.hpp"
#include "../packed.hpp"

inline uint64_t head(uint32_t h, uint32_t a) { return get_noc_addr(arg(6 + 2 * h), arg(7 + 2 * h), a); }
inline void rows_to(uint32_t src, uint32_t h, uint32_t cb, uint32_t tile, uint32_t row, uint32_t step, uint32_t s) {    // rows 0, 1 of a tile -> rows row, row + step of a tile of head h
    for (uint32_t f = 0; f < 2; f++)
        for (uint32_t r = 0; r < PR; r++) noc_async_write(src + f * 1024 + r * 64, head(h, get_write_ptr(cb) + tile * F + f * 1024 + (row + r * step) * 64), 64);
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
template <typename A>
inline void state_out(const A& S, uint32_t c) {
    for (uint32_t t = 0; t < 16; t += 2) {
        cb_wait_front(cb_So, 2);
        for (uint32_t i = 0; i < 2; i++) noc_async_write(get_read_ptr(cb_So) + i * F, S.get_noc_addr(c * 16 + t + i), F);
        noc_async_writes_flushed();
        cb_pop_front(cb_So, 2);
    }
}

void kernel_main() {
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
        const uint32_t ab = get_write_ptr(cb_ab), sp = get_write_ptr(cb_s) + 2048;             // sp: alpha of all heads, token 0 and 1 (2 x 64 B), beta, dt, a
        noc_async_read(TensorAccessor(k_a, arg(42), 128).get_noc_addr(0), sp + 256, 128);
        if (c < 2) {
            cb_wait_front(cb_c, 1);
            for (uint32_t h = 0; h < NHEAD; h++) noc_async_write(get_read_ptr(cb_c), head(h, sp + 128 * c), 128);
            noc_async_write_barrier();
            for (uint32_t h = 0; h < NHEAD; h++) noc_semaphore_inc(head(h, get_semaphore(S_AB)), 1);
            cb_pop_front(cb_c, 1);
        }
        noc_async_read_barrier();
        arrived(S_QK, 8, cb_qk);
        cb_reserve_back(cb_ab, 4);
        noc_semaphore_wait_min(sem(S_AB), 2);
        const words v = reinterpret_cast<words>(sp);
        for (uint32_t r = 0; r < PR; r++) {                    // tiles alpha, dt, a, beta: column 0, a row a token
            reinterpret_cast<words>(ab)[16 * r] = v[16 * r + c];
            reinterpret_cast<words>(ab + F)[16 * r] = v[64 + c];
            reinterpret_cast<words>(ab + 2 * F)[16 * r] = v[80 + c];
            reinterpret_cast<words>(ab + 3 * F)[16 * r] = v[32 + 16 * r + c];
        }
        (void)reinterpret_cast<words>(ab + 3 * F)[16];
        cb_push_back(cb_ab, 4);
        cb_wait_front(cb_pp, 1);
        cb_wait_front(cb_eb, 2);
        {   // rows of C: tile 0: O0, O1; tile 1: row 1 = U0; tile 2: row 1 = e1 U0, row 3 = U1. Columns: A0..A3, v0, v1. A is the product of 2 cut factors and cut itself, v is only cut
            const float s = 0.08838834764831845f, a = 1 + 3 * LOSS, w = 1 + LOSS, u = 1 + 2 * LOSS, e0 = num(cb_eb, 0, 0), e1 = num(cb_eb, 0, 16), b0 = num(cb_eb, 1, 0), b1 = num(cb_eb, 1, 16);
            const float P01 = num(cb_pp, 0, 1) * u, P21 = num(cb_pp, 0, 2 * 16 + 1) * u, P31 = num(cb_pp, 0, 3 * 16 + 1) * u, P23 = num(cb_pp, 0, 2 * 16 + 3) * u, ee = e0 * e1;
            const float U0a = -b0 * e0 * a, U0v = b0 * w, g = -b1 * e1 * P31, U1a1 = g * U0a, U1v0 = g * U0v, U1a3 = -b1 * ee * a, U1v1 = b1 * w, q = e1 * P21, sq = s * P23, s0 = s * P01, eu = e1 * u;
            cb_reserve_back(cb_C, 3);
            const words C = reinterpret_cast<words>(get_write_ptr(cb_C));
            for (uint32_t i = 0; i < 3 * 1024; i++) C[i] = 0;
            C[0] = cut(s * e0 * a);
            C[1] = cut(s0 * U0a);
            C[4] = cut(s0 * U0v);
            C[16 + 1] = cut(s * q * U0a + sq * U1a1);
            C[16 + 2] = cut(s * ee * a);
            C[16 + 3] = cut(sq * U1a3);
            C[16 + 4] = cut(s * q * U0v + sq * U1v0);
            C[16 + 5] = cut(sq * U1v1);
            const words C1 = C + 1024, C2 = C + 2048;
            C1[16 + 1] = cut(U0a * u);
            C1[16 + 4] = cut(U0v * u);
            C2[16 + 1] = cut(U0a * eu);
            C2[16 + 4] = cut(U0v * eu);
            C2[3 * 16 + 1] = cut(U1a1 * u);
            C2[3 * 16 + 3] = cut(U1a3 * u);
            C2[3 * 16 + 4] = cut(U1v0 * u);
            C2[3 * 16 + 5] = cut(U1v1 * u);
            C1[E_AT] = Num{.f = e0}.u;
            C2[E_AT] = Num{.f = ee}.u;
            (void)C2[E_AT];
            cb_push_back(cb_C, 3);
        }
        arrived(S_V, 4, cb_v);
        state_out(TensorAccessor(s_a, arg(39), F), c);
        arrived(S_Z, 4, cb_z);
        cb_wait_front(cb_y, 4);
        for (uint32_t t = 0; t < 4; t++)                       // bf16: 32 bytes a row and face; tiles of 4 rows
            for (uint32_t f = 0; f < 2; f++) noc_async_write(get_read_ptr(cb_y) + t * 2048 + f * 512, to_coord + ys + (4 * c + t) * 256 + f * 128, 32 * PR);
        noc_async_write_barrier();
        noc_semaphore_inc(to_coord + get_semaphore(S_Y), 1);
        state_out(TensorAccessor(s_a, arg(40), F), c);
    } else {
        const auto hist = TensorAccessor(h_a, arg(38), F);
        for (uint32_t s = 0; s < SLOTS; s++) {
            const uint32_t j = s * NCOL + c - NHEAD;
            cb_wait_front(cb_c, 1);
            const uint32_t t = get_read_ptr(cb_c), q = j % 32;
            if (j < 64) {                                      // q (rows 0, 2) or k (rows 1, 3) of two value heads
                for (uint32_t i = 0; i < 2; i++) rows_to(t, q / 4 * 2 + i, cb_qk, q % 4, j / 32, 2, S_QK);
            } else if (j < CONV) {
                rows_to(t, (j - 64) / 4, cb_v, j % 4, 4, 1, S_V);
            } else {
                rows_to(t, (j - CONV) / 4, cb_z, j % 4, 0, 1, S_Z);
            }
            cb_pop_front(cb_c, 1);
            if (j < CONV) {
                cb_wait_front(cb_p, 1);
                const uint32_t p = get_read_ptr(cb_p);
                for (uint32_t f = 0; f < 2; f++) {
                    noc_async_write(p + f * 1024, hist.get_noc_addr(j, f * 1024 + 2 * 64), 64);
                    noc_async_write(p + f * 1024, hist.get_noc_addr(j, f * 1024 + (SLOT_ROW + 1) * 64), 128);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_p, 1);
            }
        }
        if (c == COORD) {
            noc_semaphore_wait_min(sem(S_Y), NHEAD);
            cast_begin();
            cast(ys, others(ys), KT * 256, true);
            raise_all(S_OUT);
        }
    }
    cb_reserve_back(cb_ys, KT);
    noc_semaphore_wait(sem(S_OUT), 1);
    cb_push_back(cb_ys, KT);
    cb_wait_front(cb_o, 1);
    pk_write(TensorAccessor(y_a, arg(41), PK_PAGE), get_read_ptr(cb_o), c, PR);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
