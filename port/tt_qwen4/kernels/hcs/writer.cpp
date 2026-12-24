// Hyper-connection step, writer: takes the partial sums to the cores that add them up, and the results to all cores.
// 1. the PR x 4 sums of squares of this core (64 bytes) -> COORD, which sends the PR x 4 values of 1 / rms (64 bytes) to all cores
// 2. the PR rows of its DN partial down columns -> cores 0..DN-1; what they add up -> COORD, which sends lo and the inject logits to all cores
// 3. x. Only COORD multicasts: multicasts of several cores wait for one another. The residual, the constants and the inject logits are buffers
// with a part on every core (khc.HcStep), so they need no reads here. Common args: mcast corners (x0 y0 x1 y1), COORD (x y), cores 0..8 (x y),
// addresses of x and of the inject logits; SHARE: of the buffer for the next program (xs: x in bf16, tiles of 4 rows, 16 KB; ctl: route.hpp) and of the
// chip's number.
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"
#include "common.hpp"
#include "../cast.hpp"
#ifdef ROUTE
#include "route.hpp"
#endif

#ifdef STAMPS
#define STAMP(i) stamp_at(get_write_ptr(cb_s), 1, i)
#else
#define STAMP(i)
#endif

constexpr uint32_t F = 4096, S_G = 0, S_INV = 1, S_P = 2, S_D = 3, S_LO = 4, S_P2 = 5, S_X = 6, S_L = 7, LO_B = LRT * 1024, XS_B = NT * 256, CTL_B = 1024;       // tile bytes; semaphores; bytes of lo
typedef volatile tt_l1_ptr uint32_t* words;
inline uint32_t arg(uint32_t i) { return get_common_arg_val<uint32_t>(i); }
inline words sem(uint32_t i) { return reinterpret_cast<words>(get_semaphore(i)); }

#ifdef SKIP_WAIT
#define noc_semaphore_wait(...)
#endif

// the same address on the other 63 cores
inline uint64_t others(uint32_t a) {
    return noc_index == 0 ? get_noc_multicast_addr(arg(0), arg(1), arg(2), arg(3), a) : get_noc_multicast_addr(arg(2), arg(3), arg(0), arg(1), a);
}
inline void raise_all(uint32_t i) {                            // the end of a transaction (../cast.hpp); arrives after the data
    cast_flag(get_semaphore(i), others(get_semaphore(i)), 1);
}
inline void inv_rows(uint32_t inv, words v, uint32_t r0, uint32_t r1) {   // tile b, row r: v[4 r + b] in all 32 columns (v = 0: zeros)
    for (uint32_t b = 0; b < 4; b++)
        for (uint32_t f = 0; f < 2; f++) {
            words t = reinterpret_cast<words>(inv + b * F + f * 1024);
            for (uint32_t r = r0; r < r1; r++) {
                const uint32_t x = v ? v[4 * r + b] : 0;
                for (uint32_t i = 0; i < 16; i++) t[16 * r + i] = x;
            }
        }
}

inline void send_parts(uint32_t ps, uint32_t half, uint32_t row, uint32_t s) {      // rows of the DN partial column tiles -> row c of the stacks
    for (uint32_t n = 0; n < DN; n++) {
        cb_wait_front(cb_P, n + 1);
        for (uint32_t r = 0; r < PR; r++)
            for (uint32_t f = 0; f < 2; f++)
                noc_async_write(get_read_ptr(cb_P) + n * F + f * 1024 + r * 64, get_noc_addr(arg(6 + 2 * n), arg(7 + 2 * n), ps + (2 * r + half) * F + row + f * 1024), 64);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_P, DN);
    for (uint32_t n = 0; n < DN; n++) noc_semaphore_inc(get_noc_addr(arg(6 + 2 * n), arg(7 + 2 * n), get_semaphore(s)), 1);
}

void kernel_main() {
    STAMP(0);
    constexpr auto x_a = TensorAccessorArgs<0>();
    const uint32_t c = core_index(), half = c / 32, row = (c % 32) / 16 * 2048 + c % 16 * 64;      // where row c % 32 of a tile starts
    const uint32_t s = get_write_ptr(cb_s), gs = get_write_ptr(cb_gs), inv = get_write_ptr(cb_inv), ps = get_write_ptr(cb_ps), lo = get_write_ptr(cb_loh);
    const words mine = reinterpret_cast<words>(s), rms = reinterpret_cast<words>(s + 64);
    const uint64_t to_coord = get_noc_addr(arg(4), arg(5), 0);
    cb_reserve_back(cb_inv, 4);
    cb_reserve_back(cb_loh, LRT);
    inv_rows(inv, 0, PR, 4);
    if (c == COORD) cb_reserve_back(cb_gs, 2);                 // gs, lo: buffers nobody else uses, zero where nothing is sent
    if (c < DN) cb_reserve_back(cb_ps, 2 * PR);
    STAMP(1);
    cb_wait_front(cb_g, 4);
    STAMP(2);
    const uint32_t g = get_read_ptr(cb_g);
    for (uint32_t i = 0; i < 16; i++) mine[i] = i < 4 * PR ? reinterpret_cast<words>(g + i % 4 * F)[i / 4 * 16] : 0;
    noc_async_write(s, to_coord + gs + half * F + row, 64);
    noc_async_write_barrier();
    noc_semaphore_inc(to_coord + get_semaphore(S_G), 1);
    if (c == COORD) {
        noc_semaphore_wait(sem(S_G), NT);
        cb_push_back(cb_gs, 2);
        cb_wait_front(cb_invo, 4);
        const uint32_t v = get_read_ptr(cb_invo);
        for (uint32_t i = 0; i < 4 * PR; i++) rms[i] = reinterpret_cast<words>(v + i % 4 * F)[i / 4 * 16];
        cast_begin();
        cast(s + 64, others(s + 64), 64, true);
        raise_all(S_INV);
    }
    STAMP(3);
    noc_semaphore_wait(sem(S_INV), 1);
    inv_rows(inv, rms, 0, PR);
    STAMP(4);
    cb_push_back(cb_inv, 4);
    send_parts(ps, half, row, S_P);
    STAMP(5);
    STAMP(6);
    if (c < DN) {
        noc_semaphore_wait(sem(S_P), NT);
        STAMP(7);
        cb_push_back(cb_ps, 2 * PR);
        if (c < LRT) {
            cb_wait_front(cb_loo, 1);                          // bf16: 32 bytes a row and face
            for (uint32_t r = 0; r < PR; r++)
                for (uint32_t f = 0; f < 2; f++) noc_async_write(get_read_ptr(cb_loo) + f * 512 + r * 32, to_coord + lo + c * 1024 + f * 512 + r * 32, 32);
        } else {
            cb_wait_front(cb_cco, 1);
            for (uint32_t f = 0; f < 2; f++) noc_async_write(get_read_ptr(cb_cco) + f * 1024, to_coord + arg(25) + f * 1024, 64 * PR);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(to_coord + get_semaphore(S_D), 1);
    }
    STAMP(8);
    if (c == COORD) {
        noc_semaphore_wait(sem(S_D), DN);
        cast_begin();
        cast(lo, others(lo), LO_B, true);
        for (uint32_t f = 0; DN > LRT && f < 2; f++) cast(arg(25) + f * 1024, others(arg(25) + f * 1024), 64 * PR, true);
        raise_all(S_LO);
    }
    noc_semaphore_wait(sem(S_LO), 1);
    STAMP(9);
    cb_push_back(cb_loh, LRT);
    cb_wait_front(cb_xo, 1);
    STAMP(10);
#ifdef STAMPS
    noc_async_write(s + 1024, TensorAccessor(x_a, arg(24), F).get_noc_addr(c), 1024);
#else
    noc_async_write(get_read_ptr(cb_xo), TensorAccessor(x_a, arg(24), F).get_noc_addr(c), F);
#endif
#ifdef SHARE
    const uint32_t xs = arg(26);
#ifdef ROUTE
    const uint32_t ctl = xs + XS_B, cand = s + 2048, gate = s + 128;                           // cand, gate: on COORD, what the adders found
    if (c == COORD) noc_async_read(TensorAccessor(TensorAccessorArgs<INFO_ARGS>(), arg(27), 32).get_noc_addr(0), s + 160, 32);
    if (c < DN) cb_reserve_back(cb_ps, 2 * PR);
    send_parts(ps, half, row, S_P2);
#endif
    cb_wait_front(cb_xb, 1);
    for (uint32_t r = 0; r < PR; r++)
        for (uint32_t f = 0; f < 2; f++) noc_async_write(get_read_ptr(cb_xb) + f * 512 + r * 32, to_coord + xs + c * 256 + f * 128 + r * 32, 32);
    noc_async_write_barrier();
    noc_semaphore_inc(to_coord + get_semaphore(S_X), 1);
#ifdef ROUTE
    if (c < DN) {
        noc_semaphore_wait(sem(S_P2), NT);
        cb_push_back(cb_ps, 2 * PR);
        cb_wait_front(cb_lg, 1);
        const words lg = reinterpret_cast<words>(get_read_ptr(cb_lg));
        const uint32_t mineat = s + 192;
        for (uint32_t r = 0; r < PR; r++) {
            if (c < LRT) {
                best8(lg + 16 * r, lg + 256 + 16 * r, 32 * c, reinterpret_cast<volatile Pick*>(mineat + 64 * r));
                noc_async_write(mineat + 64 * r, to_coord + cand + 512 * r + 64 * c, 64);
            } else {
                reinterpret_cast<words>(mineat)[r] = lg[16 * r];
            }
        }
        if (c == LRT) noc_async_write(mineat, to_coord + gate, 16);
        noc_async_write_barrier();
        noc_semaphore_inc(to_coord + get_semaphore(S_L), 1);
    }
#endif
    if (c == COORD) {                                          // the next program starts when all of this has arrived: no flags needed
        noc_semaphore_wait(sem(S_X), NT);
        cast_begin();
        cast(xs, others(xs), XS_B, false);
#ifdef ROUTE
        noc_semaphore_wait(sem(S_L), DN);
        noc_async_read_barrier();
        make_ctl(reinterpret_cast<words>(ctl), PR, reinterpret_cast<volatile Pick*>(cand), reinterpret_cast<words>(gate), reinterpret_cast<words>(s + 160)[0], PER_CHIP);
        cast_begin();
        cast(ctl, others(ctl), CTL_B, false);
#endif
    }
#endif
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
