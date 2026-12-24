// Hyper-connection step: what the three kernels share. Defines: PR (rows in use, 1..4), DN (down tiles: 8, or 9 with the inject column), NN (down tiles a
// matmul group), WRITE (there is an increment to add first: YP parts; PACKED: ../packed.hpp).
#pragma once
#include <cstdint>

constexpr uint32_t GX = 8, NT = 64, LRT = 8, COORD = 63;     // core c = output tile column c; cores 0..DN-1 also add up down column c, COORD the norms
constexpr uint32_t cb_R = 0, cb_y = 1, cb_c = 2, cb_k = 3, cb_dn = 4, cb_up = 5, cb_w = 6, cb_inv = 7, cb_gs = 9, cb_ps = 10, cb_coef = 11, cb_t = 12,
    cb_q = 13, cb_R2 = 14, cb_Rn = 15, cb_Rx = 17, cb_g = 18, cb_P = 19, cb_invo = 20, cb_loo = 21, cb_cco = 22, cb_x = 23, cb_xo = 24, cb_s = 25,
    cb_q2 = 26, cb_Rnh = 27, cb_loh = 28, cb_qh = 29, cb_xb = 8, cb_rt = 16, cb_xoh = 30, cb_lg = 31;     // ..h: tiles of 16 rows; Rnh, qh: the memory of Rn, q; tile 2 i = the upper half of tile i
// constant tiles in cb_k: all ones; E_b adds columns b and 16 + b into column 0; rows < PR; M_b picks sum 4 r + b for row r; S_r = ones in row r
constexpr uint32_t K_ONE = 0, K_E = 1, K_M = 6, K_S = 10, K_ALL = 14;

// SHARE: x also goes to all cores in bf16, for the program that comes next. ROUTE (with SHARE): the step also picks the experts for x: logits = x @ router, 256 + the shared expert's gate = 9 tiles of columns, added up like d
// STAMPS (tests/hcs_time.py): the clock at each stage of reader, writer, unpacker and packer, sent out in place of x
#ifdef STAMPS
inline void stamp_at(uint32_t base, uint32_t k, uint32_t i) {
    reinterpret_cast<volatile uint32_t*>(base + 1024)[64 * k + i] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
}
#endif

inline uint32_t core_index() { return get_absolute_logical_y() * GX + get_absolute_logical_x(); }
