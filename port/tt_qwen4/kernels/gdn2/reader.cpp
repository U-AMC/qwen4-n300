// Recurrent layer for two tokens, reader: weights and state from DRAM. Common args: addresses of W, output W, hist, 4 x taps, S slot 0, S slot 1, norm weight, sel.
#include "common.hpp"
#include "../step_dm.hpp"

void kernel_main() {
    constexpr auto w_a = TensorAccessorArgs<0>();
    constexpr auto o_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    constexpr auto h_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();
    constexpr auto t_a = TensorAccessorArgs<h_a.next_compile_time_args_offset()>();            // the same for the 4 tap tensors
    constexpr auto s_a = TensorAccessorArgs<t_a.next_compile_time_args_offset()>();            // the same for both slots
    constexpr auto n_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto e_a = TensorAccessorArgs<n_a.next_compile_time_args_offset()>();
    const uint32_t c = core_index(), tb = get_tile_size(cb_w), sc = get_write_ptr(cb_s) + 1024;
    const auto w = TensorAccessor(w_a, arg(0), tb);
    noc_async_read(TensorAccessor(e_a, arg(10), 32).get_noc_addr(0), sc, 32);
    noc_async_read_barrier();
    const uint32_t sel = reinterpret_cast<words>(sc)[0];
    if (c < NHEAD) {
        const auto S = TensorAccessor(s_a, arg(7 + sel), F);
        const auto nw = TensorAccessor(n_a, arg(9), F);
        cb_reserve_back(cb_S, 16);
        cb_reserve_back(cb_Sx, 16);
        cb_reserve_back(cb_nw, 4);
        for (uint32_t t = 0; t < 16; t++) noc_async_read(S.get_noc_addr(c * 16 + t), get_write_ptr(cb_S) + t * F, F);
        for (uint32_t t = 0; t < 4; t++)
            for (uint32_t f = 0; f < 2; f++)
                for (uint32_t r = 0; r < PR; r++) noc_async_read(nw.get_noc_addr(t, f * 1024), get_write_ptr(cb_nw) + t * F + f * 1024 + r * 64, 64);
        noc_async_read_barrier();
        cb_push_back(cb_S, 16);
        cb_push_back(cb_Sx, 16);
        cb_push_back(cb_nw, 4);
        if (c < 2) stream(w, cb_w, WIN - 2 + c, WIN, tb);
    } else {
        const auto h = TensorAccessor(h_a, arg(2), F);
        for (uint32_t s = 0; s < SLOTS; s++) {
            const uint32_t j = s * NCOL + c - NHEAD;
            if (j < CONV) {                                    // tile k, row r: the input of 3 - k tokens before token r (tile 2, row 1 = token 0: the compute kernel); taps in both rows
                cb_reserve_back(cb_H, 3);
                cb_reserve_back(cb_T, 4);
                const uint32_t H = get_write_ptr(cb_H), T = get_write_ptr(cb_T);
                for (uint32_t f = 0; f < 2; f++) {
                    for (uint32_t k = 0; k < 3; k++) {
                        const uint64_t from = h.get_noc_addr(j, f * 1024 + (sel * SLOT_ROW + k) * 64);
                        noc_async_read(from, H + k * F + f * 1024, 64);
                        if (k) noc_async_read(from, H + (k - 1) * F + f * 1024 + 64, 64);
                    }
                    for (uint32_t k = 0; k < 4; k++)
                        for (uint32_t r = 0; r < PR; r++) noc_async_read(TensorAccessor(t_a, arg(3 + k), F).get_noc_addr(j, f * 1024), T + k * F + f * 1024 + r * 64, 64);
                }
                noc_async_read_barrier();
                for (uint32_t f = 0; f < 2; f++) {             // the old rows of the new histories; the writer adds those of these tokens
                    noc_async_write(H + F + f * 1024, h.get_noc_addr(j, f * 1024), 64);
                    noc_async_write(H + 2 * F + f * 1024, h.get_noc_addr(j, f * 1024 + 64), 64);
                    noc_async_write(H + 2 * F + f * 1024, h.get_noc_addr(j, f * 1024 + SLOT_ROW * 64), 64);
                }
                noc_async_write_barrier();
                cb_push_back(cb_H, 3);
                cb_push_back(cb_T, 4);
            }
            stream(w, cb_w, j, WIN, tb);
        }
    }
    stream(TensorAccessor(o_a, arg(1), get_tile_size(cb_wo)), cb_wo, c, NT, get_tile_size(cb_wo));
}
