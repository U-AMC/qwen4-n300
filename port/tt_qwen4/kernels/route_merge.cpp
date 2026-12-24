// Routing of a many-row pass on two chips, second step (data movement only): the per-row picks of route_rows.cpp -> this chip's control row,
// the same one route_n300.cpp makes on one core (see there for the split of the experts and who runs the shared expert).
// picks: uint32 row-major [1,1,32,32], row r = 8 x (expert, weight bits), then (256, shared weight bits); 0xFFFFFFFF = none (padding rows).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t CTL_WORDS = 1024, CTL_SLOTS = 2, CTL_ROWS = 258, NE = 256, TOPK = 8, NONE = 0xFFFFFFFFu;

void kernel_main() {
    constexpr uint32_t T = get_compile_time_arg_val(0), PER_CHIP = get_compile_time_arg_val(1);
    constexpr auto p_a = TensorAccessorArgs<2>();
    constexpr auto c_a = TensorAccessorArgs<p_a.next_compile_time_args_offset()>();
    constexpr auto i_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    const auto pa = TensorAccessor(p_a, get_arg_val<uint32_t>(0), 128);
    const auto ca = TensorAccessor(c_a, get_arg_val<uint32_t>(1), CTL_WORDS * 4);
    const auto ia = TensorAccessor(i_a, get_arg_val<uint32_t>(2), 32);
    const uint32_t c_l1 = get_write_ptr(0), p_l1 = c_l1 + CTL_WORDS * 4, i_l1 = p_l1 + T * 128;
    for (uint32_t r = 0; r < T; r++) noc_async_read(pa.get_noc_addr(r), p_l1 + r * 128, 128);
    noc_async_read(ia.get_noc_addr(0), i_l1, 32);
    volatile uint32_t* ctl = reinterpret_cast<volatile uint32_t*>(c_l1);
    for (uint32_t i = 0; i < CTL_ROWS + T * 20; i++) ctl[i] = 0;
    uint16_t entry[NE + 1];
    for (uint32_t e = 0; e <= NE; e++) entry[e] = 0xFFFF;
    noc_async_read_barrier();
    const uint32_t chip = *reinterpret_cast<volatile uint32_t*>(i_l1);
    uint32_t count = 0;
    for (uint32_t r = 0; r < T; r++) {
        volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(p_l1 + r * 128);
        volatile uint32_t* o = ctl + CTL_ROWS + r * 20;
        for (uint32_t i = 0; i < 10; i++) o[2 * i] = NONE;
        if (p[0] == NONE) continue;
        auto put = [&](uint32_t i, uint32_t e, uint32_t slot, uint32_t w) {
            if (entry[e] == 0xFFFF) { entry[e] = count; ctl[CTL_SLOTS + count] = slot; count++; }
            o[2 * i] = entry[e];
            o[2 * i + 1] = w;
        };
        uint32_t mine = 0;
        for (uint32_t k = 0; k < TOPK; k++) {
            const uint32_t e = p[2 * k];
            if (e / PER_CHIP == chip) put(mine++, e, e % PER_CHIP, p[2 * k + 1]);
        }
        if ((NE == PER_CHIP) || 2 * mine < TOPK || (2 * mine == TOPK && chip == 0)) put(TOPK, NE, PER_CHIP, p[2 * TOPK + 1]);
    }
    ctl[0] = count;
    ctl[1] = T;
    while (ctl[1] != T) {}
    noc_async_write(c_l1, ca.get_noc_addr(0), CTL_WORDS * 4);
    noc_async_write_barrier();
}
