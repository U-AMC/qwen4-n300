// Provokes the multicast fault of Wormhole's network (port/tt_qwen4/kernels/cast.hpp): core 63 multicasts ROUNDS times 128 KB and a flag, one after the other, while all other
// cores write to one another on the same network. SAFE: with cast.hpp; else as the kernels did it before. Common args: corners, COORD, then xy of all cores.
#include "../../port/tt_qwen4/kernels/step_api.hpp"
constexpr uint32_t NT = 64, KT = 64, CH = 8;                  // step_dm.hpp needs them
#include "../../port/tt_qwen4/kernels/step_dm.hpp"
constexpr uint32_t COORD = 63, BYTES = 131072, LOAD = 4096;
void kernel_main() {
    const uint32_t c = get_absolute_logical_y() * 8 + get_absolute_logical_x(), a = get_write_ptr(0), src = get_write_ptr(1), dst = src + 16384;
    const words flag = sem(0);
    if (c == COORD) {
        for (uint32_t i = 1; i <= ROUNDS; i++) {
#ifdef SAFE
            cast_begin();
            cast(a, others(a), BYTES, true);
            cast_flag(get_semaphore(0), others(get_semaphore(0)), i);
#else
            noc_async_write_multicast(a, others(a), BYTES, NT - 1);
            noc_async_writes_flushed();
            noc_semaphore_set(flag, i);
            noc_semaphore_set_multicast(get_semaphore(0), others(get_semaphore(0)), NT - 1);
            noc_async_writes_flushed();
#endif
        }
    } else {
        uint32_t x = 12345 + 7919 * c;
        for (uint32_t n = 0; *flag < ROUNDS; n++) {
            x = x * 1664525 + 1013904223;
            const uint32_t t = (x >> 16) % NT;
            if (t != c) noc_async_write(src, get_noc_addr(arg(6 + 2 * t), arg(7 + 2 * t), dst), LOAD);
            if (n % 8 == 7) noc_async_write_barrier();
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
