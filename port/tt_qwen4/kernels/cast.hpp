// Multicasts that cannot hang the chip. Wormhole can lose part of a multicast, and its network then stands still for good, if the multicast asks for its path while
// another one is still on the way there (tt-isa-documentation, WormholeB0/NoC/MemoryMap.md, NOC_CMD_PATH_RESERVE). noc_async_write_multicast sends more than 8 KB as
// several multicasts, each with its own path, and a flag right after the data is one more. Seen once, after some 10,000 passes (2026-12-23). So:
//   - what goes out together is ONE linked transaction: cast(.., true) for all but the last, then cast(.., false) or cast_flag. In between, the core must not start
//     anything else on this NoC. All of it goes through one command buffer, so it leaves in this order.
//   - it starts with cast_begin: everything this core sent before has been acknowledged.
//   - all of them are sent by writer kernels, on NoC 1: on NoC 0 the library's dispatcher multicasts the next program while this one is still running.
#pragma once
#include "api/dataflow/dataflow_api.h"
constexpr uint32_t CAST_TO = 63;                               // the 8 x 8 grid without the sender
inline void cast_begin() { noc_async_write_barrier(); }
template <uint32_t NOC = NOC_INDEX>
inline void cast(uint32_t a, uint64_t to, uint32_t bytes, bool more) {         // to: the multicast address of a
    static_assert(NOC == 1, "multicast from the writer");
    for (; bytes > NOC_MAX_BURST_SIZE; a += NOC_MAX_BURST_SIZE, to += NOC_MAX_BURST_SIZE, bytes -= NOC_MAX_BURST_SIZE)
        noc_async_write_multicast_one_packet(a, to, NOC_MAX_BURST_SIZE, CAST_TO, true);
    noc_async_write_multicast_one_packet(a, to, bytes, CAST_TO, more);
}
inline void cast_flag(uint32_t semaphore, uint64_t to, uint32_t value) {       // ends the transaction. The value is read when it leaves: do not change it before
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(semaphore), value);
    noc_async_write_multicast_one_packet(semaphore, to, 4, CAST_TO, false);
}
