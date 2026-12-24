// Block scores of the sparse attention: per tile column of 32 blocks, sum over the 4 indexer heads of ReLU(q_h @ block key^T), all of it in the
// fp32 dest registers. The common factor 1 / sqrt(128) is left out: only the order matters.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/cb_api.h"

void kernel_main() {
    constexpr uint32_t NI = 4, KT = 4;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);     // a matmul reads in1 through SrcA
    cb_wait_front(2, 1);
    cb_wait_front(0, NI * KT);
    const uint32_t n = read_tile_value(2, 0, 0);
    for (uint32_t i = 0; i < n; i++) {
        cb_wait_front(1, KT);
        cb_reserve_back(16, 1);
        matmul_init(0, 1, 1);                              // keys transposed
        tile_regs_acquire();
        for (uint32_t h = 0; h < NI; h++)
            for (uint32_t k = 0; k < KT; k++) matmul_tiles(0, 1, h * KT + k, k, h);
        relu_tile_init();
        for (uint32_t h = 0; h < NI; h++) relu_tile(h);
        add_binary_tile_init();
        for (uint32_t h = 1; h < NI; h++) add_binary_tile(0, h, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
        cb_pop_front(1, KT);
        cb_push_back(16, 1);
    }
}
