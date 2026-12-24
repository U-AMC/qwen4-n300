// The rows in use of a [1,1,32,2048] fp32 result, packed: row r = pages 2 r and 2 r + 1 of 4 KB, tile column c in page 2 r + c / 32 at (c % 32) * 128:
// its 16 + 16 values. For one row 8 KB instead of 256 KB travel between the chips (mesh.cross_chip_gather); hcs/reader.cpp reads the parts of all chips.
#pragma once
#include <cstdint>
constexpr uint32_t PK_PAGE = 4096;
inline uint32_t pk_page(uint32_t r, uint32_t c) { return 2 * r + c / 32; }
inline uint32_t pk_at(uint32_t c, uint32_t f) { return c % 32 * 128 + f * 64; }
template <typename A>
inline void pk_write(const A& y, uint32_t tile, uint32_t c, uint32_t rows) {       // tile: column c, fp32, in this core's memory
    for (uint32_t r = 0; r < rows; r++)
        for (uint32_t f = 0; f < 2; f++) noc_async_write(tile + f * 1024 + r * 64, y.get_noc_addr(pk_page(r, c), pk_at(c, f)), 64);
}
