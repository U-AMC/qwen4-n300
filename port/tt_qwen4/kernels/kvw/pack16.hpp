// The 8-bit K/V cache: packing of 16 values (rows.cpp, attn_in/writer.cpp)
#pragma once
#include <cstdint>

// 16 bf16 values -> 16 bytes (sign, 7 bits of magnitude) and their exponent; ties to even; the exponent grows if the largest value rounds up
static inline uint32_t pack16(const uint16_t* s, uint8_t* o) {
    uint32_t e = 0;
    for (uint32_t i = 0; i < 16; i++) {
        const uint32_t x = (s[i] >> 7) & 0xFF;
        if (x > e) e = x;
    }
    for (uint32_t i = 0; i < 16; i++) {
        const uint32_t v = s[i], x = (v >> 7) & 0xFF, sh = e - x + 1;
        uint32_t m = 0;
        if (x != 0 && sh <= 9) {
            const uint32_t f = 0x80 | (v & 0x7F), half = 1u << (sh - 1), rem = f & (2 * half - 1);
            m = f >> sh;
            if (rem > half || (rem == half && (m & 1))) m++;
            if (m > 127) { e++; i = ~0u; continue; }       // start again with the larger exponent
        }
        o[i] = m == 0 ? 0 : m | ((v >> 8) & 0x80);
    }
    return e;
}
