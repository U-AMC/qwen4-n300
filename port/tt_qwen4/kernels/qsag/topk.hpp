// Selection on scores as unsigned integers: fp32 bit patterns of values >= 0 have the same order as the values.
#pragma once
#include <cstdint>

constexpr uint32_t BINS = 1024;
static inline uint32_t key_of(uint32_t u) { return (u & 0x80000000u) ? 0u : u; }   // -0 / negatives -> 0

struct Cut { uint32_t v, need; };                          // the best q = everything > v, and the first `need` entries (in index order) equal to v
                                                           // (need = all ones: everything >= v)
// q-th largest of row[0..n), 1 <= q <= n. hist: BINS words, cand: n halfwords of scratch.
template <typename R>                                      // R: anything with [i]
inline Cut nth_largest(const R& row, uint32_t n, uint32_t q, uint32_t* hist, uint16_t* cand) {
    const uint32_t bins = n <= 128 ? 64 : BINS;            // clearing many bins costs more than another round over few entries
    uint32_t lo = 0xFFFFFFFFu, hi = 0, nc = n, need = q, i4 = 0;
    auto widen = [&](uint32_t x) { if (x < lo) lo = x; if (x > hi) hi = x; };
    for (; i4 + 4 <= n; i4 += 4) {                         // four loads at once: L1 answers after several cycles
        const uint32_t x0 = row[i4], x1 = row[i4 + 1], x2 = row[i4 + 2], x3 = row[i4 + 3];
        widen(x0); widen(x1); widen(x2); widen(x3);
    }
    for (; i4 < n; i4++) widen(row[i4]);
    for (bool all = true;; all = false) {                  // each round looks at one bin of the round before
        const uint32_t range = hi - lo;
        uint32_t sh = 0;
        while ((range >> sh) >= bins) sh++;
        const uint32_t top = range >> sh;
        for (uint32_t d = 0; d <= top; d++) hist[d] = 0;
        if (all) {
            uint32_t b = 0;
            for (; b + 4 <= n; b += 4) {
                const uint32_t x0 = row[b], x1 = row[b + 1], x2 = row[b + 2], x3 = row[b + 3];
                hist[(x0 - lo) >> sh]++; hist[(x1 - lo) >> sh]++; hist[(x2 - lo) >> sh]++; hist[(x3 - lo) >> sh]++;
            }
            for (; b < n; b++) hist[(row[b] - lo) >> sh]++;
        }
        else for (uint32_t i = 0; i < nc; i++) hist[(row[cand[i]] - lo) >> sh]++;
        uint32_t d = top;
        while (hist[d] < need) need -= hist[d--];
        const uint32_t v = lo + (d << sh);
        if (hist[d] == need) return {v, 0xFFFFFFFFu};      // the whole bin belongs to the best q
        if (sh == 0) return {v, need};
        uint32_t m = 0;
        if (all) { for (uint32_t b = 0; b < n; b++) if (((row[b] - lo) >> sh) == d) cand[m++] = b; }
        else for (uint32_t i = 0; i < nc; i++) if (((row[cand[i]] - lo) >> sh) == d) cand[m++] = cand[i];
        nc = m;
        lo = v;
        hi = v + (1u << sh) - 1;
    }
}

// take(i) for the K best of n entries, in index order; equal scores: lower index first (= a stable descending sort)
template <typename F>
inline void top_k(const uint32_t* row, uint32_t n, uint32_t K, uint32_t* hist, uint16_t* cand, F take) {
    if (n <= K) {
        for (uint32_t b = 0; b < n; b++) take(b);
        return;
    }
    Cut c = nth_largest(row, n, K, hist, cand);
    for (uint32_t b = 0; b < n; b++) {
        if (row[b] > c.v) take(b);
        else if (row[b] == c.v && c.need > 0) { take(b); c.need--; }
    }
}
