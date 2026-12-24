// Routing on the data-movement cores (no FPU: fixed point as in route_n300.cpp / Lottolabs' routing_math.hpp, Apache-2.0; same results).
// The top 8 of 256 logits is found in two steps: the 8 cores that hold 32 logits each send their best 8, one core merges them.
#pragma once
#include <cstdint>

constexpr uint32_t TOPK = 8, NE = 256;
struct Pick { uint32_t bits, id; };

inline uint32_t order_key(uint32_t b) { return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
inline int32_t f32_to_q16(uint32_t bits) {
    const int32_t e = (bits >> 23) & 0xff;
    if (e == 0) return 0;
    const int32_t m = 0x800000 | (bits & 0x7fffff), sh = e - 134;
    const int32_t mag = sh >= 0 ? m << (sh > 6 ? 6 : sh) : sh <= -24 ? 0 : (m >> -sh);
    return (bits & 0x80000000u) ? -mag : mag;
}
inline uint32_t exp_neg_q31(uint32_t d) {
    static constexpr uint32_t pow2_neg[33] = {
        2147483648u, 2101467502u, 2056437387u, 2012372174u, 1969251188u, 1927054196u, 1885761398u, 1845353420u, 1805811301u, 1767116489u, 1729250827u,
        1692196547u, 1655936265u, 1620452965u, 1585730000u, 1551751076u, 1518500250u, 1485961921u, 1454120821u, 1422962010u, 1392470869u, 1362633090u,
        1333434672u, 1304861917u, 1276901417u, 1249540052u, 1222764986u, 1196563654u, 1170923762u, 1145833280u, 1121280436u, 1097253708u, 1073741824u};
    const uint64_t t = (static_cast<uint64_t>(d) * 1549082005u) >> 30, whole = t >> 16;
    if (whole >= 31) return 0;
    const uint32_t frac = static_cast<uint32_t>(t) & 0xffff;
    const uint32_t a = static_cast<uint32_t>((static_cast<uint64_t>(frac & 0x7ff) * 1488522236u) >> 16);
    const uint32_t poly = 0x80000000u - a + static_cast<uint32_t>((static_cast<uint64_t>(a) * a) >> 32);
    return static_cast<uint32_t>((static_cast<uint64_t>(pow2_neg[frac >> 11]) * poly) >> 31) >> whole;
}
inline uint32_t top_bit(uint64_t q) {                          // q != 0
    uint32_t v = static_cast<uint32_t>(q >> 32), n = 32;
    if (!v) { v = static_cast<uint32_t>(q); n = 0; }
    for (uint32_t s = 16; s; s >>= 1)
        if (v >> s) { v >>= s; n += s; }
    return n;
}
inline uint32_t q62_to_f32(uint64_t q) {
    if (q == 0) return 0;
    const uint32_t top = top_bit(q);
    uint32_t e = top + 127 - 62, m;
    if (top >= 24) {
        const uint32_t drop = top - 23;
        m = static_cast<uint32_t>(q >> drop);
        const uint64_t rest = q & ((uint64_t{1} << drop) - 1), half = uint64_t{1} << (drop - 1);
        if ((rest > half || (rest == half && (m & 1u))) && ++m == 0x1000000u) { m = 0x800000u; ++e; }
    } else {
        m = static_cast<uint32_t>(q << (23 - top));
    }
    return (e << 23) | (m & 0x7fffffu);
}
// the best 8 of a row of 32 logits (two face rows of 16), best first; ties keep the lower id, as torch.topk
inline void best8(volatile uint32_t* face0, volatile uint32_t* face1, uint32_t id0, volatile Pick* out) {
    uint32_t key[TOPK], id[TOPK], n = 0;
    for (uint32_t i = 0; i < 32; i++) {
        const uint32_t k = order_key(i < 16 ? face0[i] : face1[i - 16]);
        if (n == TOPK && k <= key[TOPK - 1]) continue;
        uint32_t p = n < TOPK ? n++ : TOPK - 1;
        for (; p > 0 && key[p - 1] < k; p--) { key[p] = key[p - 1]; id[p] = id[p - 1]; }
        key[p] = k;
        id[p] = i;
    }
    for (uint32_t i = 0; i < TOPK; i++) {
        out[i].bits = key[i] & 0x80000000u ? key[i] & 0x7fffffffu : ~key[i];
        out[i].id = id0 + id[i];
    }
}
// ctl: [0] active experts of this chip, [1] rows, [2 + j] slot of the j-th (per_chip = the shared expert), then its weight in each row, fp32 bits.
// cand: 8 lists of 8 for each row; gate: the shared expert's logit of each row.
inline void make_ctl(volatile uint32_t* ctl, uint32_t rows, volatile Pick* cand, volatile uint32_t* gate, uint32_t chip, uint32_t per_chip) {
    const uint32_t most = TOPK * rows + 1;
    uint32_t count = 0, slots[TOPK * 4 + 1];
    auto put = [&](uint32_t slot, uint32_t r, uint32_t w) {
        uint32_t j = 0;
        while (j < count && slots[j] != slot) j++;
        if (j == count) {
            slots[count++] = slot;
            ctl[2 + j] = slot;
            for (uint32_t q = 0; q < rows; q++) ctl[2 + most + j * rows + q] = 0;
        }
        ctl[2 + most + j * rows + r] = w;
    };
    for (uint32_t r = 0; r < rows; r++) {
        volatile Pick* l = cand + r * 64;
        uint32_t at[8] = {}, key[8], id[TOPK], raw[TOPK], mine = 0;
        int32_t mx = 0;
        uint64_t tot = 0;
        for (uint32_t n = 0; n < 8; n++) key[n] = order_key(l[8 * n].bits);
        for (uint32_t k = 0; k < TOPK; k++) {
            uint32_t b = 0;
            for (uint32_t n = 1; n < 8; n++)
                if (key[n] > key[b]) b = n;
            const uint32_t bits = l[8 * b + at[b]].bits;
            id[k] = l[8 * b + at[b]].id;
            key[b] = ++at[b] < TOPK ? order_key(l[8 * b + at[b]].bits) : 0;
            const int32_t v = f32_to_q16(bits);
            if (k == 0) mx = v;
            raw[k] = exp_neg_q31(static_cast<uint32_t>(mx - v));
            tot += raw[k];
        }
        const uint64_t rcp = (uint64_t{1} << 62) / tot;
        for (uint32_t k = 0; k < TOPK; k++)
            if (id[k] / per_chip == chip) {
                put(id[k] % per_chip, r, q62_to_f32(static_cast<uint64_t>(raw[k]) * rcp));
                mine++;
            }
        if (per_chip == NE || 2 * mine < TOPK || (2 * mine == TOPK && chip == 0)) {       // the shared expert: the chip with less to do; sigmoid(g)
            const int32_t g = f32_to_q16(gate[r]);
            const uint32_t e = exp_neg_q31(static_cast<uint32_t>(g < 0 ? -g : g));
            put(per_chip, r, q62_to_f32((g >= 0 ? uint64_t{0x80000000u} : uint64_t{e}) * ((uint64_t{1} << 62) / (uint64_t{0x80000000u} + e))));
        }
    }
    ctl[0] = count;
    ctl[1] = rows;
}
