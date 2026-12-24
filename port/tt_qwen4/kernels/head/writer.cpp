// Output table, writer: the largest values of each row; all logits as well (one page a column: PR x 32 floats). Compile args: columns, accessors of best, logits.
// Common args: 0..3 unused, COORD (x y), addresses of best, logits.
#include "common.hpp"
#include "../step_dm.hpp"

struct List {                                                  // the BEST largest so far, no order
    int32_t* key;
    uint32_t* id;
    uint32_t n, lo;
    int32_t least;
    void find() {
        lo = 0;
        for (uint32_t i = 1; i < BEST; i++)
            if (key[i] < key[lo]) lo = i;
        least = key[lo];
    }
    void add(int32_t k, uint32_t i) {
        if (n < BEST) {
            key[n] = k;
            id[n] = i;
            if (++n == BEST) find();
        } else if (k > least) {
            key[lo] = k;
            id[lo] = i;
            find();
        }
    }
};
constexpr uint32_t LB = PR * BEST * 8;                         // bytes of a core's lists

inline void open(List* l, uint32_t at) {
    for (uint32_t r = 0; r < PR; r++) l[r] = {reinterpret_cast<int32_t*>(at + r * BEST * 8), reinterpret_cast<uint32_t*>(at + r * BEST * 8 + BEST * 4), 0, 0, INT32_MIN};
}

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);
    constexpr auto b_a = TensorAccessorArgs<1>();
    constexpr auto l_a = TensorAccessorArgs<b_a.next_compile_time_args_offset()>();
    const uint32_t c = core_index(), s = get_write_ptr(cb_s);
    const auto lg = TensorAccessor(l_a, arg(7), PR * 128);
    cb_reserve_back(cb_xs, KT);
    cb_push_back(cb_xs, KT);
    List l[PR];
    open(l, s);
    for (uint32_t j = c; j < N; j += NT) {
        cb_wait_front(cb_o, 1);
        const uint32_t o = get_read_ptr(cb_o);
        const uint64_t to = lg.get_noc_addr(j);
        for (uint32_t r = 0; r < PR; r++)
            for (uint32_t f = 0; f < 2; f++) {
                const uint32_t at = o + f * 1024 + r * 64;
                noc_async_write(at, to + r * 128 + f * 64, 64);
                const volatile int32_t* v = reinterpret_cast<const volatile int32_t*>(at);
                for (uint32_t x = 0; x < 16; x++) {
                    const int32_t b = v[x], k = b ^ ((b >> 31) & 0x7fffffff);
                    if (k > l[r].least || l[r].n < BEST) l[r].add(k, j * 32 + f * 16 + x);
                }
            }
        noc_async_writes_flushed();
        cb_pop_front(cb_o, 1);
    }
    asm volatile("" ::: "memory");
    (void)reinterpret_cast<words>(s)[LB / 4 - 1];              // read back: in L1 before the NoC picks it up
    noc_async_write(s, get_noc_addr(arg(4), arg(5), s + LB + c * LB), LB);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(arg(4), arg(5), get_semaphore(S_IN)), 1);
    if (c == COORD) {
        noc_semaphore_wait_min(sem(S_IN), NT);
        asm volatile("" ::: "memory");
        open(l, s);
        for (uint32_t i = 0; i < NT; i++)
            for (uint32_t r = 0; r < PR; r++) {
                const volatile int32_t* k = reinterpret_cast<const volatile int32_t*>(s + LB + i * LB + r * BEST * 8);
                for (uint32_t x = 0; x < BEST; x++) l[r].add(k[x], static_cast<uint32_t>(k[BEST + x]));
            }
        asm volatile("" ::: "memory");
        (void)reinterpret_cast<words>(s)[LB / 4 - 1];
        noc_async_write(s, TensorAccessor(b_a, arg(6), LB).get_noc_addr(0), LB);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
