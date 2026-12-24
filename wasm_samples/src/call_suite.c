#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#define FA_NOINLINE __attribute__((noinline))
#else
#define FA_NOINLINE
#endif

/*
 * Call-heavy fixture and benchmark: recursion, calls inside loops, recursive
 * work on linear memory, and indirect dispatch. Recursion depth stays below
 * the runtime's default call-depth limit for every input. Keep call_suite.rs
 * returning identical values.
 */

uint32_t sample_fib(uint32_t n) {
    return n < 2U ? n : sample_fib(n - 1U) + sample_fib(n - 2U);
}

FA_NOINLINE static uint32_t gcd(uint32_t a, uint32_t b) {
    while (b != 0U) {
        const uint32_t rest = a % b;
        a = b;
        b = rest;
    }
    return a;
}

uint32_t sample_gcd_sum(uint32_t n) {
    uint32_t sum = 0;
    for (uint32_t i = 1; i <= n; ++i) {
        sum += gcd(n, i);
    }
    return sum;
}

#define SORT_CAPACITY 4096U
static uint32_t g_values[SORT_CAPACITY];

static uint32_t next_random(uint32_t state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

FA_NOINLINE static uint32_t partition(uint32_t* values, uint32_t low, uint32_t high) {
    const uint32_t pivot = values[high];
    uint32_t store = low;
    for (uint32_t i = low; i < high; ++i) {
        const uint32_t value = values[i];
        if (value < pivot) {
            values[i] = values[store];
            values[store] = value;
            store++;
        }
    }
    values[high] = values[store];
    values[store] = pivot;
    return store;
}

/* Recurse into the smaller side only, which bounds the depth at log2(n). */
FA_NOINLINE static void quicksort(uint32_t* values, uint32_t low, uint32_t high) {
    while (low < high) {
        const uint32_t middle = partition(values, low, high);
        if (middle - low < high - middle) {
            if (middle > low) {
                quicksort(values, low, middle - 1U);
            }
            low = middle + 1U;
        } else {
            quicksort(values, middle + 1U, high);
            if (middle == low) {
                return;
            }
            high = middle - 1U;
        }
    }
}

/* Returns 0 if the result is not sorted. */
uint32_t sample_quicksort_checksum(uint32_t n, uint32_t seed) {
    if (n > SORT_CAPACITY) {
        n = SORT_CAPACITY;
    }
    uint32_t state = seed | 1U;
    for (uint32_t i = 0; i < n; ++i) {
        state = next_random(state);
        g_values[i] = state;
    }
    if (n > 1U) {
        quicksort(g_values, 0, n - 1U);
    }
    uint32_t checksum = 1;
    for (uint32_t i = 0; i < n; ++i) {
        if (i > 0 && g_values[i - 1U] > g_values[i]) {
            return 0;
        }
        checksum = checksum * 31U + g_values[i];
    }
    return checksum;
}

typedef uint32_t (*step_fn)(uint32_t, uint32_t);
static uint32_t step_add(uint32_t a, uint32_t b) { return a + b; }
static uint32_t step_xor(uint32_t a, uint32_t b) { return a ^ (b << 1); }
static uint32_t step_multiply(uint32_t a, uint32_t b) { return a * (b | 1U); }
static uint32_t step_rotate(uint32_t a, uint32_t b) { return ((a << 9) | (a >> 23)) - b; }
static const step_fn kSteps[4] = { step_add, step_xor, step_multiply, step_rotate };

uint32_t sample_dispatch_loop(uint32_t n, uint32_t seed) {
    uint32_t value = seed;
    uint32_t state = seed | 1U;
    for (uint32_t i = 0; i < n; ++i) {
        state = next_random(state);
        value = kSteps[state & 3U](value, state);
    }
    return value;
}
