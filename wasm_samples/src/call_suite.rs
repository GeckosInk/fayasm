#![no_std]

//! Call-heavy fixture and benchmark; keep it returning the same values as
//! call_suite.c. Recursion depth stays below the runtime's default limit.

use core::panic::PanicInfo;
use core::ptr::addr_of_mut;

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {}
}

#[no_mangle]
pub extern "C" fn sample_fib(n: u32) -> u32 {
    if n < 2 {
        n
    } else {
        sample_fib(n - 1).wrapping_add(sample_fib(n - 2))
    }
}

#[inline(never)]
fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let rest = a % b;
        a = b;
        b = rest;
    }
    a
}

#[no_mangle]
pub extern "C" fn sample_gcd_sum(n: u32) -> u32 {
    let mut sum: u32 = 0;
    let mut i = 1;
    while i <= n {
        sum = sum.wrapping_add(gcd(n, i));
        i += 1;
    }
    sum
}

const SORT_CAPACITY: usize = 4096;
static mut VALUES: [u32; SORT_CAPACITY] = [0; SORT_CAPACITY];

fn next_random(mut state: u32) -> u32 {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    state
}

#[inline(never)]
fn partition(values: &mut [u32; SORT_CAPACITY], low: usize, high: usize) -> usize {
    let pivot = values[high];
    let mut store = low;
    let mut i = low;
    while i < high {
        let value = values[i];
        if value < pivot {
            values[i] = values[store];
            values[store] = value;
            store += 1;
        }
        i += 1;
    }
    values[high] = values[store];
    values[store] = pivot;
    store
}

/// Recurses into the smaller side only, which bounds the depth at log2(n).
#[inline(never)]
fn quicksort(values: &mut [u32; SORT_CAPACITY], mut low: usize, mut high: usize) {
    while low < high {
        let middle = partition(values, low, high);
        if middle - low < high - middle {
            if middle > low {
                quicksort(values, low, middle - 1);
            }
            low = middle + 1;
        } else {
            quicksort(values, middle + 1, high);
            if middle == low {
                return;
            }
            high = middle - 1;
        }
    }
}

/// Returns 0 if the result is not sorted.
#[no_mangle]
pub extern "C" fn sample_quicksort_checksum(n: u32, seed: u32) -> u32 {
    // The runtime is single-threaded and this function is not re-entered.
    let values = unsafe { &mut *addr_of_mut!(VALUES) };
    let n = if n as usize > SORT_CAPACITY { SORT_CAPACITY } else { n as usize };
    let mut state = seed | 1;
    let mut i = 0;
    while i < n {
        state = next_random(state);
        values[i] = state;
        i += 1;
    }
    if n > 1 {
        quicksort(values, 0, n - 1);
    }
    let mut checksum: u32 = 1;
    let mut i = 0;
    while i < n {
        if i > 0 && values[i - 1] > values[i] {
            return 0;
        }
        checksum = checksum.wrapping_mul(31).wrapping_add(values[i]);
        i += 1;
    }
    checksum
}

fn step_add(a: u32, b: u32) -> u32 {
    a.wrapping_add(b)
}
fn step_xor(a: u32, b: u32) -> u32 {
    a ^ (b << 1)
}
fn step_multiply(a: u32, b: u32) -> u32 {
    a.wrapping_mul(b | 1)
}
fn step_rotate(a: u32, b: u32) -> u32 {
    a.rotate_left(9).wrapping_sub(b)
}
static STEPS: [fn(u32, u32) -> u32; 4] = [step_add, step_xor, step_multiply, step_rotate];

#[no_mangle]
pub extern "C" fn sample_dispatch_loop(n: u32, seed: u32) -> u32 {
    let mut value = seed;
    let mut state = seed | 1;
    let mut i = 0;
    while i < n {
        state = next_random(state);
        value = STEPS[(state & 3) as usize](value, state);
        i += 1;
    }
    value
}
