#!/usr/local/bin/python3
# Collatz: chaos at small heights -> patterns -> uniform step counts at large heights.
#
# For each height (number of bits), take a window of W consecutive numbers and compute each
# number's total steps to 1 (3n+1 and n/2 each count as one step, like the original script).
# Each number is drawn as one character by its step-count group:
#   A = most common count in the window, B = 2nd, C = 3rd, ... '#' = rarer groups.
# Small heights look like noise; larger ones show stripes and patterns; at a few thousand bits
# and up, whole windows often collapse to a single count (all 'A').
#
# Speed: paths of neighbouring numbers merge within a few dozen steps, so every value already
# visited is cached with its remaining step count and each new number stops as soon as it joins
# a known path. Only the first number in a window is run all the way to 1.
#
# usage: python3 collatz_uniform.py [window] [max_bits] [seed]
#   defaults: window 1000, max_bits 16384, seed 1

import sys, random, math, time
from collections import Counter

sys.set_int_max_str_digits(0)

W = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
MAXB = int(sys.argv[2]) if len(sys.argv) > 2 else 16384
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 1
ROW = 100                                   # characters per printed row
ROWS_SHOWN = 3                              # rows of the strip printed per height

def window_steps(base, w):
    """Steps to 1 for base .. base+w-1, plus the step at which each number joined a known path."""
    cache = {1: 0}
    steps, joins = [], []
    for n in range(base, base + w):
        path = []
        x = n
        while x not in cache:
            path.append(x)
            x = 3 * x + 1 if x & 1 else x >> 1
        joins.append(len(path))
        s = cache[x]
        for v in reversed(path):
            s += 1
            cache[v] = s
        steps.append(cache[n])
    return steps, joins

def strip(steps):
    rank = {cnt: i for i, (cnt, _) in enumerate(Counter(steps).most_common())}
    return ''.join(chr(65 + rank[s]) if rank[s] < 26 else '#' for s in steps)

def main():
    rng = random.Random(SEED)
    heights = []
    b = 16
    while b <= MAXB:
        heights.append(b)
        b *= 2
    print(f'window = {W} consecutive numbers per height, seed {SEED}')
    print(f'A = most common step count in the window, B = 2nd, ... (# = beyond Z)\n')
    for b in heights:
        base = rng.getrandbits(b) | (1 << (b - 1))      # random b-bit starting point
        t = time.time()
        steps, joins = window_steps(base, W)
        dt = time.time() - t
        c = Counter(steps)
        top = c.most_common(3)
        js = sorted(joins[1:]) or [0]
        share = top[0][1] / W
        print(f'--- {b} bits (n ~ 2^{b}, ~{10.39 * b * math.log(2):,.0f} steps expected) ---')
        print(f'distinct step counts: {len(c):>4}   largest group: {share:6.1%}   '
              f'top counts: {", ".join(f"{s} x{k}" for s, k in top)}')
        print(f'numbers joined a known path after: median {js[len(js) // 2]} steps, '
              f'99% within {js[int(0.99 * (len(js) - 1))]}   ({dt:.1f}s)')
        s = strip(steps)
        for r in range(min(ROWS_SHOWN, (W + ROW - 1) // ROW)):
            print('  ' + s[r * ROW:(r + 1) * ROW])
        print()

if __name__ == '__main__':
    main()
