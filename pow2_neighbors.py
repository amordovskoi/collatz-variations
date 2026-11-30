#!/usr/local/bin/python3
# steps to 1 for 2^k - 1, 2^k, 2^k + 1 at large k, and the "+1 per power of 2" rule.
# Rule: 2^(k+1)+2 halves to 2^k+1, so steps(2^(k+1)+1) = steps(2^k+1) + 1 exactly when
# 2^(k+1)+1 and 2^(k+1)+2 merge at the same step (same for 2^k-1 via 2^(k+1)-2).
# The merge test runs the two neighbours in lockstep until they are equal. For these numbers the
# merge comes late (~1.5k steps for 2^k+1, ~2k for 2^k-1), so the rule check costs O(k^2): use a
# narrow k range above ~10^5. usage: python3 pow2_neighbors.py [k ...] [--width W]
import sys, time
from multiprocessing import Pool
import gmpy2
from gmpy2 import mpz

def steps(x):
    x = mpz(x); s = 0
    while x != 1:
        if x & 1:
            x = 3 * x + 1; s += 1
        tz = gmpy2.bit_scan1(x); x >>= tz; s += tz
    return s

def lockstep_merge(a, b, limit):
    """step at which a and b are equal after the same number of steps, or None within limit"""
    a, b = mpz(a), mpz(b)
    for i in range(limit):
        if a == b:
            return i
        a = 3 * a + 1 if a & 1 else a >> 1
        b = 3 * b + 1 if b & 1 else b >> 1
    return None

def full(job):
    k, d = job
    t = time.time()
    s = steps(mpz(2) ** k + d)
    return k, d, s, time.time() - t

def rule(job):
    k, d = job            # does steps(2^(k+1)+d) == steps(2^k+d) + 1 ?
    big = mpz(2) ** (k + 1)
    return k, d, lockstep_merge(big + d, big + 2 * d, 4 * k)   # merge comes at ~1.5k (+1) / ~2k (-1) steps

if __name__ == '__main__':
    args = sys.argv[1:]
    W = 100
    if '--width' in args:
        i = args.index('--width'); W = int(args[i + 1]); del args[i:i + 2]
    ks = [int(a) for a in args] or [10000, 100000]
    with Pool() as p:
        # 1) the +1 rule over a range around each k (cheap)
        print('rule check: steps(2^(k+1)+d) = steps(2^k+d) + 1  <=>  2^(k+1)+d merges with 2^(k+1)+2d in lockstep')
        for K in ks:
            jobs = [(k, d) for k in range(K - W, K + W) for d in (1, -1)]
            res = p.map(rule, jobs)
            for d in (1, -1):
                r = [m for (k, dd, m) in res if dd == d]
                held = [m for m in r if m is not None]
                print(f'  k = {K-W}..{K+W-1}  2^k{"+" if d > 0 else "-"}1: rule holds for {len(held)}/{len(r)} k'
                      f'  (merge after median {sorted(held)[len(held)//2] if held else "-"} steps, max {max(held) if held else "-"})',
                      flush=True)
        # 2) full step counts (slow at 10^6)
        print('\nfull step counts:')
        print(f'{"k":>9} {"2^k - 1":>12} {"2^k":>10} {"2^k + 1":>12}   time')
        jobs = [(k, d) for K in ks for k in (K - 1, K, K + 1) for d in (-1, 1)]
        out = {}
        for k, d, s, dt in p.imap_unordered(full, jobs):
            out[(k, d)] = (s, dt)
        for K in ks:
            for k in (K - 1, K, K + 1):
                tm = max(out[(k, -1)][1], out[(k, 1)][1])
                print(f'{k:>9} {out[(k, -1)][0]:>12,} {k:>10,} {out[(k, 1)][0]:>12,}   {tm:.0f}s')

