#!/usr/local/bin/python3
# Track map for steps(2^k + 1).
#
# Observed: steps(2^(k+1)+1) = steps(2^k+1) + 1 most of the time, so the counts lie on parallel
# lines of slope 1 ("tracks"); track = steps - k. This script computes the exact step count for
# every k in a range and records the track and every switch.
#
# Method (exact): walk the path of 2^k+1 (odd values only, halvings counted in bulk) until it hits
# a value already seen on an earlier path; steps = steps so far + remaining steps of that value.
# Values from the last KEEP paths plus one full reference path are kept in a dict keyed by the
# number's hash and bit length (packed into one int; value = remaining steps and owner k packed
# into one int, to keep memory low). A miss only costs time (the walk continues), never accuracy.
# Every VERIFY-th k is also recomputed from scratch as a check.
#
# usage: python3 collatz_tracks.py k_start k_end [out.csv]
# output: CSV k,steps,track,joined_k,join_step  +  summary on stdout

import sys, time
from collections import Counter, OrderedDict
import gmpy2
from gmpy2 import mpz

KEEP = 60         # how many recent paths stay in the lookup table (memory ~ KEEP x k entries)
VERIFY = 2500     # recompute every VERIFY-th k from scratch

def full_steps(x):
    x = mpz(x); s = 0
    while x != 1:
        if x & 1:
            x = 3 * x + 1; s += 1
        tz = gmpy2.bit_scan1(x); x >>= tz; s += tz
    return s

def main():
    k0, k1 = int(sys.argv[1]), int(sys.argv[2])
    out = open(sys.argv[3] if len(sys.argv) > 3 else f'tracks_{k0}_{k1}.csv', 'w')
    out.write('k,steps,track,joined_k,join_step\n')

    table = {}                  # key -> remaining steps to 1 << 20 | k that stored it
    recent = OrderedDict()      # k -> list of keys it added
    M61 = (1 << 61) - 1
    def key(x): return ((hash(x) & M61) << 24) | x.bit_length()
    def pack(rem, owner): return (rem << 20) | owner
    def rem_of(v): return v >> 20
    def owner_of(v): return v & 0xFFFFF

    # reference path: 2^(k0-1)+1, stored completely
    x = mpz(2) ** (k0 - 1) + 1
    path = []; s = 0
    while x != 1:
        if x & 1:
            path.append((key(x), s)); x = 3 * x + 1; s += 1
        tz = gmpy2.bit_scan1(x); x >>= tz; s += tz
    total = s
    for kk, si in path:
        table[kk] = pack(total - si, k0 - 1)
    table[key(mpz(1))] = pack(0, k0 - 1)

    t0 = time.time()
    res = {}
    for k in range(k0, k1 + 1):
        x = mpz(2) ** k + 1
        new = []; s = 0
        while True:
            if x & 1:
                kk = key(x)
                hit = table.get(kk)
                if hit is not None:
                    steps = s + rem_of(hit); joined, jstep = owner_of(hit), s
                    break
                new.append((kk, s)); x = 3 * x + 1; s += 1
            tz = gmpy2.bit_scan1(x); x >>= tz; s += tz
        added = []
        for kk, si in new:
            if kk not in table:
                table[kk] = pack(steps - si, k); added.append(kk)
        recent[k] = added
        while len(recent) > KEEP:
            _, old = recent.popitem(last=False)
            for kk in old:
                v = table.get(kk)
                if v is not None and owner_of(v) != k0 - 1:
                    del table[kk]
        if k % VERIFY == 0:
            chk = full_steps(mpz(2) ** k + 1)
            if chk != steps:
                print(f'VERIFY FAILED at k={k}: {steps} vs {chk}', flush=True); sys.exit(2)
            print(f'  k={k}: verified {steps:,} from scratch  ({time.time() - t0:.0f}s, table {len(table):,})', flush=True)
        res[k] = steps
        out.write(f'{k},{steps},{steps - k},{joined},{jstep}\n'); out.flush()
    out.close()

    # ---- summary
    ks = range(k0, k1 + 1)
    diffs = Counter(res[k] - res[k - 1] for k in range(k0 + 1, k1 + 1))
    tracks = Counter(res[k] - k for k in ks)
    runs = []; start = k0
    for k in range(k0 + 1, k1 + 1):
        if res[k] - res[k - 1] != 1:
            runs.append((start, k - 1, res[start] - start)); start = k
    runs.append((start, k1, res[start] - start))
    print(f'\nk = {k0}..{k1}: {len(ks):,} values, {time.time() - t0:.0f}s')
    print(f'+1 steps: {diffs[1]}/{len(ks) - 1}  ({diffs[1] / (len(ks) - 1):.1%})   runs: {len(runs)}')
    print(f'distinct tracks (steps - k): {len(tracks)}')
    print('most used tracks:', ', '.join(f'{t:+,} x{n}' for t, n in tracks.most_common(10)))
    print('switch sizes:', ', '.join(f'{d:+} x{n}' for d, n in sorted(diffs.items(), key=lambda t: -t[1]) if d != 1))
    lens = sorted(b - a + 1 for a, b, _ in runs)
    print(f'run lengths: median {lens[len(lens) // 2]}, 90% {lens[int(0.9 * (len(lens) - 1))]}, max {lens[-1]}')

if __name__ == '__main__':
    main()
