#!/usr/local/bin/python3
# Collatz residue-class analysis: statements proven for ALL n = 2^K*a + b (a >= 1),
# i.e. for every window at every height at once.
#
# For each residue b mod 2^K, follow K halvings symbolically (odd step = 3n+1 then /2):
#   value after j halvings = 3^c_j * 2^(K-j) * a + B_j
# Parities depend only on b, so this holds for every a.
#
# 1) DROP SIEVE: if at some j <= K the value is provably < n for every a >= 1,
#    every member of class b falls below its own start. Only the SURVIVORS
#    could ever be a first counterexample; everything else is covered by
#    induction. This is how large-scale verification projects skip work.
# 2) MERGE CLASSES: residues with identical (c_K, B_K) reach the same value
#    after the same number of steps, for every a. They always share a step count.
# 3) WINDOW CHECK: applies 1) and 2) to a concrete window, verifies them
#    against exact step counts, and shows the same structure at shifted heights.
import sys, time, math
import numpy as np

LOG2_3 = math.log2(3)

def analyze(K):
    """Return per-residue arrays: c, B after K halvings, total real steps, and drop step (0 = survivor)."""
    N = 1 << K
    b = np.arange(N, dtype=np.int64)
    B = b.copy()
    c = np.zeros(N, dtype=np.int64)
    drop = np.zeros(N, dtype=np.int64)         # halving index where class provably drops; 0 = never within K
    pow3 = np.array([3 ** i for i in range(K + 1)], dtype=np.int64)
    for j in range(1, K + 1):
        odd = (B & 1).astype(bool)
        B = np.where(odd, (3 * B + 1) >> 1, B >> 1)
        c += odd
        und = drop == 0
        coef_ok = und & (c * LOG2_3 < j)       # 3^c < 2^j  -> coefficient of a shrank
        if coef_ok.any():
            idx = np.nonzero(coef_ok)[0]
            # value < n for all a >= 1  <=>  holds at a = 1 (difference is decreasing in a)
            lhs = pow3[c[idx]] * (np.int64(1) << (K - j)) + B[idx]
            rhs = np.int64(N) + b[idx]
            drop[idx[lhs < rhs]] = j
    return c, B, drop

def merge_ids(c, B):
    key = B * 64 + c                            # unique per (c, B); B < 3^K fits int64 for K <= 32
    _, ids = np.unique(key, return_inverse=True)
    return ids

def steps(x, C, D, K, cache):
    """Exact Collatz step count (each 3n+1 and each /2 counts as one), using the jump table."""
    MASK = (1 << K) - 1
    path = []
    while x not in cache:
        if x > MASK:
            r = x & MASK
            cr = int(C[r])
            path.append((x, K + cr))
            x = 3 ** cr * (x >> K) + int(D[r])
        else:
            path.append((x, 1))
            x = x >> 1 if x % 2 == 0 else 3 * x + 1
    t = cache[x]
    for v, s in reversed(path):
        t += s
        if v < 10 ** 12:
            cache[v] = t
    return t

def window_report(z, W, K, c, B, drop, ids):
    C, D = c, B
    MASK = (1 << K) - 1
    cache = {1: 0}
    res = [(z + n) & MASK for n in range(W)]
    surv = [n for n in range(W) if drop[res[n]] == 0]
    cls = [int(ids[r]) for r in res]
    nclass = len(set(cls))
    s = [steps(z + n, C, D, K, cache) for n in range(W)]
    # verify: same merge class -> same step count
    seen = {}
    ok = all(seen.setdefault(k, v) == v for k, v in zip(cls, s))
    best = max(range(W), key=lambda n: s[n])
    print(f'  window {z} .. +{W}  (K={K})')
    print(f'    merge classes present: {nclass}   distinct step counts: {len(set(s))}   '
          f'"same class => same steps" holds: {ok}')
    print(f'    sieve survivors (not provably dropping): {len(surv)} of {W}  '
          f'-> {W - len(surv)} values covered by proof, no computation')
    print(f'    longest: {s[best]} steps at offset {best}  (survivor: {drop[res[best]] == 0})')
    return cls, s

if __name__ == '__main__':
    z = int(sys.argv[1]) if len(sys.argv) > 1 else 100000000000009952497355712668144500735300
    W = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    Kmax = int(sys.argv[3]) if len(sys.argv) > 3 else 24

    print('RESIDUE-CLASS TABLE (proven for every n = 2^K*a + b, a >= 1)')
    print(f'{"K":>3} {"residues":>11} {"survivors":>10} {"surv %":>8} {"merge classes":>14} {"classes %":>9} {"time":>6}')
    keep = {}
    for K in list(range(8, Kmax + 1, 2)):
        t = time.time()
        c, B, drop = analyze(K)
        ids = merge_ids(c, B)
        ns = int((drop == 0).sum())
        nc = int(ids.max()) + 1
        print(f'{K:>3} {1 << K:>11,} {ns:>10,} {ns / (1 << K):>8.3%} {nc:>14,} {nc / (1 << K):>9.2%} {time.time() - t:>5.1f}s')
        keep[K] = (c, B, drop, ids)

    Kw = min(20, Kmax)
    c, B, drop, ids = keep[Kw]
    print()
    print('WINDOW CHECK')
    cls0, s0 = window_report(z, W, Kw, c, B, drop, ids)
    for shift in (12345 << Kw, 1 << 500, (10 ** 200 >> Kw) << Kw):
        zz = z + shift                              # shift is a multiple of 2^K -> same residues
        cls1, s1 = window_report(zz, W, Kw, c, B, drop, ids)
        print(f'    merge-class layout identical to base window: {cls1 == cls0}')

