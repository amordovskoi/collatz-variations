#!/usr/local/bin/python3
# Trimmed Collatz verification for the range [2^E, 2^(E+1)), given that every n < 2^E
# is already verified (E = 71: Barina, 2025).
#
# Logic: suppose n in the range is the SMALLEST number that never reaches 1.
# Any of these shows n can't be that number, so n needs no work:
#   DESCENT   n's trajectory hits a value < n                      (that value reaches 1)
#   PREIMAGE  some y < n has T^k(y) = n, decided per class mod 3^J  (y reaches 1 through n)
#             e.g. n = 3m+2 <- 2m+1;  n = 9m+4 <- 8m+3 (8m+3 -> 12m+5 -> 18m+8 -> 9m+4)
#   PATH-MERGE some x = T^k(n) is 3m+2 with 2m+1 < n               (2m+1 reaches 1 through x)
#
# T = shortcut map: odd x -> (3x+1)/2 (two of your steps), even x -> x/2.
#
# DESCENT and PATH-MERGE are decided per residue class mod 2^K for ALL n in the range at once,
# by growing a tree of residues one bit at a time. For residue b at level K, with
# n = 2^K*a + b:  T^K(n) = 3^c * a + B   (parities depend only on b).
# Since n >= 2^E, a >= 2^(E-K): that bound makes the descent test exact for this range.
import sys, time, math, random
import numpy as np

def grow(E, Kmax, log=True, keep_reasons=False):
    """Grow the residue tree to depth Kmax. Returns surviving (b, c, B) and optional pruning records."""
    b = np.array([0], dtype=np.int64)
    c = np.array([0], dtype=np.int64)
    B = np.array([0], dtype=np.int64)
    pow3 = np.array([3 ** i for i in range(Kmax + 1)], dtype=np.int64)
    reasons = {}
    if log:
        print(f'{"K":>3} {"survivors":>12} {"% of 2^K":>9} {"descent":>12} {"path-merge":>12} {"time":>6}')
    t0 = time.time()
    for K in range(Kmax):                         # extend level K -> K+1
        L = K + 1
        bb = np.concatenate([b, b + (np.int64(1) << K)])
        cc = np.concatenate([c, c])
        BB = np.concatenate([B, B + pow3[c]])     # a = 2a' + t  ->  3^c*a + B = 2*3^c*a' + (3^c*t + B)
        odd = (BB & 1).astype(bool)
        BB = np.where(odd, (3 * BB + 1) >> 1, BB >> 1)
        cc = cc + odd
        # DESCENT: 3^c*a' + B < 2^L*a' + b  for every a' >= 2^(E-L)
        amin = 2.0 ** (E - L)
        coef = cc * math.log2(3) < L
        gap = np.where(coef, 2.0 ** L - pow3[cc].astype(np.float64), 0.0)
        drop = coef & ((BB - bb).astype(np.float64) < 0.999 * amin * gap)
        # PATH-MERGE (symbolic): if c >= 1 and B = 2 mod 3, then x = T^L(n) = 3^c*a' + B is 3m+2
        # for EVERY a', with preimage y = (2x-1)/3 = 2*3^(c-1)*a' + (2B-1)/3 and T(y) = x.
        # Prune if y < n = 2^L*a' + b for every a' >= 2^(E-L).
        pm = (~drop) & (cc >= 1) & (BB % 3 == 2)
        cm = np.maximum(cc - 1, 0)
        coef2 = pm & (1.0 + cm * math.log2(3) < L)
        gap2 = np.where(coef2, 2.0 ** L - 2.0 * pow3[cm].astype(np.float64), 0.0)
        pmerge = coef2 & ((((2 * BB - 1) // 3) - bb).astype(np.float64) < 0.999 * amin * gap2)
        if keep_reasons:
            reasons[L] = (np.sort(bb[drop]), np.sort(bb[pmerge]))
        keepi = ~(drop | pmerge)
        b, c, B = bb[keepi], cc[keepi], BB[keepi]
        if log and L >= 8:
            print(f'{L:>3} {len(b):>12,} {len(b) / 2 ** L:>9.4%} {int(drop.sum()):>12,} '
                  f'{int(pmerge.sum()):>12,} {time.time() - t0:>5.1f}s')
    return b, c, B, reasons

def preimage_path(J, r, E, depth=40):
    """n = 3^J*m + r. Search backward T-preimages y = A*m + Bv (valid for every m) with y < n
    for every n >= 2^E. Moves: x <- 2x (T(2x) = x), x <- (2x-1)/3 when x = 2 mod 3 (T(y) = x).
    Returns the move string, or None."""
    M = 3 ** J
    mmin = (1 << E) // M
    stack = [(M, r, '')]
    while stack:
        A, Bv, path = stack.pop()
        if path and A < M and (M - A) * mmin > Bv - r:
            return path
        if len(path) >= depth:
            continue
        if A % 3 == 0 and Bv % 3 == 2:
            stack.append((2 * A // 3, (2 * Bv - 1) // 3, path + 'P'))
        if (Bv % 3 != 0 or A % 3 != 0) and path.count('D') < 2 * J + 2:
            stack.append((2 * A, 2 * Bv, path + 'D'))
    return None

def sieve3(J, E, verify=3):
    """skip[r] = True if every n = r mod 3^J (n >= 2^E) has a smaller T-preimage. Each path is
    re-verified forward on random n at the target height."""
    M = 3 ** J
    skip = np.zeros(M, dtype=np.uint8)
    for r in range(M):
        p = preimage_path(J, r, E)
        if p is None:
            continue
        for _ in range(verify):
            m = random.randrange((1 << E) // M + 1, (1 << (E + 1)) // M)
            n = M * m + r
            y = n
            for mv in p:
                y = 2 * y if mv == 'D' else (2 * y - 1) // 3
            x = y
            for _ in range(len(p)):
                x = T(x)
            if not (x == n and y < n):
                raise AssertionError(f'preimage path failed: r={r} path={p}')
        skip[r] = 1
    return skip

# jump table for running individual checks (K2 = 16)
K2 = 16; M2 = (1 << K2) - 1
JC = [0] * (1 << K2); JD = [0] * (1 << K2)
for r in range(1 << K2):
    x, cc = r, 0
    for _ in range(K2):
        if x & 1: x, cc = (3 * x + 1) >> 1, cc + 1
        else: x >>= 1
    JC[r], JD[r] = cc, x
P3 = [3 ** i for i in range(K2 + 1)]

def check(n, x, cap=100000):
    """x = some T^k(n). Continue until a value < n or a path-merge hit. Returns jumps used, or -1."""
    for j in range(cap):
        if x < n:
            return j
        if x % 3 == 2 and (2 * x - 1) // 3 < n:
            return j
        r = x & M2
        x = P3[JC[r]] * (x >> K2) + JD[r]
    return -1

def T(x):
    return (3 * x + 1) >> 1 if x & 1 else x >> 1

def validate(E=40, K=20, samples=20000, J=2):
    """Check every pruning rule against direct computation on random n in [2^E, 2^(E+1))."""
    b, c, B, reasons = grow(E, K, log=False, keep_reasons=True)
    surv = set(b.tolist())
    sk = sieve3(J, E)
    tally = {'descent': 0, 'path-merge': 0, 'preimage': 0, 'checked': 0}
    bad = 0
    for _ in range(samples):
        n = random.randrange(1 << E, 1 << (E + 1))
        r3 = n % 3 ** J
        if sk[r3]:
            p = preimage_path(J, r3, E)
            y = n
            for mv in p: y = 2 * y if mv == 'D' else (2 * y - 1) // 3
            x = y
            for _ in range(len(p)): x = T(x)
            bad += not (x == n and y < n); tally['preimage'] += 1
            continue
        for L in range(1, K + 1):
            r = n & ((1 << L) - 1)
            dr, pr = reasons[L]
            i = np.searchsorted(dr, r)
            if i < len(dr) and dr[i] == r:        # descent at level L: T^L(n) < n
                x = n
                for _ in range(L): x = T(x)
                bad += not (x < n); tally['descent'] += 1
                break
            i = np.searchsorted(pr, r)
            if i < len(pr) and pr[i] == r:        # path-merge at level L
                x = n
                for _ in range(L): x = T(x)
                y = (2 * x - 1) // 3
                bad += not (x % 3 == 2 and y < n and T(y) == x); tally['path-merge'] += 1
                break
        else:
            assert (n & ((1 << K) - 1)) in surv
            tally['checked'] += 1
            bad += check(n, n) < 0
    return tally, bad

if __name__ == '__main__':
    E = int(sys.argv[1]) if len(sys.argv) > 1 else 71
    Kmax = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    J = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    export = len(sys.argv) > 4 and sys.argv[4] == 'export'
    random.seed(1)

    print('VALIDATION: every pruning rule re-checked by direct computation, n in [2^40, 2^41), K=20')
    tally, bad = validate()
    print(f'  {tally}  violations: {bad}')
    print()
    print(f'RESIDUE TREE for n in [2^{E}, 2^{E + 1})  (descent + path-merge, exact for this range)')
    b, c, B, _ = grow(E, Kmax)
    frac_tree = len(b) / 2 ** Kmax
    print()
    t = time.time()
    sk = sieve3(J, E)
    keep3 = 1 - sk.mean()
    print(f'PREIMAGE sieve mod 3^{J}: skips {int(sk.sum()):,} of {3 ** J:,} classes '
          f'(keeps {keep3:.4f}), every path verified forward  {time.time() - t:.1f}s')
    frac = frac_tree * keep3
    print(f'numbers needing an explicit check: {frac:.5%} of the range '
          f'(tree {frac_tree:.4%} x preimage {keep3:.4f})  -> 1 in {1 / frac:,.0f}')
    if export:
        hdr = np.array([E, Kmax, J, len(b)], dtype=np.int64)
        with open(f'tree_E{E}_K{Kmax}.bin', 'wb') as f:
            hdr.tofile(f); b.astype(np.uint64).tofile(f)
            c.astype(np.uint8).tofile(f); B.astype(np.uint64).tofile(f)
        with open(f'sieve3_J{J}.bin', 'wb') as f:
            sk.tofile(f)
        print(f'exported tree_E{E}_K{Kmax}.bin and sieve3_J{J}.bin for collatz_check')

    # measure the explicit checks on random survivors at random heights in the range
    S = 200000
    idx = np.random.default_rng(1).integers(0, len(b), S)
    lo, hi = 1 << (E - Kmax), 1 << (E + 1 - Kmax)
    t = time.time(); done = jumps = fails = 0
    for i in idx:
        a = random.randrange(lo, hi)
        n = (a << Kmax) | int(b[i])
        if sk[n % 3 ** J]:
            continue
        x = 3 ** int(c[i]) * a + int(B[i])     # T^Kmax(n), straight from the tree
        j = check(n, x)
        if j < 0: fails += 1; print('  NO DESCENT within cap:', n)
        done += 1; jumps += max(j, 0)
    dt = time.time() - t
    per = dt / done
    total = 2 ** E * frac * per
    print(f'explicit checks sampled: {done:,}   all resolved: {fails == 0}   '
          f'avg extra jumps: {jumps / done:.2f}   {per * 1e6:.2f} us/check (Python, 1 core)')
    yr = 365.25 * 86400
    print(f'projected for all of [2^{E}, 2^{E + 1}): {2 ** E * frac:.3e} checks '
          f'-> {total / yr:,.0f} core-years in Python')
    print(f'trimming: {1 / frac:,.0f}x fewer numbers than brute force')
