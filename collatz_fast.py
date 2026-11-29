#!/usr/local/bin/python3
# Collatz step counts over large windows using residue-class structure.
#
# 1) Jump table mod 2^K: for n = 2^K*a + b, after K halvings (an odd step counts as
#    3n+1 then /2) n becomes 3^c[b]*a + d[b], which is K + c[b] of your steps.
#    The parity of each step depends only on b (Terras), so one table lookup
#    replaces K + c individual steps. Exact, valid for every a.
# 2) Merge classes: residues b with identical (c, d) reach the SAME value after
#    K steps for EVERY a. That is proven symbolically once, for all windows at
#    every height. Only one trajectory per class per block has to be computed.
# 3) Cache: remaining-step counts for values already seen, so later paths stop
#    as soon as they reach a known trunk.
import sys, time
from collections import defaultdict

K = 18                      # table size 2^K; 16 -> 65536 entries
MASK = (1 << K) - 1

# ---- build jump table + merge classes --------------------------------------
C = [0] * (1 << K)          # number of 3n+1 steps within K halvings
D = [0] * (1 << K)          # additive constant after K halvings
classes = defaultdict(list) # (c, d) -> residues that merge after K + c steps
for b in range(1 << K):
    A, B, c = 1 << K, b, 0  # value = A*a + B
    for _ in range(K):
        if B & 1:                            # odd: 3n+1 then /2 (2 steps)
            A, B, c = 3 * A >> 1, (3 * B + 1) >> 1, c + 1
        else:                                # even: /2 (1 step)
            A, B = A >> 1, B >> 1
    C[b], D[b] = c, B
    classes[(c, B)].append(b)
POW3 = [3 ** i for i in range(K + 1)]
REP = {}                    # residue -> class representative
for members in classes.values():
    for b in members:
        REP[b] = members[0]

cache = {1: 0}

def steps(x):
    """Exact Collatz step count of x (3n+1 and n/2 each count as one step)."""
    path = []
    while x not in cache:
        path.append(x)
        if x > MASK:                       # jump K steps at once
            b = x & MASK
            x = POW3[C[b]] * (x >> K) + D[b]
            path.append(K + C[b])          # marker: this hop was K + c steps
        else:                              # small values: single steps
            x = x >> 1 if x % 2 == 0 else 3 * x + 1
            path.append(1)
    total = cache[x]
    for i in range(len(path) - 2, -1, -2):
        total += path[i + 1]
        if path[i] < 10**12:               # keep cache bounded: only trunk-sized values
            cache[path[i]] = total
    return total

def scan(start, count, show=False):
    best_n, best = None, -1
    hist = defaultdict(int)
    per_class = {}                         # (block a, rep) -> steps
    trajectories = 0
    for n in range(start, start + count):
        a, b = n >> K, n & MASK
        key = (a, REP[b])
        s = per_class.get(key)
        if s is None:
            s = steps(n)
            per_class[key] = s
            trajectories += 1
        hist[s] += 1
        if show:
            print('n =', n, ':: loops -', s)
        if s > best:
            best, best_n = s, n
    return best_n, best, hist, trajectories

if __name__ == '__main__':
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 100000000000009952497355712668144500735300
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    show  = len(sys.argv) > 3 and sys.argv[3] == 'show'
    print(f'K={K}: {1<<K} residues -> {len(classes)} merge classes '
          f'({len(classes)/(1<<K):.1%} need their own trajectory)')
    t = time.time()
    best_n, best, hist, traj = scan(start, count, show)
    dt = time.time() - t
    print(f'range: {start} .. +{count}')
    print(f'trajectories computed: {traj} of {count}   time: {dt:.2f}s')
    print('top step counts:', sorted(hist.items(), key=lambda kv: -kv[1])[:6])
    print('n =', best_n - start, '::bde', best, '  (n =', best_n, ')')
