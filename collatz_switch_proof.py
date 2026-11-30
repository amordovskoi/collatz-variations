#!/usr/local/bin/python3
# Which k can never switch tracks?  (steps(2^k+1) = steps(2^(k-1)+1) + 1 guaranteed)
#
# Reduction (exact): the pair (2^k+1, 2^k+2) keeps the shape (A*2^j+1, A*2^j+2) -> (3A*2^(j-2)+1, ...)
# every 3 steps, ending at
#     k even, h = k/2:      (3^h + 1,   3^h + 2)
#     k odd,  h = (k-1)/2:  (2*3^h + 1, 2*3^h + 2)
# and 2^k+2 -> 2^(k-1)+1, so "no switch at k"  <=>  that end pair has equal step counts.
#
# Symbolic test: 3^h mod 2^M depends only on h mod 2^(M-2). For each class of h, write the pair as
# (2^M*a + r, 2^M*a + r + 1) and run both in lockstep with value = A*a + B. Parity is known while A
# is even. If both reach the same (A, B) after the same number of steps, they merge for EVERY a,
# i.e. no switch for every k in that class (proven). If parity runs out first, split the class.
#
# usage: python3 collatz_switch_proof.py [max_M] [csv files to cross-check]
import sys, glob, csv

def lock(r, M):
    A1 = A2 = 1 << M; B1, B2 = r, r + 1
    for s in range(20 * M):
        if A1 == A2 and B1 == B2:
            return True
        if A1 & 1 or A2 & 1:
            return False
        if B1 & 1: A1, B1 = 3 * A1, 3 * B1 + 1
        else:      A1, B1 = A1 >> 1, B1 >> 1
        if B2 & 1: A2, B2 = 3 * A2, 3 * B2 + 1
        else:      A2, B2 = A2 >> 1, B2 >> 1
    return False

def prove(kmod8, maxM, maxclasses=1 << 21):
    """returns proven fraction of h in this k class by depth, and the proven (q, M) classes"""
    even = kmod8 % 2 == 0
    hres = (kmod8 // 2) % 4               # k = 8t + kmod8  ->  h mod 4
    M = 4                                  # h mod 2^(M-2) = h mod 4 to start
    todo = [hres]; proven = []; frac = 0.0; hist = []
    while todo and M <= maxM and len(todo) <= maxclasses:
        nxt = []
        for q in todo:
            t = pow(3, q, 1 << M)
            r = (t + 1) % (1 << M) if even else (2 * t + 1) % (1 << M)
            if lock(r, M):
                proven.append((q, M)); frac += 1 / (1 << (M - 4))
            else:
                nxt += [q, q + (1 << (M - 2))]
        hist.append((M, frac))
        todo = nxt; M += 1
    return hist, proven

def main():
    maxM = int(sys.argv[1]) if len(sys.argv) > 1 else 26
    files = sys.argv[2:] or sorted(glob.glob('tracks_*.csv'))
    r = {}
    for f in files:
        for x in csv.DictReader(open(f)): r[int(x['k'])] = int(x['steps'])
    print('proven no-switch share of each k class (k mod 8), by bits of 3^h used:')
    allproven = {}
    for c in range(8):
        hist, proven = prove(c, maxM)
        allproven[c] = proven
        marks = '  '.join(f'M={M}:{f:.1%}' for M, f in hist if M in (4, 8, 12, 16, 20, 24, maxM))
        print(f'  k = {c} mod 8: proven {hist[-1][1]:7.2%}   ({marks})')
    if r:
        ks = sorted(r)
        sw = {k for k in ks[1:] if r[k] - r[k - 1] != 1}
        print(f'\ncross-check against track data k = {ks[0]}..{ks[-1]}:')
        for c in range(8):
            cls = [k for k in ks[1:] if k % 8 == c]
            def covered(k):
                h = k // 2
                return any(h % (1 << (M - 2)) == q for q, M in allproven[c])
            cov = [k for k in cls if covered(k)]
            bad = [k for k in cov if k in sw]
            obs = 1 - sum(1 for k in cls if k in sw) / max(len(cls), 1)
            print(f'  k = {c} mod 8: {len(cov)}/{len(cls)} k in proven classes, switches among them: {len(bad)}'
                  f'   (observed no-switch rate {obs:.1%})')

if __name__ == '__main__':
    main()
