#!/usr/local/bin/python3
# Analyze track CSVs from collatz_tracks.py: track usage, lifetimes, switches, and whether
# switching depends on k mod m. Writes tracks_plot.png (residual = steps - 7.2283k vs k).
import sys, csv, glob, math
from collections import Counter, defaultdict
C = 3 * math.log(2) / math.log(4 / 3)
files = sys.argv[1:] or sorted(glob.glob('tracks_*.csv'))
r = {}
for f in files:
    for row in csv.DictReader(open(f)):
        r[int(row['k'])] = int(row['steps'])
ks = sorted(r); k0, k1 = ks[0], ks[-1]
assert ks == list(range(k0, k1 + 1)), 'gap in k'
tr = {k: r[k] - k for k in ks}
use = Counter(tr.values())
life = {}
for k in ks:
    t = tr[k]; a, b = life.get(t, (k, k)); life[t] = (min(a, k), max(b, k))
sw = [(k, tr[k - 1], tr[k]) for k in ks[1:] if tr[k] != tr[k - 1]]
print(f'k = {k0}..{k1}  ({len(ks):,} values)   +1 rule: {1 - len(sw) / (len(ks) - 1):.2%}   switches: {len(sw)}   tracks: {len(use)}')
print('\ntracks by first appearance (offset = steps - k, used, first..last k):')
for t, (a, b) in sorted(life.items(), key=lambda x: x[1][0]):
    print(f'  {t:>+9,}  x{use[t]:>5}   {a}..{b}')
pairs = Counter((a, b) for _, a, b in sw)
back = sum(1 for (a, b), n in pairs.items() if (b, a) in pairs)
print(f'\nswitch pairs used: {len(pairs)}   pairs whose reverse also occurs: {back}')
print('most common switches (from -> to):', ', '.join(f'{a:+,}->{b:+,} x{n}' for (a, b), n in pairs.most_common(8)))
# new tracks per 2000 k
print('\nnew tracks appearing per 2000 k:', ' '.join(str(sum(1 for t,(a,b) in life.items() if lo <= a < lo + 2000)) for lo in range(k0, k1 + 1, 2000)))
print('tracks in use per 2000 k:      ', ' '.join(str(len(set(tr[k] for k in range(lo, min(lo + 2000, k1 + 1))))) for lo in range(k0, k1 + 1, 2000)))
# does switching depend on k mod m?
swk = set(k for k, _, _ in sw)
p = len(swk) / (len(ks) - 1)
worst = []
for m in range(2, 65):
    cnt = Counter(); tot = Counter()
    for k in ks[1:]:
        tot[k % m] += 1; cnt[k % m] += k in swk
    z = max(abs(cnt[i] - p * tot[i]) / math.sqrt(p * (1 - p) * tot[i]) for i in range(m))
    worst.append((z, m))
worst.sort(reverse=True)
print(f'\nswitch rate {p:.3%}; largest deviation by k mod m (z-score, expect ~2.5-3.5 by chance over 63 moduli):',
      ', '.join(f'm={m}: z={z:.1f}' for z, m in worst[:5]))
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.scatter(ks, [r[k] - C * k for k in ks], s=1, c='#1f4e79')
    ax.set_xlabel('k'); ax.set_ylabel('steps(2^k+1) - 7.2283 k')
    ax.set_title('Collatz steps of 2^k+1: residual from the average rate. Tracks = slope -6.23 lines')
    ax.grid(alpha=.3); fig.tight_layout(); fig.savefig('tracks_plot.png', dpi=130)
    print('\nwrote tracks_plot.png')
except ImportError:
    print('\n(matplotlib not installed: no plot)')
