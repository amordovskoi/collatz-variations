// collatz_check2.c - two modes:
//   scan    : same as collatz_check.c (contiguous verification + records), jump table 2^14 (benchmarked fastest)
//   explore : adaptive search for long glides / high peaks anywhere in [2^E, 2^(E+1)) - see explore section
//
// ===== scan mode =====
//
// Reads tree_E{E}_K{K}.bin (surviving residues b mod 2^K with T^K(n) = 3^c*a + B)
// and sieve3_J{J}.bin (classes mod 3^J that have a smaller T-preimage).
// For each block a, each survivor b:  n = a*2^K + b
//   skip if sieve3[n mod 3^J]
//   x = 3^c*a + B   (= T^K(n), straight from the tree)
//   loop until x < n, x = T^16(x) via jump table
// (A path-merge early exit was tested and dropped: the 128-bit mod-3 test cost more than it saved.)
// 128-bit arithmetic with overflow detection; overflows are reported, never silently passed.
//
// RECORDS (among the numbers this program checks explicitly):
//   glide = steps until the value first drops below n   (3n+1 and n/2 each count as one step)
//   peak  = highest value reached before that drop
// Candidates are re-run one exact step at a time; new records are printed as they are found
// and saved to collatz_records.txt so they carry over between runs.
// Sieved numbers are never checked here, so these are records of this run's checked set,
// not official stopping-time / path records.
//
// build: gcc -O3 -march=native -fopenmp -o collatz_check2 collatz_check2.c -lm
// run:   ./collatz_check2 scan tree_E71_K32.bin sieve3_J8.bin <first block offset> <number of blocks> [verify]
//        ./collatz_check2 explore tree_E71_K32.bin <rounds> [beam width]
//        block a runs over [2^(E-K), 2^(E+1-K)); offset 0 = the block starting at 2^E.
//        'verify' also re-runs every check by plain single-step T iteration.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <omp.h>
#include <math.h>
#include <time.h>

typedef unsigned __int128 u128;
#ifndef K2
#define K2 14
#endif
#define CAP 1000000
#define REC_FILE "collatz_records.txt"

static uint8_t  JC[1 << K2];
static uint64_t JD[1 << K2];
static u128     P3[64];
static const u128 U128MAX = ~(u128)0;

static void build_jump(void) {
    for (uint32_t r = 0; r < (1u << K2); r++) {
        uint64_t x = r; int c = 0;
        for (int i = 0; i < K2; i++) {
            if (x & 1) { x = (3 * x + 1) >> 1; c++; } else x >>= 1;
        }
        JC[r] = (uint8_t)c; JD[r] = x;
    }
    P3[0] = 1;
    for (int i = 1; i < 64; i++) P3[i] = P3[i - 1] * 3;
}

static void u128_str(u128 v, char *out) {
    char buf[64]; int i = 63; buf[i] = 0;
    if (!v) { strcpy(out, "0"); return; }
    while (v) { buf[--i] = '0' + (int)(v % 10); v /= 10; }
    strcpy(out, buf + i);
}

static u128 str_u128(const char *s) {
    u128 v = 0;
    while (*s >= '0' && *s <= '9') v = v * 10 + (u128)(*s++ - '0');
    return v;
}

static int bits(u128 v) { int b = 0; while (v) { b++; v >>= 1; } return b; }

// fast check: jumps until x < n; tracks the highest value seen at jump points.
// returns jumps (>= 0), -1 = cap hit, -2 = overflow
static long check(u128 n, u128 x, u128 *seen_peak) {
    u128 pk = x;
    for (long j = 0; j < CAP; j++) {
        if (x < n) { *seen_peak = pk; return j; }
        if (x > pk) pk = x;
        uint32_t r = (uint32_t)(x & ((1u << K2) - 1));
        u128 hi = x >> K2;
        u128 p = P3[JC[r]];
        if (hi > (U128MAX - JD[r]) / p) { *seen_peak = pk; return -2; }
        x = p * hi + JD[r];
    }
    *seen_peak = pk;
    return -1;
}

// exact: plain T one step at a time from n until x < n.
// glide in user steps (odd T step = 3n+1 then /2 = 2 steps). returns 0 ok, -1 cap, -2 overflow
static int exact(u128 n, long *glide, u128 *peak) {
    u128 x = n, pk = n; long s = 0;
    for (long t = 0; t < 100L * CAP; t++) {
        if (x & 1) {
            if (x > (U128MAX - 1) / 3) { *glide = s; *peak = pk; return -2; }
            u128 up = 3 * x + 1;                    // the 3n+1 value is the true peak point
            if (up > pk) pk = up;
            x = up >> 1; s += 2;
        } else { x >>= 1; s += 1; }
        if (x < n) { *glide = s; *peak = pk; return 0; }
    }
    *glide = s; *peak = pk;
    return -1;
}

// ---- records (shared) ----
static long best_glide = 0;   static u128 best_glide_n = 0, best_glide_peak = 0;
static u128 best_peak = 0;    static u128 best_peak_n = 0;  static long best_peak_glide = 0;
static long rec_count = 0;

static void load_records(void) {
    FILE *f = fopen(REC_FILE, "r");
    if (!f) return;
    char k[32], a[64], b[64], c[64];
    while (fscanf(f, "%31s %63s %63s %63s", k, a, b, c) == 4) {
        if (!strcmp(k, "glide")) { best_glide = atol(a); best_glide_n = str_u128(b); best_glide_peak = str_u128(c); }
        if (!strcmp(k, "peak"))  { best_peak = str_u128(a); best_peak_n = str_u128(b); best_peak_glide = atol(c); }
    }
    fclose(f);
}

static void save_records(void) {
    FILE *f = fopen(REC_FILE ".tmp", "w");
    if (!f) { perror(REC_FILE); return; }
    char a[64], b[64];
    u128_str(best_glide_n, a); u128_str(best_glide_peak, b);
    fprintf(f, "glide %ld %s %s\n", best_glide, a, b);
    u128_str(best_peak, a); u128_str(best_peak_n, b);
    fprintf(f, "peak %s %s %ld\n", a, b, best_peak_glide);
    fclose(f);
    rename(REC_FILE ".tmp", REC_FILE);
}

static void consider(u128 n) {
    long g; u128 pk; char sn[64], sp[64];
    int rc = exact(n, &g, &pk);
    #pragma omp critical(records)
    {
        u128_str(n, sn); u128_str(pk, sp);
        if (rc != 0) {
            printf("RECORD-CHECK FAILED (%s) n=%s steps>=%ld peak>=%s\n",
                   rc == -2 ? "overflow past 2^128" : "cap", sn, g, sp);
        } else {
            if (g > best_glide) {
                best_glide = g; best_glide_n = n; best_glide_peak = pk; rec_count++;
                printf("RECORD glide %ld steps  n=%s  (peak %s, %d bits)\n", g, sn, sp, bits(pk));
            }
            if (pk > best_peak) {
                best_peak = pk; best_peak_n = n; best_peak_glide = g; rec_count++;
                printf("RECORD peak  %s (%d bits, %.2fx n^1)  n=%s  (glide %ld steps)\n",
                       sp, bits(pk), (double)pk / (double)n, sn, g);
            }
        }
        fflush(stdout);
    }
}

static int scan_main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: collatz_check2 scan tree.bin sieve3.bin first_block_offset num_blocks [verify]\n");
        return 1;
    }
    int verify = argc > 5 && !strcmp(argv[5], "verify");
    build_jump();
    load_records();

    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    int64_t hdr[4];
    if (fread(hdr, 8, 4, f) != 4) { fprintf(stderr, "bad tree header\n"); return 1; }
    int E = (int)hdr[0], K = (int)hdr[1]; int64_t S = hdr[3];
    uint64_t *b = malloc(8 * S); uint8_t *c = malloc(S); uint64_t *B = malloc(8 * S);
    if (fread(b, 8, S, f) != (size_t)S || fread(c, 1, S, f) != (size_t)S || fread(B, 8, S, f) != (size_t)S) {
        fprintf(stderr, "bad tree body\n"); return 1;
    }
    fclose(f);

    f = fopen(argv[2], "rb");
    if (!f) { perror(argv[2]); return 1; }
    fseek(f, 0, SEEK_END); long M = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *sk = malloc(M);
    if (fread(sk, 1, M, f) != (size_t)M) { fprintf(stderr, "bad sieve3\n"); return 1; }
    fclose(f);

    uint64_t a0 = (uint64_t)1 << (E - K);
    uint64_t off = strtoull(argv[3], 0, 10), nb = strtoull(argv[4], 0, 10);
    printf("E=%d K=%d survivors/block=%lld  sieve3 mod %ld  blocks %llu..+%llu  threads=%d%s\n",
           E, K, (long long)S, M, (unsigned long long)off, (unsigned long long)nb,
           omp_get_max_threads(), verify ? "  [verify]" : "");
    if (best_glide) {
        char s1[64], s2[64]; u128_str(best_glide_n, s1); u128_str(best_peak_n, s2);
        printf("records so far: glide %ld (n=%s)  peak %d bits (n=%s)\n", best_glide, s1, bits(best_peak), s2);
    }
    fflush(stdout);

    long long checks = 0, skipped3 = 0, jumps = 0, maxj = 0, capped = 0, ovf = 0, vfail = 0, cands = 0;
    double t0 = omp_get_wtime();
    for (uint64_t k = 0; k < nb; k++) {
        uint64_t a = a0 + off + k;
        u128 base = (u128)a << K;
        uint32_t base3 = (uint32_t)(base % (u128)M);
        u128 a128 = a;
        u128 blockpk = (a128 + 1) * P3[K];
        #pragma omp parallel for schedule(dynamic, 65536) reduction(+:checks,skipped3,jumps,capped,ovf,vfail,cands) reduction(max:maxj)
        for (int64_t i = 0; i < S; i++) {
            uint32_t r3 = (uint32_t)((base3 + b[i] % (uint64_t)M) % (uint64_t)M);
            if (sk[r3]) { skipped3++; continue; }
            u128 n = base | b[i];
            u128 x = P3[c[i]] * a128 + B[i];
            u128 seen;
            long j = check(n, x, &seen);
            checks++;
            if (j == -1 || j == -2) {
                if (j == -1) capped++; else ovf++;
                char sn[64]; u128_str(n, sn);
                #pragma omp critical(records)
                { printf("%s n=%s\n", j == -1 ? "CAP HIT" : "OVERFLOW", sn); fflush(stdout); }
                consider(n);
                continue;
            }
            jumps += j; if (j > maxj) maxj = j;
            // candidate test (conservative, so no record is missed):
            //   glide: drop seen at jump j  ->  true glide <= 2*(K + 16*j) user steps
            //   peak:  T(x)+1 <= 1.5*(x+1), so T-values in the first K steps stay <= (a+1)*3^K and
            //          in each later jump <= (seen+1)*1.5^16; a 3x+1 value is <= 2 * the next T-value
            long gbound = 2L * (K + 16L * j);
            u128 bp = best_peak;
            int pk_cand = (seen >= bp / 1400) || (2 * blockpk >= bp);
            if (gbound > best_glide || pk_cand) { cands++; consider(n); }
            if (verify) {
                long g; u128 pk;
                if (exact(n, &g, &pk) != 0) {
                    vfail++;
                    char sn[64]; u128_str(n, sn);
                    #pragma omp critical(records)
                    { printf("PLAIN CHECK FAILED n=%s\n", sn); fflush(stdout); }
                }
            }
        }
    }
    double dt = omp_get_wtime() - t0;
    save_records();
    double nums = (double)nb * (double)((uint64_t)1 << K);
    printf("numbers covered: %.4e   explicit checks: %lld (%.5f%%)   skipped by mod-3^J: %lld\n",
           nums, checks, 100.0 * checks / nums, skipped3);
    printf("unresolved: cap %lld  overflow %lld   verify failures %lld\n", capped, ovf, vfail);
    printf("avg jumps %.3f  max jumps %lld   time %.2fs   %.1f ns/check   %.3e numbers/s\n",
           checks ? (double)jumps / checks : 0, maxj, dt, 1e9 * dt / checks, nums / dt);
    {
        char s1[64], s2[64], s3[64];
        u128_str(best_glide_n, s1); u128_str(best_peak_n, s2); u128_str(best_peak, s3);
        printf("records: glide %ld steps (n=%s)   peak %s (%d bits, n=%s)   exact re-runs %lld\n",
               best_glide, s1, s3, bits(best_peak), s2, cands);
    }
    double total_checks = (double)checks / nums * (double)((u128)1 << E);
    double yr = 365.25 * 86400;
    if (verify) {
        printf("projection skipped: verify mode times the plain re-check too\n");
    } else {
        double per_thread_ns = 1e9 * dt * omp_get_max_threads() / checks;
        printf("projection for [2^%d, 2^%d): %.3e checks x %.1f ns/check/thread = %.0f thread-years\n",
               E, E + 1, total_checks, per_thread_ns, total_checks * per_thread_ns * 1e-9 / yr);
        printf("this machine, wall clock: %.0f years  (%.3e numbers/s)\n",
               (double)((u128)1 << E) / (nums / dt) / yr, nums / dt);
    }
    return (capped || ovf || vfail) ? 2 : 0;
}

// ===== explore mode ==========================================================================
// Builds numbers n in [2^E, 2^(E+1)) bit by bit, steering toward long glides and high peaks.
//
// Node at depth L: residue b mod 2^L, with T^L(n) = 3^c*a + B for every n = 2^L*a + b
// (a in [2^(E-L), 2^(E+1-L)), its top bit fixed by the range). Adding bit L splits a node
// into two children, exactly as in collatz_verify.py's tree. Nodes whose value provably fell
// below n are dropped (their glide is over). The rest are ranked by
//     excess = log2( T^L(n) / n )         (how far above its start the number still is)
// which predicts both glide length (r = 0.67) and peak height (r = 0.73) at depth 32.
// Beam search keeps the best W nodes per depth (at most CAP per depth-32 root, for diversity)
// up to depth E, where n is fully determined; every leaf is then run exactly (256-bit).
//
// Adaptive part, round to round:
//   - each depth-32 root gets a bonus from how its leaves scored (glide and peak z-scores),
//     decaying over time, so classes that produced good numbers are revisited (r = 0.4 / 0.81
//     carry-over measured between blocks)
//   - random noise on root scores explores new classes; noise widens after a round with no new
//     record and narrows after a round that set one; the beam widens after a record round.
// Records go to explore_records.txt. These are NOT verified-range results: explore samples the
// whole range, so a record here is "longest/highest found", not a proven stopping-time record.

typedef struct { uint64_t w[4]; } u256;

static inline u256 u256_from128(u128 v) { u256 r = {{(uint64_t)v, (uint64_t)(v >> 64), 0, 0}}; return r; }
static inline int u256_lt(const u256 *a, const u256 *b) {
    for (int i = 3; i >= 0; i--) if (a->w[i] != b->w[i]) return a->w[i] < b->w[i];
    return 0;
}
static inline int u256_bits(const u256 *a) {
    for (int i = 3; i >= 0; i--) if (a->w[i]) return 64 * i + 64 - __builtin_clzll(a->w[i]);
    return 0;
}
// x = 3x+1 ; returns 1 on overflow past 2^256
static inline int u256_3x1(u256 *x) {
    u128 carry = 1;
    for (int i = 0; i < 4; i++) { u128 t = (u128)x->w[i] * 3 + carry; x->w[i] = (uint64_t)t; carry = t >> 64; }
    return carry != 0;
}
static inline void u256_shr1(u256 *x) {
    for (int i = 0; i < 3; i++) x->w[i] = (x->w[i] >> 1) | (x->w[i + 1] << 63);
    x->w[3] >>= 1;
}
static void u256_str(u256 v, char *out) {
    char buf[96]; int i = 95; buf[i] = 0;
    int zero = 1; for (int k = 0; k < 4; k++) if (v.w[k]) zero = 0;
    if (zero) { strcpy(out, "0"); return; }
    for (;;) {
        zero = 1; u128 rem = 0;
        for (int k = 3; k >= 0; k--) { u128 cur = (rem << 64) | v.w[k]; v.w[k] = (uint64_t)(cur / 10); rem = cur % 10; if (v.w[k]) zero = 0; }
        buf[--i] = '0' + (int)rem;
        if (zero) break;
    }
    strcpy(out, buf + i);
}
static u256 str_u256(const char *s) {
    u256 v = {{0, 0, 0, 0}};
    while (*s >= '0' && *s <= '9') {
        u128 carry = (u128)(*s++ - '0');
        for (int k = 0; k < 4; k++) { u128 t = (u128)v.w[k] * 10 + carry; v.w[k] = (uint64_t)t; carry = t >> 64; }
    }
    return v;
}

// exact glide (user steps until first value < n) and peak (largest value, 3n+1 values included)
static int exact256(u128 n128, long *glide, u256 *peak) {
    u256 n = u256_from128(n128), x = n, pk = n;
    long s = 0;
    for (long t = 0; t < 10000000; t++) {
        if (x.w[0] & 1) {
            if (u256_3x1(&x)) { *glide = s; *peak = pk; return -2; }
            if (u256_lt(&pk, &x)) pk = x;
            u256_shr1(&x); s += 2;
        } else { u256_shr1(&x); s += 1; }
        if (u256_lt(&x, &n)) { *glide = s; *peak = pk; return 0; }
    }
    *glide = s; *peak = pk; return -1;
}

typedef struct { u128 b, B; float pr; uint32_t root; uint8_t c; } node_t;

static int cmp_node(const void *x, const void *y) {
    float a = ((const node_t *)x)->pr, b = ((const node_t *)y)->pr;
    return (a < b) - (a > b);                         // descending
}
static int cmp_float_desc(const void *x, const void *y) {
    float a = *(const float *)x, b = *(const float *)y;
    return (a < b) - (a > b);
}

static u128 P3W[90];
static double LOG2_3;

// log2( T^L(n) / n ) estimated at the smallest a in range: a = 2^(E-L)
static inline float excess_of(u128 b, u128 B, int c, int L, int E) {
    long double a = ldexpl(1.0L, E - L);
    long double x = (long double)P3W[c] * a + (long double)B;
    long double n = ldexpl(a, L) + (long double)b;
    return (float)log2l(x / n);
}
// proven drop: 3^c*a + B < 2^L*a + b for every a >= 2^(E-L)   (exact integer test)
static inline int drops(u128 b, u128 B, int c, int L, int E) {
    if (c * LOG2_3 >= L) return 0;                    // 3^c >= 2^L: coefficient not shrinking
    if (B <= b) return 1;
    u128 gap = ((u128)1 << L) - P3W[c];
    return ((B - b) >> (E - L)) < gap;
}

static double gauss(unsigned *seed) {
    double u = (rand_r(seed) + 1.0) / (RAND_MAX + 2.0), v = (rand_r(seed) + 1.0) / (RAND_MAX + 2.0);
    return sqrt(-2 * log(u)) * cos(2 * M_PI * v);
}


// ---- explore helpers: seen-set (number -> glide, peak bits) and smallest-preimage walk ----
typedef struct { u128 key; int32_t g; int16_t pb; int16_t used; } hent_t;
static hent_t *HT = NULL; static uint64_t HCAP = 0, HCNT = 0; static int HRESETS = 0;
static void ht_init(uint64_t cap) { HCAP = cap; HT = calloc(HCAP, sizeof(hent_t)); HCNT = 0; }
static inline uint64_t ht_hash(u128 k) {
    uint64_t h = (uint64_t)k ^ ((uint64_t)(k >> 64) * 0x9E3779B97F4A7C15ULL);
    h ^= h >> 31; h *= 0xBF58476D1CE4E5B9ULL; h ^= h >> 29;
    return h & (HCAP - 1);
}
static hent_t *ht_find(u128 k) {
    for (uint64_t i = ht_hash(k);; i = (i + 1) & (HCAP - 1)) {
        if (!HT[i].used) return NULL;
        if (HT[i].key == k) return &HT[i];
    }
}
static hent_t *ht_insert(u128 k) {                    // caller checked it is absent
    if (HCNT * 10 > HCAP * 7) { memset(HT, 0, HCAP * sizeof(hent_t)); HCNT = 0; HRESETS++; }
    uint64_t i = ht_hash(k);
    while (HT[i].used) i = (i + 1) & (HCAP - 1);
    HT[i].used = 1; HT[i].key = k; HT[i].g = -1; HT[i].pb = -1; HCNT++;
    return &HT[i];
}

// Smallest y whose path reaches n (any size, including below 2^E): walk backward through
// T-preimages (x <- 2x always; x <- (2x-1)/3 when x = 2 mod 3), depth <= 10 per pass, repeat while
// it shrinks. *k = number of T-steps from y to n. y's trajectory contains n's, so it reaches the
// same peak. If y < 2^E the peak lies on a path that was already verified below 2^E.
static u128 canon(u128 n, int E, int *k) {
    (void)E;
    u128 cur = n; int total = 0;
    for (int pass = 0; pass < 40; pass++) {
        u128 best = cur; int bestd = 0;
        u128 sx[64]; uint8_t sd[64], sdb[64]; int sp = 0;
        sx[sp] = cur; sd[sp] = 0; sdb[sp] = 0; sp++;
        while (sp) {
            sp--; u128 x = sx[sp]; int d = sd[sp], db = sdb[sp];
            if (d && x < best && x > 1) { best = x; bestd = d; }
            if (d >= 10 || sp > 60) continue;
            if (x % 3 == 2) { sx[sp] = (2 * x - 1) / 3; sd[sp] = d + 1; sdb[sp] = db; sp++; }
            if (db < 4 && x < ((u128)1 << 120)) { sx[sp] = 2 * x; sd[sp] = d + 1; sdb[sp] = db + 1; sp++; }
        }
        if (best == cur) break;
        total += bestd; cur = best;
    }
    *k = total;
    return cur;
}

static int explore_main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: collatz_check2 explore tree.bin rounds [beam_width]\n");
        return 1;
    }
    LOG2_3 = log2(3.0);
    P3W[0] = 1; for (int i = 1; i < 80; i++) P3W[i] = P3W[i - 1] * 3;
    int rounds = atoi(argv[2]);
    long W = argc > 3 ? atol(argv[3]) : 100000;
    const long WMAX = 2000000;
    int RCAP = 16;
    double sigma = 1.0;
    const double RANDFRAC = 0.25;                      // share of the beam filled with random survivors
    ht_init((uint64_t)1 << 24);                        // seen-set: 16M slots (~512 MB), cleared if 70% full

    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    int64_t hdr[4];
    if (fread(hdr, 8, 4, f) != 4) { fprintf(stderr, "bad tree header\n"); return 1; }
    int E = (int)hdr[0], K = (int)hdr[1]; int64_t S = hdr[3];
    uint64_t *tb = malloc(8 * S); uint8_t *tc = malloc(S); uint64_t *tB = malloc(8 * S);
    if (fread(tb, 8, S, f) != (size_t)S || fread(tc, 1, S, f) != (size_t)S || fread(tB, 8, S, f) != (size_t)S) {
        fprintf(stderr, "bad tree body\n"); return 1;
    }
    fclose(f);
    if (E >= 100) { fprintf(stderr, "E too large for 128-bit residues\n"); return 1; }

    float *base = malloc(sizeof(float) * S), *bonus = calloc(S, sizeof(float)), *score = malloc(sizeof(float) * S);
    #pragma omp parallel for
    for (int64_t i = 0; i < S; i++) base[i] = excess_of(tb[i], tB[i], tc[i], K, E);

    // global explore records
    long rg = 0; u128 rg_n = 0; u256 rg_pk = {{0}};
    u256 rp = {{0}}; u128 rp_n = 0; long rp_g = 0;
    {
        FILE *rf = fopen("explore_records.txt", "r");
        if (rf) {
            char k[16], a1[100], a2[100], a3[100];
            while (fscanf(rf, "%15s %99s %99s %99s", k, a1, a2, a3) == 4) {
                if (!strcmp(k, "glide")) { rg = atol(a1); rg_n = str_u128(a2); rg_pk = str_u256(a3); }
                if (!strcmp(k, "peak"))  { rp = str_u256(a1); rp_n = str_u128(a2); rp_g = atol(a3); }
            }
            fclose(rf);
        }
    }
    printf("explore: E=%d, roots (depth %d survivors) %lld, beam %ld, cap/root %d, threads %d\n",
           E, K, (long long)S, W, RCAP, omp_get_max_threads());
    if (rg) printf("explore records so far: glide %ld, peak %d bits\n", rg, u256_bits(&rp));
    fflush(stdout);

    unsigned seed = 12345 + (unsigned)time(NULL);
    for (int r = 1; r <= rounds; r++) {
        double t0 = omp_get_wtime();
        // ---- pick roots: base excess + learned bonus + noise
        #pragma omp parallel
        {
            unsigned sd = seed ^ (unsigned)(omp_get_thread_num() * 7919 + r * 104729);
            #pragma omp for
            for (int64_t i = 0; i < S; i++) score[i] = base[i] + bonus[i] + (float)(sigma * gauss(&sd));
        }
        long R = W;
        if (R > S) R = S;
        // threshold from a sample, then filter
        int NS = 200000; float *smp = malloc(sizeof(float) * NS);
        for (int i = 0; i < NS; i++) smp[i] = score[(int64_t)((double)rand_r(&seed) / RAND_MAX * (S - 1))];
        qsort(smp, NS, sizeof(float), cmp_float_desc);
        long qi = (long)((double)R / S * NS * 1.5) + 10; if (qi >= NS) qi = NS - 1;
        float thr = smp[qi]; free(smp);
        int64_t *ridx = malloc(sizeof(int64_t) * (R * 3 + 1000)); long nr = 0;
        for (int64_t i = 0; i < S && nr < R * 3 + 1000; i++) if (score[i] >= thr) ridx[nr++] = i;
        node_t *cur = malloc(sizeof(node_t) * nr);
        for (long i = 0; i < nr; i++) {
            int64_t j = ridx[i];
            cur[i].b = tb[j]; cur[i].B = tB[j]; cur[i].c = tc[j]; cur[i].pr = score[j]; cur[i].root = (uint32_t)i;
        }
        qsort(cur, nr, sizeof(node_t), cmp_node);
        long ncur = nr < R ? nr : R;
        long nroots = nr;
        float *rootbonus = malloc(sizeof(float) * nroots);
        for (long i = 0; i < nroots; i++) rootbonus[i] = bonus[ridx[i]] + (float)(sigma * gauss(&seed) * 0.5);

        // ---- beam: depth K -> E
        node_t *nxt = malloc(sizeof(node_t) * 2 * W + 16);
        uint16_t *cnt = malloc(sizeof(uint16_t) * nroots);
        for (int L = K; L < E; L++) {
            long nn = 0;
            #pragma omp parallel for
            for (long i = 0; i < ncur; i++) {
                for (int t = 0; t < 2; t++) {
                    node_t ch = cur[i];
                    ch.b = cur[i].b | ((u128)t << L);
                    u128 Bt = cur[i].B + (t ? P3W[cur[i].c] : 0);
                    int c = cur[i].c;
                    if (Bt & 1) { Bt = (3 * Bt + 1) >> 1; c++; } else Bt >>= 1;
                    ch.B = Bt; ch.c = (uint8_t)c;
                    if (drops(ch.b, ch.B, c, L + 1, E)) { ch.pr = -1e30f; }
                    else ch.pr = excess_of(ch.b, ch.B, c, L + 1, E) + rootbonus[ch.root];
                    nxt[2 * i + t] = ch;
                }
            }
            nn = 2 * ncur;
            qsort(nxt, nn, sizeof(node_t), cmp_node);
            memset(cnt, 0, sizeof(uint16_t) * nroots);
            long k = 0, Wtop = (long)(W * (1.0 - RANDFRAC)), live = 0;
            while (live < nn && nxt[live].pr > -1e29f) live++;   // sorted: survivors first
            uint8_t *taken = calloc(live + 1, 1);
            for (long i = 0; i < live && k < Wtop; i++) {
                if (cnt[nxt[i].root] >= RCAP) continue;
                cnt[nxt[i].root]++; taken[i] = 1;
                cur[k++] = nxt[i];
            }
            // random fill from the survivors not taken (keeps lower-ranked regions alive)
            long *pool = malloc(sizeof(long) * (live + 1)), np = 0;
            for (long i = 0; i < live; i++) if (!taken[i]) pool[np++] = i;
            while (k < W && np > 0) {
                long j = (long)(((uint64_t)rand_r(&seed) << 31 ^ (uint64_t)rand_r(&seed)) % (uint64_t)np);
                cur[k++] = nxt[pool[j]];
                pool[j] = pool[--np];
            }
            free(pool); free(taken);
            ncur = k;
            if (ncur == 0) break;
        }
        // ---- leaves: n = 2^E + b.  Skip numbers already run (cached result), run the rest exactly.
        for (long i = 0; i < ncur; i++) cur[i].b |= (u128)1 << E;
        long  *lg  = malloc(sizeof(long) * (ncur + 1));
        int   *lpb = malloc(sizeof(int) * (ncur + 1));
        long  *job = malloc(sizeof(long) * (ncur + 1)), nj = 0, cached = 0;
        for (long i = 0; i < ncur; i++) {
            hent_t *h = ht_find(cur[i].b);
            if (h) {
                if (h->g < 0) { lg[i] = -2; continue; }       // duplicate inside this round
                lg[i] = h->g; lpb[i] = h->pb; cached++;
            } else { ht_insert(cur[i].b); lg[i] = -2; job[nj++] = i; }
        }
        u256 *jp = malloc(sizeof(u256) * (nj + 1));
        int  *jrc = malloc(sizeof(int) * (nj + 1));
        #pragma omp parallel for schedule(dynamic, 256)
        for (long q = 0; q < nj; q++) { long i = job[q]; jrc[q] = exact256(cur[i].b, &lg[i], &jp[q]); }

        // ---- results, records, feedback
        int newrec = 0;
        long bg = -1, bgq = -1; long bpq = -1;
        for (long q = 0; q < nj; q++) {
            long i = job[q];
            hent_t *h = ht_find(cur[i].b);
            if (jrc[q] != 0) {
                char sn[64]; u128_str(cur[i].b, sn);
                printf("EXPLORE %s at n=%s (steps>=%ld)\n", jrc[q] == -2 ? "OVERFLOW past 2^256" : "CAP", sn, lg[i]);
                lg[i] = -1; if (h) h->g = 0;
                continue;
            }
            lpb[i] = u256_bits(&jp[q]);
            if (h) { h->g = (int32_t)lg[i]; h->pb = (int16_t)lpb[i]; }
            if (lg[i] > bg) { bg = lg[i]; bgq = q; }
            if (bpq < 0 || u256_lt(&jp[bpq], &jp[q])) bpq = q;
        }
        char sn[64], spk[100], sy[64];
        if (bgq >= 0 && bg > rg) {
            long i = job[bgq];
            rg = bg; rg_n = cur[i].b; rg_pk = jp[bgq]; newrec = 1;
            u128_str(rg_n, sn); u256_str(rg_pk, spk);
            printf("EXPLORE RECORD glide %ld steps  n=%s  (peak %s, %d bits)\n", rg, sn, spk, u256_bits(&rg_pk));
        }
        // peak record: only paths whose smallest starting number is inside [2^E, 2^(E+1)) count.
        // Check the round's candidates from the top down, skipping peaks already on a path from below 2^E.
        if (bpq >= 0 && u256_lt(&rp, &jp[bpq])) {
            long *cand = malloc(sizeof(long) * (nj + 1)), nc = 0;
            for (long q = 0; q < nj; q++) if (jrc[q] == 0 && u256_lt(&rp, &jp[q])) cand[nc++] = q;
            for (;;) {                                      // pick the highest remaining candidate
                long bq = -1, bj = -1;
                for (long t = 0; t < nc; t++) if (cand[t] >= 0 && (bq < 0 || u256_lt(&jp[bq], &jp[cand[t]]))) { bq = cand[t]; bj = t; }
                if (bq < 0) break;
                cand[bj] = -1;
                long i = job[bq]; int k = 0;
                u128 y = canon(cur[i].b, E, &k);
                u128_str(y, sy); u128_str(cur[i].b, sn); u256_str(jp[bq], spk);
                if (y < ((u128)1 << E)) {
                    printf("EXPLORE note: peak %s (%d bits) from n=%s is on the path of %s < 2^%d (already verified), not counted\n",
                           spk, u256_bits(&jp[bq]), sn, sy, E);
                    continue;
                }
                rp = jp[bq]; rp_n = y; rp_g = lg[i]; newrec = 1;
                int nb = 0; { u128 t = y; while (t) { nb++; t >>= 1; } }
                printf("EXPLORE RECORD peak  %s (%d bits = n^2 x 2^%d)  n=%s", spk, u256_bits(&rp), u256_bits(&rp) - 2 * nb, sy);
                if (y != cur[i].b) printf("  (reaches found number %s after %d steps)", sn, k);
                else printf("  (glide %ld steps)", lg[i]);
                printf("\n");
                break;
            }
            free(cand);
        }
        // feedback to roots: best leaf per root (cached results count too)
        double mg = 0, mg2 = 0, mpb = 0, mpb2 = 0; long ok = 0; int bpb = -1; long bgr = -1;
        for (long i = 0; i < ncur; i++) {
            if (lg[i] < 0) continue;
            mg += lg[i]; mg2 += (double)lg[i] * lg[i]; mpb += lpb[i]; mpb2 += (double)lpb[i] * lpb[i]; ok++;
            if (lpb[i] > bpb) bpb = lpb[i];
            if (lg[i] > bgr) bgr = lg[i];
        }
        if (ok) {
            mg /= ok; mpb /= ok;
            double sg = sqrt(fmax(mg2 / ok - mg * mg, 1e-9)), sp = sqrt(fmax(mpb2 / ok - mpb * mpb, 1e-9));
            float *bestz = malloc(sizeof(float) * nroots);
            for (long i = 0; i < nroots; i++) bestz[i] = -1e30f;
            for (long i = 0; i < ncur; i++) {
                if (lg[i] < 0) continue;
                float z = (float)(0.5 * (lg[i] - mg) / sg + 0.5 * (lpb[i] - mpb) / sp);
                if (z > bestz[cur[i].root]) bestz[cur[i].root] = z;
            }
            for (long i = 0; i < nroots; i++) {
                int64_t j = ridx[i];
                float z = bestz[i] < -1e29f ? -1.0f : bestz[i];   // roots whose branches all died: penalise
                if (z > 3) z = 3;
                if (z < -3) z = -3;
                bonus[j] = 0.6f * bonus[j] + 0.4f * z;
            }
            free(bestz);
        }
        double dt = omp_get_wtime() - t0;
        printf("round %d: beam %ld  sigma %.2f  roots %ld  leaves %ld (new %ld, seen %ld)  mean glide %.0f  best glide %ld  best peak %d bits  seen-set %llu%s  %.1fs%s\n",
               r, W, sigma, nroots, ncur, nj, cached, mg, bgr, bpb, (unsigned long long)HCNT,
               HRESETS ? " (reset)" : "", dt, newrec ? "  *new record*" : "");
        fflush(stdout);
        // adapt
        if (newrec) { sigma = fmax(0.3, sigma * 0.8); W = (long)fmin(WMAX, W * 1.5); }
        else        { sigma = fmin(4.0, sigma * 1.3); }
        // save records every round
        {
            FILE *rf = fopen("explore_records.txt.tmp", "w");
            char a1[100], a2[100];
            u128_str(rg_n, a1); u256_str(rg_pk, a2); fprintf(rf, "glide %ld %s %s\n", rg, a1, a2);
            u256_str(rp, a1); u128_str(rp_n, a2); fprintf(rf, "peak %s %s %ld\n", a1, a2, rp_g);
            fclose(rf); rename("explore_records.txt.tmp", "explore_records.txt");
        }
        free(lg); free(lpb); free(job); free(jp); free(jrc); free(cnt); free(nxt); free(cur); free(ridx); free(rootbonus);
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && !strcmp(argv[1], "scan"))    return scan_main(argc - 1, argv + 1);
    if (argc >= 2 && !strcmp(argv[1], "explore")) return explore_main(argc - 1, argv + 1);
    fprintf(stderr, "usage:\n  collatz_check2 scan tree.bin sieve3.bin first_block_offset num_blocks [verify]\n"
                    "  collatz_check2 explore tree.bin rounds [beam_width]\n");
    return 1;
}
