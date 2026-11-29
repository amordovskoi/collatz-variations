// collatz_check.c - explicit checks for the survivors left by collatz_verify.py, with record tracking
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
// build: gcc -O3 -march=native -fopenmp -o collatz_check collatz_check.c
// run:   ./collatz_check tree_E71_K32.bin sieve3_J8.bin <first block offset> <number of blocks> [verify]
//        block a runs over [2^(E-K), 2^(E+1-K)); offset 0 = the block starting at 2^E.
//        'verify' also re-runs every check by plain single-step T iteration.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <omp.h>

typedef unsigned __int128 u128;
#define K2 16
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

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s tree.bin sieve3.bin first_block_offset num_blocks [verify]\n", argv[0]);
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
