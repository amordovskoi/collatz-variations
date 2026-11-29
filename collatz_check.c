// collatz_check.c - explicit checks for the survivors left by collatz_verify.py
//
// Reads tree_E{E}_K{K}.bin (surviving residues b mod 2^K with T^K(n) = 3^c*a + B)
// and sieve3_J{J}.bin (classes mod 3^J that have a smaller T-preimage).
// For each block a, each survivor b:  n = a*2^K + b
//   skip if sieve3[n mod 3^J]
//   x = 3^c*a + B   (= T^K(n), straight from the tree)
//   loop: x < n                         -> done (descent)
//         x = 2 mod 3 and (2x-1)/3 < n  -> done (path-merge)
//         x = T^16(x) via jump table
// 128-bit arithmetic with overflow detection; overflows are reported, never silently passed.
//
// build: gcc -O3 -march=native -fopenmp -o collatz_check collatz_check.c
// run:   ./collatz_check tree_E71_K32.bin sieve3_J8.bin  <first block offset> <number of blocks> [verify]
//        block a runs over [2^(E-K), 2^(E+1-K)); offset 0 = the block starting at 2^E.
//        'verify' also re-runs every check by plain single-step T iteration (descent only).
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <omp.h>

typedef unsigned __int128 u128;
#define K2 16
#define CAP 1000000

static uint8_t  JC[1 << K2];
static uint64_t JD[1 << K2];
static u128     P3[64];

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

static const u128 U128MAX = ~(u128)0;

// returns jumps used (>= 0), -1 = cap hit, -2 = overflow
static long check(u128 n, u128 x) {
    u128 lim = n + (n >> 1);                    // (2x-1)/3 < n  <=>  x <= floor(3n/2)
    for (long j = 0; j < CAP; j++) {
        if (x < n) return j;
        if (x % 3 == 2 && x <= lim) return j;
        uint32_t r = (uint32_t)(x & ((1u << K2) - 1));
        u128 hi = x >> K2;
        u128 p = P3[JC[r]];
        if (hi > (U128MAX - JD[r]) / p) return -2;
        x = p * hi + JD[r];
    }
    return -1;
}

// independent check: plain T, one step at a time, descent only
static long check_plain(u128 n) {
    u128 x = n;
    for (long j = 0; j < 100 * (long)CAP; j++) {
        if (x & 1) {
            if (x > (U128MAX - 1) / 3) return -2;
            x = (3 * x + 1) >> 1;
        } else x >>= 1;
        if (x < n) return j;
    }
    return -1;
}

static void print_u128(u128 v) {
    char buf[64]; int i = 63; buf[i] = 0;
    if (!v) { printf("0"); return; }
    while (v) { buf[--i] = '0' + (int)(v % 10); v /= 10; }
    printf("%s", buf + i);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s tree.bin sieve3.bin first_block_offset num_blocks [verify]\n", argv[0]);
        return 1;
    }
    int verify = argc > 5 && !strcmp(argv[5], "verify");
    build_jump();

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

    long long checks = 0, skipped3 = 0, jumps = 0, maxj = 0, capped = 0, ovf = 0, vfail = 0;
    double t0 = omp_get_wtime();
    for (uint64_t k = 0; k < nb; k++) {
        uint64_t a = a0 + off + k;
        u128 base = (u128)a << K;
        uint32_t base3 = (uint32_t)(base % (u128)M);
        u128 a128 = a;
        #pragma omp parallel for schedule(dynamic, 65536) reduction(+:checks,skipped3,jumps,capped,ovf,vfail) reduction(max:maxj)
        for (int64_t i = 0; i < S; i++) {
            uint32_t r3 = (uint32_t)((base3 + b[i] % (uint64_t)M) % (uint64_t)M);
            if (sk[r3]) { skipped3++; continue; }
            u128 n = base | b[i];
            u128 x = P3[c[i]] * a128 + B[i];
            long j = check(n, x);
            if (j == -1) {
                capped++;
                #pragma omp critical
                { printf("CAP HIT n="); print_u128(n); printf("\n"); }
            } else if (j == -2) {
                ovf++;
                #pragma omp critical
                { printf("OVERFLOW n="); print_u128(n); printf("\n"); }
            } else {
                jumps += j; if (j > maxj) maxj = j;
            }
            checks++;
            if (verify) {
                long v = check_plain(n);
                if (v < 0) {
                    vfail++;
                    #pragma omp critical
                    { printf("PLAIN CHECK FAILED (%ld) n=", v); print_u128(n); printf("\n"); }
                }
            }
        }
    }
    double dt = omp_get_wtime() - t0;
    double nums = (double)nb * (double)((uint64_t)1 << K);
    printf("numbers covered: %.4e   explicit checks: %lld (%.5f%%)   skipped by mod-3^J: %lld\n",
           nums, checks, 100.0 * checks / nums, skipped3);
    printf("unresolved: cap %lld  overflow %lld   verify failures %lld\n", capped, ovf, vfail);
    printf("avg jumps %.3f  max jumps %lld   time %.2fs   %.1f ns/check   %.3e numbers/s\n",
           checks ? (double)jumps / checks : 0, maxj, dt, 1e9 * dt / checks, nums / dt);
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
