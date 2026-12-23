// Nexto's network and its input builder in C: big multiplies on the CPU's matrix unit (AMX bf16), the rest AVX-512.
// Same weights, same maths; netcheck.py compares it with the original file.
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>
typedef float f32; typedef uint16_t b16;
#define D 128
#define PAD32(n) (((n) + 31) & ~31)

typedef struct { int K, M; b16 *w; f32 *b; } Lin;       // K inputs (padded to 32), M outputs, weights packed in pairs
typedef struct { __attribute__((aligned(64))) uint8_t c[64]; } Cfg;
static Lin L[32]; static int nL = 0; static f32 NW[6][D], NB[6][D], ACT[90 * 32], EMBW[32 * D], EMBB[32];

static void tiles(void) { Cfg t; memset(&t, 0, sizeof t); t.c[0] = 1; for (int i = 0; i < 8; i++) { ((uint16_t *)(t.c + 16))[i] = 64; t.c[48 + i] = 16; } _tile_loadconfig(&t); }
int net_init(void) { if (syscall(SYS_arch_prctl, 0x1023, 18)) return 1; tiles(); nL = 0; return 0; }
static void *al(size_t n) { return aligned_alloc(64, (n + 63) & ~(size_t)63); }

static void tob16(const f32 *a, b16 *o, long n) { long i = 0; for (; i + 16 <= n; i += 16) _mm256_storeu_si256((__m256i *)(o + i), (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(a + i)));
    if (i < n) { __mmask16 m = (1u << (n - i)) - 1; _mm256_mask_storeu_epi16(o + i, m, (__m256i)_mm512_cvtneps_pbh(_mm512_maskz_loadu_ps(m, a + i))); } }

int add_linear(const f32 *w, const f32 *b, int K, int M) {      // w is M x K
    int KP = PAD32(K), MP = PAD32(M); f32 *t = calloc(KP * MP, 4); b16 *h = al(2L * KP * MP), *p = al(2L * KP * MP); f32 *bb = al(4L * MP); memset(bb, 0, 4L * MP); memcpy(bb, b, 4L * M);
    for (int m = 0; m < M; m++) memcpy(t + m * KP, w + m * K, 4L * K);
    tob16(t, h, (long)KP * MP);
    for (int jb = 0; jb < MP / 16; jb++) for (int k = 0; k < KP / 2; k++) for (int j = 0; j < 16; j++) for (int s = 0; s < 2; s++) p[((jb * (KP / 2) + k) * 16 + j) * 2 + s] = h[(jb * 16 + j) * KP + 2 * k + s];
    free(t); free(h); L[nL] = (Lin){KP, MP, p, bb}; return nL++; }
void set_norm(int i, const f32 *w, const f32 *b) { memcpy(NW[i], w, 4 * D); memcpy(NB[i], b, 4 * D); }
void set_out(const f32 *act, const f32 *ew, const f32 *eb) { memcpy(ACT, act, sizeof ACT); memcpy(EMBW, ew, sizeof EMBW); memcpy(EMBB, eb, sizeof EMBB); }

// C (N x M) = A (N x K) * W + bias. N must be a multiple of 32 (callers pad).
static void mul(const Lin *l, const b16 *A, f32 *C, long N) {
    const int K = l->K, M = l->M;
    for (long i = 0; i < N; i += 32) for (int j = 0; j < M; j += 32) {
        const b16 *B0 = l->w + (long)(j / 16) * K * 16, *B1 = B0 + (long)K * 16; f32 *c = C + i * M + j;
        _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
        for (int k = 0; k < K; k += 32) {
            _tile_loadd(4, A + i * K + k, 2 * K); _tile_loadd(5, A + (i + 16) * K + k, 2 * K); _tile_loadd(6, B0 + k * 16, 64); _tile_loadd(7, B1 + k * 16, 64);
            _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(1, 4, 7); _tile_dpbf16ps(2, 5, 6); _tile_dpbf16ps(3, 5, 7); }
        _tile_stored(0, c, 4L * M); _tile_stored(1, c + 16, 4L * M); _tile_stored(2, c + 16L * M, 4L * M); _tile_stored(3, c + 16L * M + 16, 4L * M);
        __m512 b0 = _mm512_load_ps(l->b + j), b1 = _mm512_load_ps(l->b + j + 16);
        for (int r = 0; r < 32; r++) { f32 *p = c + (long)r * M; _mm512_storeu_ps(p, _mm512_add_ps(_mm512_loadu_ps(p), b0)); _mm512_storeu_ps(p + 16, _mm512_add_ps(_mm512_loadu_ps(p + 16), b1)); } } }

static void relu16(const f32 *a, b16 *o, long n) { __m512 z = _mm512_setzero_ps(); for (long i = 0; i < n; i += 16) _mm256_storeu_si256((__m256i *)(o + i), (__m256i)_mm512_cvtneps_pbh(_mm512_max_ps(_mm512_loadu_ps(a + i), z))); }
static void norm16(const f32 *a, b16 *o, long n, int w) {      // layer norm over D, straight to bf16
    for (long r = 0; r < n; r++, a += D, o += D) {
        __m512 s = _mm512_setzero_ps(); for (int i = 0; i < D; i += 16) s = _mm512_add_ps(s, _mm512_loadu_ps(a + i));
        __m512 m = _mm512_set1_ps(_mm512_reduce_add_ps(s) / D), v = _mm512_setzero_ps();
        for (int i = 0; i < D; i += 16) { __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + i), m); v = _mm512_fmadd_ps(d, d, v); }
        __m512 g = _mm512_set1_ps(1.f / sqrtf(_mm512_reduce_add_ps(v) / D + 1e-5f));
        for (int i = 0; i < D; i += 16) { __m512 x = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(a + i), m), g);
            _mm256_storeu_si256((__m256i *)(o + i), (__m256i)_mm512_cvtneps_pbh(_mm512_fmadd_ps(x, _mm512_loadu_ps(NW[w] + i), _mm512_loadu_ps(NB[w] + i)))); } } }

// q: n x 32, kv: n x E x 24, out: n x 90. Linear order: q0 q2 k0 k2 | per block: q kv out l1 l2
static void chunk(const f32 *q, const f32 *kv, int n, int E, f32 *out) {
    long N = PAD32(n), T = PAD32((long)n * E);
    static b16 *ha, *hq; static f32 *k, *kk, *x, *y, *z; static long have = 0;      // kept between calls; small enough to stay in cache
    if (T > have) { have = T; ha = al(2 * T * D); hq = al(2 * 32 * 512); k = al(4 * T * D); kk = al(4 * T * 2 * D); x = al(4 * 32 * D); y = al(4 * 32 * 512); z = al(4 * 32 * 512); }
    memset(ha, 0, 2 * T * 32); for (long i = 0; i < (long)n * E; i++) tob16(kv + i * 24, ha + i * 32, 24);
    mul(&L[2], ha, k, T); relu16(k, ha, T * D); mul(&L[3], ha, k, T);
    __m512 zero = _mm512_setzero_ps(); for (long i = 0; i < T * D; i += 16) _mm512_store_ps(k + i, _mm512_max_ps(_mm512_load_ps(k + i), zero));
    memset(hq, 0, 2 * N * 32); tob16(q, hq, (long)n * 32);
    mul(&L[0], hq, y, N); relu16(y, hq, N * D); mul(&L[1], hq, x, N); for (long i = 0; i < N * D; i += 16) _mm512_store_ps(x + i, _mm512_max_ps(_mm512_load_ps(x + i), zero));
    for (int b = 0; b < 2; b++) {
        const Lin *l = &L[4 + 5 * b];
        norm16(k, ha, T, 3 * b + 1); mul(&l[1], ha, kk, T); norm16(x, hq, N, 3 * b); mul(&l[0], hq, y, N);
        memset(z, 0, 4 * N * D);
        for (long r = 0; r < n; r++) for (int h = 0; h < 4; h++) {
            const f32 *K = kk + r * E * 2 * D + h * 32, *Q = y + r * D + h * 32; f32 a[64], mx = -1e30f, s = 0; __m512 q0 = _mm512_loadu_ps(Q), q1 = _mm512_loadu_ps(Q + 16);
            for (int e = 0; e < E; e++) { const f32 *p = K + (long)e * 2 * D; a[e] = _mm512_reduce_add_ps(_mm512_fmadd_ps(q0, _mm512_loadu_ps(p), _mm512_mul_ps(q1, _mm512_loadu_ps(p + 16)))) * 0.17677669529663687f; }
            for (int e = 0; e < E; e++) mx = a[e] > mx ? a[e] : mx;
            for (int e = 0; e < E; e++) a[e] = expf(a[e] - mx);
            for (int e = 0; e < E; e++) s += a[e];
            __m512 o0 = zero, o1 = zero; for (int e = 0; e < E; e++) { const f32 *p = K + (long)e * 2 * D + D; __m512 w = _mm512_set1_ps(a[e] / s); o0 = _mm512_fmadd_ps(w, _mm512_loadu_ps(p), o0); o1 = _mm512_fmadd_ps(w, _mm512_loadu_ps(p + 16), o1); }
            _mm512_storeu_ps(z + r * D + h * 32, o0); _mm512_storeu_ps(z + r * D + h * 32 + 16, o1); }
        tob16(z, hq, N * D); mul(&l[2], hq, y, N); for (long i = 0; i < N * D; i += 16) _mm512_store_ps(x + i, _mm512_add_ps(_mm512_load_ps(x + i), _mm512_load_ps(y + i)));
        norm16(x, hq, N, 3 * b + 2); mul(&l[3], hq, z, N); relu16(z, hq, N * 512); mul(&l[4], hq, y, N); for (long i = 0; i < N * D; i += 16) _mm512_store_ps(x + i, _mm512_add_ps(_mm512_load_ps(x + i), _mm512_load_ps(y + i))); }
    for (long r = 0; r < n; r++) { f32 e[32]; const f32 *p = x + r * D;
        for (int i = 0; i < 32; i++) { __m512 s = zero; for (int j = 0; j < D; j += 16) s = _mm512_fmadd_ps(_mm512_loadu_ps(EMBW + i * D + j), _mm512_max_ps(_mm512_loadu_ps(p + j), zero), s); e[i] = _mm512_reduce_add_ps(s) + EMBB[i]; }
        __m512 e0 = _mm512_loadu_ps(e), e1 = _mm512_loadu_ps(e + 16);
        for (int a = 0; a < 90; a++) out[r * 90 + a] = _mm512_reduce_add_ps(_mm512_fmadd_ps(e0, _mm512_loadu_ps(ACT + a * 32), _mm512_mul_ps(e1, _mm512_loadu_ps(ACT + a * 32 + 16)))); }
}
void net_run(const f32 *q, const f32 *kv, int n, int E, f32 *out) { tiles(); for (int i = 0; i < n; i += 32) chunk(q + (long)i * 32, kv + (long)i * E * 24, n - i < 32 ? n - i : 32, E, out + (long)i * 90); _tile_release(); }

// What Nexto sees. pads n x 34 (1 = available), padpos 34 x 3, ball n x 9 (pos vel spin), car n x P x 19 (pos vel forward up spin boost demoed ground flip), first half of P is blue.
// prev n x P x 8. q: (n*P) x 32, kv: (n*P) x (P+35) x 24, row order: arena then player.
void obs(const f32 *pads, const f32 *padpos, const f32 *ball, const f32 *car, const f32 *prev, int n, int P, f32 *q, f32 *kv) {
    const int E = P + 35; memset(kv, 0, 4L * n * P * E * 24); const f32 S = 1.f / 2300, W = 1.f / 5.5f;
    for (int i = 0; i < n; i++) for (int me = 0; me < P; me++) {
        f32 *o = kv + ((long)(i * P + me)) * E * 24, *Q = q + ((long)(i * P + me)) * 32; const int team = me >= P / 2; const f32 s = team ? -1 : 1;
        for (int p = 0; p < P; p++) { f32 *v = o + p * 24; const f32 *c = car + ((long)i * P + p) * 19; v[(p >= P / 2) == team ? 1 : 2] = 1;
            for (int j = 0; j < 5; j++) { const f32 g = j < 2 ? S : j == 4 ? W : 1; v[5 + 3 * j] = c[3 * j] * s * g; v[6 + 3 * j] = c[3 * j + 1] * s * g; v[7 + 3 * j] = c[3 * j + 2] * g; }
            memcpy(v + 20, c + 15, 16); }
        o[me * 24] = 1;
        f32 *v = o + P * 24; const f32 *b = ball + i * 9; v[3] = 1; for (int a = 0; a < 3; a++) { const f32 t = a < 2 ? s : 1; v[5 + a] = b[a] * t * S; v[8 + a] = b[3 + a] * t * S; v[17 + a] = b[6 + a] * t * W; }
        for (int p = 0; p < 34; p++) { v = o + (P + 1 + p) * 24; v[4] = 1; v[5] = padpos[3 * p] * s * S; v[6] = padpos[3 * p + 1] * s * S; v[7] = padpos[3 * p + 2] * S; v[20] = padpos[3 * p + 2] > 72 ? 1.f : .12f; v[21] = pads[i * 34 + p]; }
        memcpy(Q, o + me * 24, 96); memcpy(Q + 24, prev + ((long)i * P + me) * 8, 32);
        const f32 fx = Q[11], fy = Q[12], r = sqrtf(fx * fx + fy * fy), C = r > 0 ? fy / r : 1, Z = r > 0 ? fx / r : 0;     // cos and sin of atan2(fx, fy)
        for (int e = 0; e < E; e++) { v = o + e * 24; v[5] -= Q[5]; v[6] -= Q[6]; v[7] -= Q[7]; for (int j = 5; j < 20; j += 3) { const f32 x = v[j], y = v[j + 1]; v[j] = C * x - Z * y; v[j + 1] = Z * x + C * y; } } } }
