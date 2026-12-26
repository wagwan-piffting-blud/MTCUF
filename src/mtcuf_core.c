#define MTCUF_BUILD
#define _CRT_SECURE_NO_WARNINGS
#if !defined(_WIN32)
#define _FILE_OFFSET_BITS 64
#endif
#include "mtcuf.h"

#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#define _fseeki64 fseeko
#define _ftelli64 ftello
#endif

int gpu_open(const float *tom, long long n, const int *ust, const int *udu, int nunits, char *err, int errlen);
void gpu_close(void);
int gpu_evidence(const float *obs, long long n_obs, int ntask, const int *unit, const long long *w0, const int *nlag,
                 const float *sign, int mode, const long long *off, float *out, char *err, int errlen);
int gpu_evidence_span(const float *obs, long long n_obs, int ntask, const long long *sst, const int *slen,
                      const int *srev, const long long *w0, const int *nlag, const float *sign, int mode,
                      const long long *off, float *out, char *err, int errlen);

#define WARM 16000
#define CHUNK (1 << 20)

static char g_err[512];
static double g_sos[8 * 6];
static int g_nsec;
static int g_nunits;
static int *g_ust;
static int *g_udu;

MT_API const char *mt_error(void)
{
    return g_err;
}

MT_API int mt_nunits(void)
{
    return g_nunits;
}

/* one direction of the SOS cascade over x[a, b) with zero state started at w (w <= a forward, w >= b backward) */
static void sos_span(const float *x, float *y, long long n, long long a, long long b, int backward)
{
    double z[8][2];
    memset(z, 0, sizeof(z));
    long long i0 = backward ? (b + WARM < n ? b + WARM : n) - 1 : (a > WARM ? a - WARM : 0);
    long long i1 = backward ? a - 1 : b;
    long long step = backward ? -1 : 1;
    for (long long i = i0; i != i1; i += step) {
        double v = x[i];
        for (int s = 0; s < g_nsec; s++) {
            const double *c = g_sos + 6 * s;
            double o = c[0] * v + z[s][0];
            z[s][0] = c[1] * v - c[4] * o + z[s][1];
            z[s][1] = c[2] * v - c[5] * o;
            v = o;
        }
        if (i >= a && i < b) {
            y[i] = (float)v;
        }
    }
}

static void filt_pass(const float *x, float *y, long long n, int backward)
{
    int nch = (int)((n + CHUNK - 1) / CHUNK);
    int c;
#pragma omp parallel for schedule(dynamic)
    for (c = 0; c < nch; c++) {
        long long a = (long long)c * CHUNK;
        long long b = a + CHUNK < n ? a + CHUNK : n;
        sos_span(x, y, n, a, b, backward);
    }
}

MT_API void mt_bandpass(const float *x, int n, float *y)
{
    float *t = (float *)malloc(sizeof(float) * (size_t)n);
    if (!t) {
        return;
    }
    filt_pass(x, t, n, 0);
    filt_pass(t, y, n, 1);
    free(t);
}

static float *read_all(const char *path, long long *bytes)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        return NULL;
    }
    _fseeki64(f, 0, SEEK_END);
    long long n = _ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
    float *buf = (float *)malloc((size_t)n);
    if (buf && fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf);
        buf = NULL;
    }
    fclose(f);
    *bytes = n;
    return buf;
}

static int read_units(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(g_err, sizeof(g_err), "cannot open %s", path);
        return -1;
    }
    char magic[4];
    int n = 0, nlab = 0, lablen = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "MTU1", 4) || fread(&n, 4, 1, f) != 1 ||
        fread(&nlab, 4, 1, f) != 1 || fread(&lablen, 4, 1, f) != 1) {
        fclose(f);
        snprintf(g_err, sizeof(g_err), "bad units file %s", path);
        return -1;
    }
    _fseeki64(f, lablen, SEEK_CUR);
    g_ust = (int *)malloc(sizeof(int) * (size_t)n);
    g_udu = (int *)malloc(sizeof(int) * (size_t)n);
    if (!g_ust || !g_udu || fread(g_ust, 4, (size_t)n, f) != (size_t)n || fread(g_udu, 4, (size_t)n, f) != (size_t)n) {
        fclose(f);
        snprintf(g_err, sizeof(g_err), "short units file %s", path);
        return -1;
    }
    fclose(f);
    g_nunits = n;
    return 0;
}

MT_API int mt_set_filter(const double *sos, int nsec)
{
    if (nsec < 1 || nsec > 8) {
        snprintf(g_err, sizeof(g_err), "nsec %d out of range", nsec);
        return -1;
    }
    memcpy(g_sos, sos, sizeof(double) * 6 * (size_t)nsec);
    g_nsec = nsec;
    for (int s = 0; s < nsec; s++) {
        double a0 = g_sos[6 * s + 3];
        for (int j = 0; j < 6; j++) {
            g_sos[6 * s + j] /= a0;
        }
    }
    return 0;
}

/* filtered: the file already holds mt_bandpass's output for the voice (written once by mtcuf.engine.write_filtered),
   so loading is reading and uploading */
static int open_impl(const char *f32, const char *units_bin, const double *sos, int nsec, int filtered)
{
    if (mt_set_filter(sos, nsec)) {
        return -1;
    }
    if (read_units(units_bin)) {
        return -1;
    }
    long long bytes = 0;
    float *x = read_all(f32, &bytes);
    if (!x) {
        snprintf(g_err, sizeof(g_err), "cannot read %s", f32);
        return -1;
    }
    long long n = bytes / 4;
    if (filtered) {
        int rc = gpu_open(x, n, g_ust, g_udu, g_nunits, g_err, sizeof(g_err));
        free(x);
        return rc;
    }
    float *t = (float *)malloc(sizeof(float) * (size_t)n);
    float *y = (float *)malloc(sizeof(float) * (size_t)n);
    if (!t || !y) {
        snprintf(g_err, sizeof(g_err), "out of memory");
        return -1;
    }
    filt_pass(x, t, n, 0);
    filt_pass(t, y, n, 1);
    free(x);
    free(t);
    int rc = gpu_open(y, n, g_ust, g_udu, g_nunits, g_err, sizeof(g_err));
    free(y);
    return rc;
}

MT_API int mt_open(const char *tom8_f32, const char *units_bin, const double *sos, int nsec)
{
    return open_impl(tom8_f32, units_bin, sos, nsec, 0);
}

MT_API int mt_open_filtered(const char *tom8_bp_f32, const char *units_bin, const double *sos, int nsec)
{
    return open_impl(tom8_bp_f32, units_bin, sos, nsec, 1);
}

MT_API void mt_close(void)
{
    gpu_close();
    free(g_ust);
    free(g_udu);
    g_ust = g_udu = NULL;
    g_nunits = 0;
}

MT_API int mt_evidence(const float *obs, long long n_obs, int ntask, const int *unit, const long long *w0,
                       const int *nlag, const float *sign, int mode, const long long *off, float *out)
{
    for (int i = 0; i < ntask; i++) {
        if (unit[i] < 0 || unit[i] >= g_nunits) {
            snprintf(g_err, sizeof(g_err), "task %d: bad unit %d", i, unit[i]);
            return -1;
        }
    }
    return gpu_evidence(obs, n_obs, ntask, unit, w0, nlag, sign, mode, off, out, g_err, sizeof(g_err));
}

/* present when mt_evidence takes mode 2: the max for sign and for -sign in one pass, out[i] and out[ntask + i] */
MT_API int mt_evidence_both_signs(void)
{
    return 1;
}

int gpu_maxima_tc(const float *obs, long long n_obs, int ntask, const int *unit, float *out, char *err, int errlen);

/* mt_evidence mode 2 over every lag of the clip (w0 0, nlag n_obs - L + 1, sign +1) on the tensor cores: FP16 in, so
   close to but not the same bits as mt_evidence (gpu_maxima_tc) */
MT_API int mt_maxima_tc(const float *obs, long long n_obs, int ntask, const int *unit, float *out)
{
    for (int i = 0; i < ntask; i++) {
        if (unit[i] < 0 || unit[i] >= g_nunits) {
            snprintf(g_err, sizeof(g_err), "task %d: bad unit %d", i, unit[i]);
            return -1;
        }
    }
    return gpu_maxima_tc(obs, n_obs, ntask, unit, out, g_err, sizeof(g_err));
}

MT_API int mt_evidence_span(const float *obs, long long n_obs, int ntask, const long long *sst, const int *slen,
                            const int *srev, const long long *w0, const int *nlag, const float *sign, int mode,
                            const long long *off, float *out)
{
    return gpu_evidence_span(obs, n_obs, ntask, sst, slen, srev, w0, nlag, sign, mode, off, out, g_err,
                             sizeof(g_err));
}

int gpu_frame(const float *obs, long long n_obs, int ntask, const int *unit, const long long *t0, const int *nf,
              const int *nq, const float *sign, const long long *eoff, int hop, int win, int hoff, float *out,
              char *err, int errlen);

MT_API int mt_frame_evidence(const float *obs, long long n_obs, int ntask, const int *unit, const long long *t0,
                             const int *nf, const int *nq, const float *sign, const long long *eoff, int hop, int win,
                             float *out)
{
    for (int i = 0; i < ntask; i++) {
        if (unit[i] < 0 || unit[i] >= g_nunits) {
            snprintf(g_err, sizeof(g_err), "task %d: bad unit %d", i, unit[i]);
            return -1;
        }
    }
    if (win < 8 || win > 4096) {
        snprintf(g_err, sizeof(g_err), "win %d out of range", win);
        return -1;
    }
    return gpu_frame(obs, n_obs, ntask, unit, t0, nf, nq, sign, eoff, hop, win, (80 - win) / 2, out, g_err,
                     sizeof(g_err));
}

int gpu_frame_max(const float *obs, long long n_obs, int ntask, const int *unit, const long long *t0, const int *nf,
                  const int *nq, const float *sign, int hop, int win, int hoff, float *out, char *err, int errlen);

MT_API int mt_frame_max(const float *obs, long long n_obs, int ntask, const int *unit, const long long *t0,
                        const int *nf, const int *nq, const float *sign, int hop, int win, float *out)
{
    for (int i = 0; i < ntask; i++) {
        if (unit[i] < 0 || unit[i] >= g_nunits) {
            snprintf(g_err, sizeof(g_err), "task %d: bad unit %d", i, unit[i]);
            return -1;
        }
    }
    if (win < 8 || win > 4096) {
        snprintf(g_err, sizeof(g_err), "win %d out of range", win);
        return -1;
    }
    return gpu_frame_max(obs, n_obs, ntask, unit, t0, nf, nq, sign, hop, win, (80 - win) / 2, out, g_err,
                         sizeof(g_err));
}

static int g_threads;

MT_API void mt_set_threads(int n)
{
    g_threads = n;
}

static int nthreads(void)
{
    return g_threads > 0 ? g_threads : omp_get_max_threads();
}

/* mx[y] = max of x over [q - h, q + h] within [0, n) for q = qlo + y (y < nq); ag[y] = first index reaching it, -1 if
   the window is empty or holds only MT_NEG. Monotonic deque (dq: n ints), O(n + nq) for any h; identical to the naive
   strict-greater scan. */
static void slide_max(const float *x, int n, int qlo, int nq, int h, float *mx, int *ag, int *dq)
{
    int head = 0, tail = 0, nx = 0;
    for (int y = 0; y < nq; y++) {
        int q = qlo + y;
        int hi = q + h >= n ? n - 1 : q + h;
        for (; nx <= hi; nx++) {
            while (tail > head && x[dq[tail - 1]] < x[nx]) {
                tail--;
            }
            dq[tail++] = nx;
        }
        while (head < tail && dq[head] < q - h) {
            head++;
        }
        float b = head < tail ? x[dq[head]] : MT_NEG;
        mx[y] = b > MT_NEG ? b : MT_NEG;
        ag[y] = b > MT_NEG ? dq[head] : -1;
    }
}

/* evidence access: dense (soff == NULL, option o at S + o * R) or sparse windows */
typedef struct {
    const float *S;
    const long long *soff;
    const int *sr0;
    const int *slen;
} evsrc;

/* option o may start at p in [plo, plo + n) (ends p + dur); its per-window data lives at offset w */
typedef struct {
    int plo, n;
    long long w;
} win_t;

typedef struct {
    int P, R, D, Dc, s_lo, s_hi;
    const int *nopt, *dur, *pred;
    float beta;
    evsrc ev;
    int *base;
    win_t *win;
    long long W, maxlw;
    long long *lw;
    int maxn;
} dctx;

/* option o of layer k in v: all layers kept (half == 0), or two rolling layer buffers of half floats each */
static float *vrow(const dctx *c, float *v, long long half, int k, int o)
{
    return half ? v + (k & 1) * half + (c->win[o].w - c->lw[k]) : v + c->win[o].w;
}

static void ctx_init(dctx *c, int P, const int *nopt, evsrc ev, int R, const int *dur, const int *pred, int s_lo,
                     int s_hi, int D, int Dc, float beta)
{
    c->P = P;
    c->nopt = nopt;
    c->ev = ev;
    c->R = R;
    c->dur = dur;
    c->pred = pred;
    c->s_lo = s_lo;
    c->s_hi = s_hi;
    c->D = D;
    c->Dc = Dc;
    c->beta = beta;
    c->base = (int *)malloc(sizeof(int) * (size_t)P);
    int tot = 0;
    for (int k = 0; k < P; k++) {
        c->base[k] = tot;
        tot += nopt[k];
    }
    c->win = (win_t *)malloc(sizeof(win_t) * (size_t)(tot > 0 ? tot : 1));
    c->W = 0;
    c->maxn = 0;
    c->maxlw = 1;
    c->lw = (long long *)malloc(sizeof(long long) * (size_t)(P + 1));
    for (int k = 0; k < P; k++) {
        c->lw[k] = c->W;
        for (int j = 0; j < nopt[k]; j++) {
            int o = c->base[k] + j;
            int plo = 0, phi = R;
            if (ev.soff) {
                plo = ev.sr0[o] > 0 ? ev.sr0[o] : 0;
                phi = ev.sr0[o] + ev.slen[o] < R ? ev.sr0[o] + ev.slen[o] : R;
            }
            if (phi > R - dur[o]) {
                phi = R - dur[o];
            }
            if (k == 0) {
                plo = plo > s_lo ? plo : s_lo;
                phi = phi < s_hi + 1 ? phi : s_hi + 1;
            }
            c->win[o].plo = plo;
            c->win[o].n = phi > plo ? phi - plo : 0;
            c->win[o].w = c->W;
            c->W += c->win[o].n;
            if (c->win[o].n > c->maxn) {
                c->maxn = c->win[o].n;
            }
        }
        if (c->W - c->lw[k] > c->maxlw) {
            c->maxlw = c->W - c->lw[k];
        }
    }
    c->lw[P] = c->W;
}

static void ctx_free(dctx *c)
{
    free(c->base);
    free(c->win);
    free(c->lw);
}

static float evat(const dctx *c, int o, int p)
{
    if (c->ev.soff) {
        return c->ev.S[c->ev.soff[o] - c->ev.sr0[o] + p];
    }
    return c->ev.S[(long long)o * c->R + p];
}

/* Forward pass. vrow(o)[x] = best score of a path whose option o ends at plo + x + dur[o] (every layer kept in v when
   half == 0, else two rolling layers); bopt/bt (may be NULL) are the back-pointers. Non-contiguous joins slip +-D;
   contiguous u -> u+1 joins slip +-Dc (exact when Dc = 0) and earn beta. Option (fk, fi) is forbidden. Returns the best
   final score; its option and end time in *bj, *be. */
static double forward(const dctx *c, int fk, int fi, float *v, long long half, short *bopt, int *bt, int threads,
                      int *bj, int *be)
{
    int R = c->R, D = c->D, Dc = c->Dc, P = c->P;
    float beta = c->beta;
    float *best = (float *)malloc(sizeof(float) * (size_t)R);
    int *am = (int *)malloc(sizeof(int) * (size_t)R);
    float *bs = (float *)malloc(sizeof(float) * (size_t)R);
    int *bst = (int *)malloc(sizeof(int) * (size_t)R);
    int *dq = (int *)malloc(sizeof(int) * (size_t)(R + 1));
    float *pm = NULL;
    int *pa = NULL;
    long long *pmo = NULL;
    int j, i;
    for (int k = 0; k < P; k++) {
        int nk = c->nopt[k], b0 = c->base[k];
        int np = k > 0 ? c->nopt[k - 1] : 0, pb = k > 0 ? c->base[k - 1] : 0;
        if (k > 0) {
            for (int t = 0; t < R; t++) {
                best[t] = MT_NEG;
                am[t] = -1;
            }
            for (i = 0; i < np; i++) {
                const win_t *wi = &c->win[pb + i];
                const float *vi = vrow(c, v, half, k - 1, pb + i);
                int e0 = wi->plo + c->dur[pb + i];
                for (int x = 0; x < wi->n; x++) {
                    if (vi[x] > best[e0 + x]) {
                        best[e0 + x] = vi[x];
                        am[e0 + x] = i;
                    }
                }
            }
            slide_max(best, R, 0, R, D, bs, bst, dq);
            if (Dc > 0) {
                pmo = (long long *)realloc(pmo, sizeof(long long) * (size_t)(np > 0 ? np : 1));
                for (i = 0; i < np; i++) {
                    pmo[i] = -1;
                }
                long long ptot = 0;
                for (j = 0; j < nk; j++) {
                    int pj = c->pred[b0 + j];
                    if (pj >= 0 && pmo[pj] < 0) {
                        pmo[pj] = ptot;
                        ptot += c->win[pb + pj].n + 2 * Dc;
                    }
                }
                pm = (float *)realloc(pm, sizeof(float) * (size_t)(ptot > 0 ? ptot : 1));
                pa = (int *)realloc(pa, sizeof(int) * (size_t)(ptot > 0 ? ptot : 1));
#pragma omp parallel num_threads(threads) if (threads > 1)
                {
                    int *dqp = (int *)malloc(sizeof(int) * (size_t)(c->maxn + 1));
#pragma omp for schedule(dynamic)
                    for (i = 0; i < np; i++) {
                        if (pmo[i] < 0) {
                            continue;
                        }
                        const win_t *wi = &c->win[pb + i];
                        int e0 = wi->plo + c->dur[pb + i];
                        float *m = pm + pmo[i];
                        int *a = pa + pmo[i];
                        slide_max(vrow(c, v, half, k - 1, pb + i), wi->n, -Dc, wi->n + 2 * Dc, Dc, m, a, dqp);
                        for (int y = 0; y < wi->n + 2 * Dc; y++) {
                            a[y] = a[y] >= 0 ? e0 + a[y] : -1;
                        }
                    }
                    free(dqp);
                }
            }
        }
#pragma omp parallel for schedule(dynamic) num_threads(threads) if (threads > 1)
        for (j = 0; j < nk; j++) {
            int o = b0 + j;
            const win_t *wo = &c->win[o];
            float *vo = vrow(c, v, half, k, o);
            if (k == fk && j == fi) {
                for (int x = 0; x < wo->n; x++) {
                    vo[x] = MT_NEG;
                }
                continue;
            }
            int pj = k > 0 ? c->pred[o] : -1;
            const win_t *wp = pj >= 0 ? &c->win[pb + pj] : NULL;
            const float *vp = wp ? vrow(c, v, half, k - 1, pb + pj) : NULL;
            int e0p = wp ? wp->plo + c->dur[pb + pj] : 0;
            const float *eo = &c->ev.S[c->ev.soff ? c->ev.soff[o] - c->ev.sr0[o] : (long long)o * R];
            for (int x = 0; x < wo->n; x++) {
                int p = wo->plo + x;
                float cand;
                int so = -1, sp = -1;
                if (k == 0) {
                    cand = 0.0f;
                } else {
                    cand = bs[p];
                    sp = bst[p];
                    so = sp >= 0 ? am[sp] : -1;
                    if (wp) {
                        float cv = MT_NEG;
                        int ct = -1;
                        if (Dc > 0) {
                            long long y = (long long)p - (e0p - Dc);
                            if (pmo[pj] >= 0 && y >= 0 && y < wp->n + 2 * Dc) {
                                cv = pm[pmo[pj] + y];
                                ct = pa[pmo[pj] + y];
                            }
                        } else {
                            int y = p - e0p;
                            if (y >= 0 && y < wp->n) {
                                cv = vp[y];
                                ct = p;
                            }
                        }
                        if (cv > MT_NEG / 2 && cv + beta > cand) {
                            cand = cv + beta;
                            so = pj;
                            sp = ct;
                        }
                    }
                }
                float e = eo[p];
                if (cand <= MT_NEG / 2 || e <= MT_NEG / 2) {
                    vo[x] = MT_NEG;
                    continue;
                }
                vo[x] = cand + e;
                if (bopt) {
                    bopt[wo->w + x] = (short)so;
                    bt[wo->w + x] = sp;
                }
            }
        }
    }
    double score = MT_NEG;
    *bj = -1;
    *be = -1;
    for (j = 0; j < c->nopt[P - 1]; j++) {
        int o = c->base[P - 1] + j;
        const win_t *wo = &c->win[o];
        const float *vo = vrow(c, v, half, P - 1, o);
        for (int x = 0; x < wo->n; x++) {
            if (vo[x] > score) {
                score = vo[x];
                *bj = j;
                *be = wo->plo + x + c->dur[o];
            }
        }
    }
    free(best);
    free(am);
    free(bs);
    free(bst);
    free(dq);
    free(pm);
    free(pa);
    free(pmo);
    return score;
}

static double decode_impl(int P, const int *nopt, evsrc ev, int R, const int *dur, const int *pred, int s_lo,
                          int s_hi, int D, int Dc, float beta, int fk, int fi, int *seq, int *tst, int threads)
{
    dctx c;
    ctx_init(&c, P, nopt, ev, R, dur, pred, s_lo, s_hi, D, Dc, beta);
    size_t W = (size_t)(c.W > 0 ? c.W : 1);
    float *v = (float *)malloc(sizeof(float) * 2 * (size_t)c.maxlw);
    short *bopt = seq ? (short *)malloc(sizeof(short) * W) : NULL;
    int *bt = seq ? (int *)malloc(sizeof(int) * W) : NULL;
    int bj, be;
    double score = forward(&c, fk, fi, v, c.maxlw, bopt, bt, threads, &bj, &be);
    if (seq && bj >= 0 && score > MT_NEG / 2) {
        int j = bj, t = be;
        seq[P - 1] = j;
        for (int k = P - 1; k > 0; k--) {
            int o = c.base[k] + j;
            long long ix = c.win[o].w + (t - dur[o] - c.win[o].plo);
            if (tst) {
                tst[k] = t - dur[o];
            }
            seq[k - 1] = bopt[ix];
            t = bt[ix];
            j = seq[k - 1];
        }
        if (tst) {
            tst[0] = t - dur[c.base[0] + j];
        }
    } else if (seq) {
        for (int k = 0; k < P; k++) {
            seq[k] = -1;
            if (tst) {
                tst[k] = -1;
            }
        }
        score = MT_NEG;
    }
    free(v);
    free(bopt);
    free(bt);
    ctx_free(&c);
    return score;
}

/* conf[k] = score(best) - score(best path avoiding option seq[k] at layer k). Every path uses exactly one option per
   layer, so that is the best "through" score of the other options: forward v + backward B, one pass each way. */
static void confidence_impl(int P, const int *nopt, evsrc ev, int R, const int *dur, const int *pred, int s_lo,
                            int s_hi, int D, int Dc, float beta, const int *seq, double *conf, double *thr, int threads)
{
    dctx c;
    ctx_init(&c, P, nopt, ev, R, dur, pred, s_lo, s_hi, D, Dc, beta);
    size_t W = (size_t)(c.W > 0 ? c.W : 1);
    float *v = (float *)malloc(sizeof(float) * W);
    float *B = (float *)malloc(sizeof(float) * W);
    float *G = (float *)malloc(sizeof(float) * W);
    float *gb = (float *)malloc(sizeof(float) * (size_t)R);
    float *gs = (float *)malloc(sizeof(float) * (size_t)R);
    int *gi = (int *)malloc(sizeof(int) * (size_t)R);
    int *dq = (int *)malloc(sizeof(int) * (size_t)(R + 1));
    float *tm = (float *)malloc(sizeof(float) * (size_t)(c.maxn + 2 * Dc + 1));
    int *ti = (int *)malloc(sizeof(int) * (size_t)(c.maxn + 2 * Dc + 1));
    int bj, be, j, i;
    double full = forward(&c, -1, -1, v, 0, NULL, NULL, threads, &bj, &be);
    for (j = 0; j < nopt[P - 1]; j++) {
        const win_t *wo = &c.win[c.base[P - 1] + j];
        for (int x = 0; x < wo->n; x++) {
            B[wo->w + x] = 0.0f;
        }
    }
    for (int k = P - 2; k >= 0; k--) {
        int b0 = c.base[k], b1 = c.base[k + 1], nk = nopt[k], n1 = nopt[k + 1];
#pragma omp parallel for schedule(dynamic) num_threads(threads) if (threads > 1)
        for (j = 0; j < n1; j++) {
            const win_t *wj = &c.win[b1 + j];
            for (int x = 0; x < wj->n; x++) {
                float e = evat(&c, b1 + j, wj->plo + x), b = B[wj->w + x];
                G[wj->w + x] = e > MT_NEG / 2 && b > MT_NEG / 2 ? e + b : MT_NEG;
            }
        }
        for (int t = 0; t < R; t++) {
            gb[t] = MT_NEG;
        }
        for (j = 0; j < n1; j++) {
            const win_t *wj = &c.win[b1 + j];
            for (int x = 0; x < wj->n; x++) {
                if (G[wj->w + x] > gb[wj->plo + x]) {
                    gb[wj->plo + x] = G[wj->w + x];
                }
            }
        }
        slide_max(gb, R, 0, R, D, gs, gi, dq);
#pragma omp parallel for schedule(dynamic) num_threads(threads) if (threads > 1)
        for (i = 0; i < nk; i++) {
            const win_t *wi = &c.win[b0 + i];
            int e0 = wi->plo + dur[b0 + i];
            for (int x = 0; x < wi->n; x++) {
                B[wi->w + x] = gs[e0 + x];
            }
        }
        for (j = 0; j < n1; j++) {
            int pj = pred[b1 + j];
            if (pj < 0) {
                continue;
            }
            const win_t *wj = &c.win[b1 + j], *wi = &c.win[b0 + pj];
            int e0 = wi->plo + dur[b0 + pj];
            if (Dc > 0) {
                slide_max(G + wj->w, wj->n, -Dc, wj->n + 2 * Dc, Dc, tm, ti, dq);
            }
            for (int x = 0; x < wi->n; x++) {
                int y = e0 + x - wj->plo + Dc;
                float g = MT_NEG;
                if (Dc > 0 && y >= 0 && y < wj->n + 2 * Dc) {
                    g = tm[y];
                } else if (Dc == 0 && y >= 0 && y < wj->n) {
                    g = G[wj->w + y];
                }
                if (g > MT_NEG / 2 && g + beta > B[wi->w + x]) {
                    B[wi->w + x] = g + beta;
                }
            }
        }
    }
    for (int k = 0; k < P; k++) {
        double alt = MT_NEG;
        for (j = 0; j < nopt[k]; j++) {
            if (j == seq[k] && !thr) {
                continue;
            }
            double t = MT_NEG;
            const win_t *wo = &c.win[c.base[k] + j];
            for (int x = 0; x < wo->n; x++) {
                float a = v[wo->w + x], b = B[wo->w + x];
                if (a > MT_NEG / 2 && b > MT_NEG / 2 && (double)a + b > t) {
                    t = (double)a + b;
                }
            }
            if (thr) {
                thr[c.base[k] + j] = t;
            }
            if (j != seq[k] && t > alt) {
                alt = t;
            }
        }
        conf[k] = alt <= MT_NEG / 2 ? 99.0 : (full - alt > 0.0 ? full - alt : 0.0);
    }
    free(v);
    free(B);
    free(G);
    free(gb);
    free(gs);
    free(gi);
    free(dq);
    free(tm);
    free(ti);
    ctx_free(&c);
}

MT_API double mt_decode(int P, const int *nopt, const float *S, int R, const int *dur, const int *pred, int s_lo,
                        int s_hi, int D, float beta, int fk, int fi, int *seq)
{
    evsrc ev = {S, NULL, NULL, NULL};
    return decode_impl(P, nopt, ev, R, dur, pred, s_lo, s_hi, D, 0, beta, fk, fi, seq, NULL, nthreads());
}

MT_API void mt_confidence(int P, const int *nopt, const float *S, int R, const int *dur, const int *pred, int s_lo,
                          int s_hi, int D, float beta, const int *seq, double *conf)
{
    evsrc ev = {S, NULL, NULL, NULL};
    confidence_impl(P, nopt, ev, R, dur, pred, s_lo, s_hi, D, 0, beta, seq, conf, NULL, nthreads());
}

MT_API double mt_decode_sparse(int P, const int *nopt, const float *maps, const long long *soff, const int *sr0,
                               const int *slen, int R, const int *dur, const int *pred, int s_lo, int s_hi, int D,
                               int Dc, float beta, int fk, int fi, int *seq)
{
    evsrc ev = {maps, soff, sr0, slen};
    return decode_impl(P, nopt, ev, R, dur, pred, s_lo, s_hi, D, Dc, beta, fk, fi, seq, NULL, nthreads());
}

MT_API double mt_decode_sparse_t(int P, const int *nopt, const float *maps, const long long *soff, const int *sr0,
                                 const int *slen, int R, const int *dur, const int *pred, int s_lo, int s_hi, int D,
                                 int Dc, float beta, int *seq, int *tst)
{
    evsrc ev = {maps, soff, sr0, slen};
    return decode_impl(P, nopt, ev, R, dur, pred, s_lo, s_hi, D, Dc, beta, -1, -1, seq, tst, nthreads());
}

MT_API void mt_confidence_sparse(int P, const int *nopt, const float *maps, const long long *soff, const int *sr0,
                                 const int *slen, int R, const int *dur, const int *pred, int s_lo, int s_hi, int D,
                                 int Dc, float beta, const int *seq, double *conf)
{
    evsrc ev = {maps, soff, sr0, slen};
    confidence_impl(P, nopt, ev, R, dur, pred, s_lo, s_hi, D, Dc, beta, seq, conf, NULL, nthreads());
}

MT_API void mt_through_sparse(int P, const int *nopt, const float *maps, const long long *soff, const int *sr0,
                              const int *slen, int R, const int *dur, const int *pred, int s_lo, int s_hi, int D,
                              int Dc, float beta, const int *seq, double *conf, double *thr)
{
    evsrc ev = {maps, soff, sr0, slen};
    confidence_impl(P, nopt, ev, R, dur, pred, s_lo, s_hi, D, Dc, beta, seq, conf, thr, nthreads());
}
