/* WSOLA frame tracker: Viterbi over (layer j, option g, frame-start offset q = 2*qi inside the option's unit) per
   output frame k. Within an option q advances by d in [dmin, dmax] (step 2) per frame, d = hop free, other d cost pen;
   leaving option g (q + d >= 2*nq_g) enters an option of the next layer at q' = q + d - 2*nq_g (< 2*nq'), with bonus
   beta when it is the u -> u+1 contiguous successor (pred). Layer 0 may start at any active frame and offset; the path
   may end anywhere in the last layer. Emissions are dense per option over its active frames [ka, ka + nf). */
#define MTCUF_BUILD
#include "mtcuf.h"

#include <float.h>
#include <omp.h>
#include <stdlib.h>
#include <string.h>

#define NEG (-1e30f)
#define ENTRY_BIT (1 << 30)

/* mx[i] = max(A[lo_i .. hi_i]) with lo_i = i + c0, hi_i = i + c1 clamped to [0, n); am = argmax (-1 if empty) */
static void slide_max(const float *A, int n, int m, int c0, int c1, float *mx, int *am, int *dq)
{
    int head = 0, tail = 0, next = 0;
    for (int i = 0; i < m; i++) {
        int lo = i + c0, hi = i + c1;
        if (hi > n - 1) {
            hi = n - 1;
        }
        if (next < lo) {
            next = lo < 0 ? 0 : lo;
        }
        while (next <= hi) {
            if (next >= 0) {
                while (tail > head && A[dq[tail - 1]] <= A[next]) {
                    tail--;
                }
                dq[tail++] = next;
            }
            next++;
        }
        while (tail > head && dq[head] < lo) {
            head++;
        }
        if (tail > head && A[dq[head]] > NEG / 2) {
            mx[i] = A[dq[head]];
            am[i] = dq[head];
        } else {
            mx[i] = NEG;
            am[i] = -1;
        }
    }
}

typedef struct {
    int P, K, G, R, hc, lo, hi, maxq;
    const int *nopt, *nq, *ka, *nf, *pred;
    const long long *eoff;
    const float *E;
    float pen, beta;
    int *first;   /* first global option of each layer, P + 1 */
} fprob_t;

/* one Viterbi pass; option fg (global) forbidden when >= 0; bp (size sum nf*nq) and bpoff may be NULL (score only).
   Returns the best final score and the end state. */
static double frame_pass(const fprob_t *p, int fg, int *bp, const long long *bpoff, int *ek, int *eg, int *eq,
                         float *Fs)
{
    int G = p->G, R = p->R, maxq = p->maxq;
    long long *voff = (long long *)malloc(sizeof(long long) * (G + 1));
    voff[0] = 0;
    for (int g = 0; g < G; g++) {
        voff[g + 1] = voff[g] + p->nq[g];
    }
    float *Vp = (float *)malloc(sizeof(float) * voff[G]);
    float *Vc = (float *)malloc(sizeof(float) * voff[G]);
    float *X = (float *)malloc(sizeof(float) * (size_t)G * R);
    int *Xa = (int *)malloc(sizeof(int) * (size_t)G * R);
    float *Xb = (float *)malloc(sizeof(float) * R);
    int *Xbg = (int *)malloc(sizeof(int) * R);
    int buf = maxq + R + 8;
    float *mx = (float *)malloc(sizeof(float) * buf);
    int *am = (int *)malloc(sizeof(int) * buf);
    int *dq = (int *)malloc(sizeof(int) * (maxq + 2 * (p->hi - p->lo) + R + 16));
    for (long long t = 0; t < voff[G]; t++) {
        Vp[t] = NEG;
    }
    double best = NEG;
    *ek = *eg = *eq = -1;
    for (int k = 0; k < p->K; k++) {
        for (int j = 0; j < p->P; j++) {
            int g0 = p->first[j], g1 = p->first[j + 1];
            if (j > 0) {
                int h0 = p->first[j - 1], h1 = p->first[j];
                for (int r = 0; r < R; r++) {
                    Xb[r] = NEG;
                    Xbg[r] = -1;
                }
                for (int h = h0; h < h1; h++) {
                    float *x = X + (size_t)(h - h0) * R;
                    int *xa = Xa + (size_t)(h - h0) * R;
                    int n = p->nq[h];
                    const float *A = Vp + voff[h];
                    if (k - 1 < p->ka[h] || k - 1 >= p->ka[h] + p->nf[h] || h == fg) {
                        for (int r = 0; r < R; r++) {
                            x[r] = NEG;
                            xa[r] = -1;
                        }
                        continue;
                    }
                    /* source qi = n + r - d/2 for d in [lo, hi] (half units): window [n + r - hi, n + r - lo] */
                    slide_max(A, n, R, n - p->hi, n - p->lo, mx, am, dq);
                    for (int r = 0; r < R; r++) {
                        float v = mx[r] > NEG / 2 ? mx[r] - p->pen : NEG;
                        int a = am[r];
                        int qs = n + r - p->hc;
                        if (qs >= 0 && qs < n && A[qs] > NEG / 2 && A[qs] >= v) {
                            v = A[qs];
                            a = qs;
                        }
                        x[r] = v;
                        xa[r] = a;
                        if (v > Xb[r]) {
                            Xb[r] = v;
                            Xbg[r] = h - h0;
                        }
                    }
                }
            }
            for (int g = g0; g < g1; g++) {
                int n = p->nq[g];
                float *V = Vc + voff[g];
                const float *A = Vp + voff[g];
                int act = k >= p->ka[g] && k < p->ka[g] + p->nf[g] && g != fg;
                if (!act) {
                    for (int qi = 0; qi < n; qi++) {
                        V[qi] = NEG;
                    }
                    continue;
                }
                const float *e = p->E + p->eoff[g] + (long long)(k - p->ka[g]) * n;
                int *b = bp ? bp + bpoff[g] + (long long)(k - p->ka[g]) * n : NULL;
                int prev_act = k - 1 >= p->ka[g] && k - 1 < p->ka[g] + p->nf[g];
                if (prev_act) {
                    slide_max(A, n, n, -p->hi, -p->lo, mx, am, dq);
                }
                int pg = p->pred[g];
                for (int qi = 0; qi < n; qi++) {
                    float v = NEG;
                    int src = -1;
                    if (prev_act) {
                        if (mx[qi] > NEG / 2) {
                            v = mx[qi] - p->pen;
                            src = am[qi];
                        }
                        int qs = qi - p->hc;
                        if (qs >= 0 && A[qs] > NEG / 2 && A[qs] >= v) {
                            v = A[qs];
                            src = qs;
                        }
                    }
                    if (j > 0 && qi < R) {
                        if (Xb[qi] > v) {
                            v = Xb[qi];
                            src = ENTRY_BIT | (Xbg[qi] << 15) | Xa[(size_t)Xbg[qi] * R + qi];
                        }
                        if (pg >= 0 && pg < p->first[j] - p->first[j - 1]) {
                            int pl = pg;
                            float c = X[(size_t)pl * R + qi];
                            if (c > NEG / 2 && c + p->beta > v) {
                                v = c + p->beta;
                                src = ENTRY_BIT | (pl << 15) | Xa[(size_t)pl * R + qi];
                            }
                        }
                    }
                    if (j == 0 && v < 0.0f) {
                        v = 0.0f;
                        src = -1;
                    }
                    if (v > NEG / 2 && e[qi] > NEG / 2) {
                        V[qi] = v + e[qi];
                    } else {
                        V[qi] = NEG;
                    }
                    if (b) {
                        b[qi] = src;
                    }
                    if (Fs) {
                        Fs[bpoff[g] + (long long)(k - p->ka[g]) * n + qi] = V[qi];
                    }
                    if (j == p->P - 1 && V[qi] > best) {
                        best = V[qi];
                        *ek = k;
                        *eg = g;
                        *eq = qi;
                    }
                }
            }
        }
        float *t = Vp;
        Vp = Vc;
        Vc = t;
    }
    free(voff);
    free(Vp);
    free(Vc);
    free(X);
    free(Xa);
    free(Xb);
    free(Xbg);
    free(mx);
    free(am);
    free(dq);
    return best;
}

static int setup(fprob_t *p, int P, const int *nopt, int K, const int *nq, const int *ka, const int *nf,
                 const long long *eoff, const float *E, const int *pred, int hop, int dmin, int dmax, float pen,
                 float beta)
{
    p->P = P;
    p->K = K;
    p->nopt = nopt;
    p->nq = nq;
    p->ka = ka;
    p->nf = nf;
    p->eoff = eoff;
    p->E = E;
    p->pred = pred;
    p->pen = pen;
    p->beta = beta;
    p->hc = hop / 2;
    p->lo = dmin / 2;
    p->hi = dmax / 2;
    p->R = dmax / 2 + 1;
    p->first = (int *)malloc(sizeof(int) * (P + 1));
    p->first[0] = 0;
    for (int j = 0; j < P; j++) {
        p->first[j + 1] = p->first[j] + nopt[j];
    }
    p->G = p->first[P];
    p->maxq = 1;
    for (int g = 0; g < p->G; g++) {
        if (nq[g] > p->maxq) {
            p->maxq = nq[g];
        }
    }
    return p->G;
}

MT_API double mt_frame_decode(int P, const int *nopt, int K, const int *nq, const int *ka, const int *nf,
                              const long long *eoff, const float *E, const int *pred, int hop, int dmin, int dmax,
                              float pen, float beta, int *seq, int *ent, int *path_n, int *pk, int *pg, int *pq)
{
    fprob_t p;
    setup(&p, P, nopt, K, nq, ka, nf, eoff, E, pred, hop, dmin, dmax, pen, beta);
    long long *bpoff = (long long *)malloc(sizeof(long long) * (p.G + 1));
    bpoff[0] = 0;
    for (int g = 0; g < p.G; g++) {
        bpoff[g + 1] = bpoff[g] + (long long)nf[g] * nq[g];
    }
    int *bp = (int *)malloc(sizeof(int) * (bpoff[p.G] > 0 ? bpoff[p.G] : 1));
    int ek, eg, eq;
    double best = frame_pass(&p, -1, bp, bpoff, &ek, &eg, &eq, NULL);
    *path_n = 0;
    if (best > NEG / 2) {
        int k = ek, g = eg, qi = eq, n = 0;
        for (int j = 0; j < P; j++) {
            seq[j] = -1;
            ent[j] = -1;
        }
        while (k >= 0 && g >= 0) {
            int j = 0;
            while (p.first[j + 1] <= g) {
                j++;
            }
            pk[n] = k;
            pg[n] = g;
            pq[n] = qi;
            n++;
            seq[j] = g - p.first[j];
            ent[j] = k;
            int src = bp[bpoff[g] + (long long)(k - ka[g]) * nq[g] + qi];
            if (src < 0) {
                break;
            }
            if (src & ENTRY_BIT) {
                g = p.first[j - 1] + ((src >> 15) & 0x7fff);
                qi = src & 0x7fff;
            } else {
                qi = src;
            }
            k--;
        }
        for (int a = 0, b = n - 1; a < b; a++, b--) {
            int t;
            t = pk[a]; pk[a] = pk[b]; pk[b] = t;
            t = pg[a]; pg[a] = pg[b]; pg[b] = t;
            t = pq[a]; pq[a] = pq[b]; pq[b] = t;
        }
        *path_n = n;
    }
    free(bp);
    free(bpoff);
    free(p.first);
    return best;
}

/* Best complete-path score through each option: forward scores Fs (frame_pass) + a backward pass B (best score from a
   state to the end, its own emission excluded), maximised over the option's states. */
static void frame_through(const fprob_t *p, const float *Fs, const long long *bpoff, double *thr)
{
    int G = p->G, R = p->R, maxq = p->maxq;
    long long *voff = (long long *)malloc(sizeof(long long) * (G + 1));
    voff[0] = 0;
    for (int g = 0; g < G; g++) {
        voff[g + 1] = voff[g] + p->nq[g];
        thr[g] = NEG;
    }
    int *succ = (int *)malloc(sizeof(int) * G);
    for (int g = 0; g < G; g++) {
        succ[g] = -1;
    }
    for (int j = 1; j < p->P; j++) {
        for (int g = p->first[j]; g < p->first[j + 1]; g++) {
            int pl = p->pred[g];
            if (pl >= 0 && pl < p->first[j] - p->first[j - 1]) {
                succ[p->first[j - 1] + pl] = g;
            }
        }
    }
    float *Yn = (float *)malloc(sizeof(float) * voff[G]);   /* E + B at frame k + 1 */
    float *Yc = (float *)malloc(sizeof(float) * voff[G]);
    float *Z = (float *)malloc(sizeof(float) * R);
    int buf = maxq + R + 8;
    float *mx = (float *)malloc(sizeof(float) * buf);
    float *mz = (float *)malloc(sizeof(float) * buf);
    int *am = (int *)malloc(sizeof(int) * buf);
    int *dq = (int *)malloc(sizeof(int) * (maxq + 2 * (p->hi - p->lo) + R + 16));
    for (long long t = 0; t < voff[G]; t++) {
        Yn[t] = NEG;
    }
    for (int k = p->K - 1; k >= 0; k--) {
        for (int j = p->P - 1; j >= 0; j--) {
            int last = j == p->P - 1;
            if (!last) {
                for (int r = 0; r < R; r++) {
                    Z[r] = NEG;
                }
                for (int h = p->first[j + 1]; h < p->first[j + 2]; h++) {
                    const float *y = Yn + voff[h];
                    for (int r = 0; r < R && r < p->nq[h]; r++) {
                        if (y[r] > Z[r]) {
                            Z[r] = y[r];
                        }
                    }
                }
            }
            for (int g = p->first[j]; g < p->first[j + 1]; g++) {
                int n = p->nq[g];
                float *Y = Yc + voff[g];
                if (k < p->ka[g] || k >= p->ka[g] + p->nf[g]) {
                    for (int qi = 0; qi < n; qi++) {
                        Y[qi] = NEG;
                    }
                    continue;
                }
                const float *Ynx = Yn + voff[g];
                int nxt_act = k + 1 >= p->ka[g] && k + 1 < p->ka[g] + p->nf[g];
                if (nxt_act) {
                    slide_max(Ynx, n, n, p->lo, p->hi, mx, am, dq);
                }
                if (!last) {
                    slide_max(Z, R, n, p->lo - n, p->hi - n, mz, am, dq);
                }
                const float *e = p->E + p->eoff[g] + (long long)(k - p->ka[g]) * n;
                const float *f = Fs + bpoff[g] + (long long)(k - p->ka[g]) * n;
                const float *ys = !last && succ[g] >= 0 ? Yn + voff[succ[g]] : NULL;
                int ns = ys ? p->nq[succ[g]] : 0;
                for (int qi = 0; qi < n; qi++) {
                    float b = last ? 0.0f : NEG;
                    if (nxt_act) {
                        if (mx[qi] > NEG / 2 && mx[qi] - p->pen > b) {
                            b = mx[qi] - p->pen;
                        }
                        int qs = qi + p->hc;
                        if (qs < n && Ynx[qs] > NEG / 2 && Ynx[qs] > b) {
                            b = Ynx[qs];
                        }
                    }
                    if (!last) {
                        if (mz[qi] > NEG / 2 && mz[qi] - p->pen > b) {
                            b = mz[qi] - p->pen;
                        }
                        int r = qi - n + p->hc;
                        if (r >= 0 && r < R && Z[r] > NEG / 2 && Z[r] > b) {
                            b = Z[r];
                        }
                        if (ys) {
                            for (int dh = p->lo; dh <= p->hi; dh++) {
                                int rr = qi + dh - n;
                                if (rr >= 0 && rr < R && rr < ns && ys[rr] > NEG / 2) {
                                    float c = ys[rr] + p->beta - (dh == p->hc ? 0.0f : p->pen);
                                    if (c > b) {
                                        b = c;
                                    }
                                }
                            }
                        }
                    }
                    Y[qi] = (b > NEG / 2 && e[qi] > NEG / 2) ? b + e[qi] : NEG;
                    if (b > NEG / 2 && f[qi] > NEG / 2 && (double)f[qi] + b > thr[g]) {
                        thr[g] = (double)f[qi] + b;
                    }
                }
            }
        }
        float *t = Yn;
        Yn = Yc;
        Yc = t;
    }
    free(voff);
    free(succ);
    free(Yn);
    free(Yc);
    free(Z);
    free(mx);
    free(mz);
    free(am);
    free(dq);
}

/* conf[j] = best - best path through any other option of layer j (= best with seq[j] forbidden, since every path
   visits each layer); 99 when nothing else fits. One forward + one backward pass. */
MT_API void mt_frame_confidence(int P, const int *nopt, int K, const int *nq, const int *ka, const int *nf,
                                const long long *eoff, const float *E, const int *pred, int hop, int dmin, int dmax,
                                float pen, float beta, double best, const int *seq, double *conf, int threads)
{
    mt_frame_through(P, nopt, K, nq, ka, nf, eoff, E, pred, hop, dmin, dmax, pen, beta, best, seq, conf, threads,
                     NULL);
}

MT_API void mt_frame_through(int P, const int *nopt, int K, const int *nq, const int *ka, const int *nf,
                             const long long *eoff, const float *E, const int *pred, int hop, int dmin, int dmax,
                             float pen, float beta, double best, const int *seq, double *conf, int threads,
                             double *thr_out)
{
    fprob_t p;
    int ek, eg, eq;
    (void)threads;
    setup(&p, P, nopt, K, nq, ka, nf, eoff, E, pred, hop, dmin, dmax, pen, beta);
    long long *bpoff = (long long *)malloc(sizeof(long long) * (p.G + 1));
    bpoff[0] = 0;
    for (int g = 0; g < p.G; g++) {
        bpoff[g + 1] = bpoff[g] + (long long)nf[g] * nq[g];
    }
    float *Fs = (float *)malloc(sizeof(float) * (bpoff[p.G] > 0 ? bpoff[p.G] : 1));
    double *thr = (double *)malloc(sizeof(double) * p.G);
    frame_pass(&p, -1, NULL, bpoff, &ek, &eg, &eq, Fs);
    frame_through(&p, Fs, bpoff, thr);
    for (int j = 0; j < P; j++) {
        double alt = NEG;
        for (int g = p.first[j]; g < p.first[j + 1]; g++) {
            if (g - p.first[j] != seq[j] && thr[g] > alt) {
                alt = thr[g];
            }
        }
        conf[j] = seq[j] < 0 ? 0.0 : (alt > NEG / 2 ? best - alt : 99.0);
    }
    if (thr_out) {
        memcpy(thr_out, thr, sizeof(double) * p.G);
    }
    free(bpoff);
    free(Fs);
    free(thr);
    free(p.first);
}

/* Reference for parity: conf[j] by re-running the Viterbi with seq[j] forbidden. */
MT_API void mt_frame_confidence_rerun(int P, const int *nopt, int K, const int *nq, const int *ka, const int *nf,
                                const long long *eoff, const float *E, const int *pred, int hop, int dmin, int dmax,
                                float pen, float beta, double best, const int *seq, double *conf, int threads)
{
    fprob_t p;
    int j, nth = threads > 0 ? threads : omp_get_max_threads();
    setup(&p, P, nopt, K, nq, ka, nf, eoff, E, pred, hop, dmin, dmax, pen, beta);
#pragma omp parallel for schedule(dynamic) num_threads(nth)
    for (j = 0; j < P; j++) {
        int ek, eg, eq;
        if (seq[j] < 0) {
            conf[j] = 0.0;
            continue;
        }
        double alt = frame_pass(&p, p.first[j] + seq[j], NULL, NULL, &ek, &eg, &eq, NULL);
        conf[j] = alt > NEG / 2 ? best - alt : 99.0;
    }
    free(p.first);
}
