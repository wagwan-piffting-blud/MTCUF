#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NEGF (-1e30f)
#define THREADS 256
#define MAX_UNIT 12000   /* samples; longer "units" (bogus tom.vin entries) score NEGF instead of overflowing shared */

static float *d_tom;
static long long g_ntom;
static int *d_ust;
static int *d_udu;
static int *h_udu;

#define CK(call)                                                                                     \
    do {                                                                                             \
        cudaError_t e_ = (call);                                                                     \
        if (e_ != cudaSuccess) {                                                                     \
            snprintf(err, errlen, "%s: %s (line %d)", #call, cudaGetErrorString(e_), __LINE__);      \
            return -1;                                                                               \
        }                                                                                            \
    } while (0)

__device__ float block_sum(float v, float *red)
{
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, o);
    }
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) {
        red[w] = v;
    }
    __syncthreads();
    float s = 0.0f;
    if (threadIdx.x < 32) {
        s = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) {
            s += __shfl_down_sync(0xffffffff, s, o);
        }
        if (threadIdx.x == 0) {
            red[32] = s;
        }
    }
    __syncthreads();
    return red[32];
}

__device__ float block_max(float v, float *red)
{
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffff, v, o));
    }
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) {
        red[w] = v;
    }
    __syncthreads();
    float s = NEGF;
    if (threadIdx.x < 32) {
        s = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : NEGF;
        for (int o = 16; o > 0; o >>= 1) {
            s = fmaxf(s, __shfl_down_sync(0xffffffff, s, o));
        }
        if (threadIdx.x == 0) {
            red[32] = s;
        }
    }
    __syncthreads();
    return red[32];
}

/* one block per task: normalised template in shared memory, every lag strided over the threads */
__global__ void k_evidence(const float *tom, long long ntom, const float *obs, long long n_obs, const double *e2,
                           const int *ust, const int *udu, const int *unit, const long long *sst, const int *slen,
                           const int *srev, const long long *w0, const int *nlag, const float *sign, int mode,
                           const long long *off, float *out)
{
    extern __shared__ float sh[];
    float *red = sh;
    float *tpl = sh + 64;
    int i = blockIdx.x;
    int L;
    long long s0;
    if (sst) {
        s0 = sst[i];
        L = slen[i];
    } else {
        s0 = ust[unit[i]];
        L = udu[unit[i]];
    }
    bool rev = srev && srev[i];
    bool ok = L > 0 && L <= MAX_UNIT && s0 >= 0 && s0 + L <= ntom;
    if (!ok) {
        L = 0;
    }
    float acc = 0.0f;
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        float v = ok ? tom[rev ? s0 + L - 1 - j : s0 + j] : 0.0f;
        tpl[j] = v;
        acc += v;
    }
    float mean = block_sum(acc, red) / (L > 0 ? L : 1);
    acc = 0.0f;
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        float v = tpl[j] - mean;
        tpl[j] = v;
        acc += v * v;
    }
    float inv = rsqrtf(block_sum(acc, red) + 1e-24f);
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        tpl[j] *= inv;
    }
    __syncthreads();
    float scale = sqrtf(L / 80.0f), sg = sign[i], best = NEGF;
    long long base = w0[i];
    int nl = nlag[i];
    /* mode bits 8+: lag stride for the max (a coarse first pass; 0 = every lag) */
    int step = mode >> 8 > 0 ? mode >> 8 : 1;
    mode &= 255;
    for (int p = threadIdx.x * step; p < nl; p += blockDim.x * step) {
        long long a = base + p;
        float ev = NEGF;
        if (ok && a >= 0 && a + L <= n_obs) {
            const float *o = obs + a;
            float dot = 0.0f;
            for (int j = 0; j < L; j++) {
                dot = fmaf(tpl[j], __ldg(o + j), dot);
            }
            double e = e2[a + L] - e2[a];
            float c = sg * dot / (float)(sqrt(e > 0.0 ? e : 0.0) + 1e-9);
            c = fminf(fmaxf(c, -0.99f), 0.99f);
            ev = atanhf(c) * scale;
        }
        if (mode == 1) {
            out[off[i] + p] = ev;
        } else {
            best = fmaxf(best, ev);
        }
    }
    if (mode == 0) {
        best = block_max(best, red);
        if (threadIdx.x == 0) {
            out[i] = best;
        }
    }
}

extern "C" int gpu_open(const float *tom, long long n, const int *ust, const int *udu, int nunits, char *err,
                        int errlen)
{
    CK(cudaMalloc(&d_tom, sizeof(float) * n));
    CK(cudaMemcpy(d_tom, tom, sizeof(float) * n, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_ust, sizeof(int) * nunits));
    CK(cudaMalloc(&d_udu, sizeof(int) * nunits));
    CK(cudaMemcpy(d_ust, ust, sizeof(int) * nunits, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_udu, udu, sizeof(int) * nunits, cudaMemcpyHostToDevice));
    h_udu = (int *)malloc(sizeof(int) * nunits);
    memcpy(h_udu, udu, sizeof(int) * nunits);
    g_ntom = n;
    return 0;
}

extern "C" void gpu_close(void)
{
    cudaFree(d_tom);
    cudaFree(d_ust);
    cudaFree(d_udu);
    free(h_udu);
    d_tom = NULL;
    d_ust = d_udu = h_udu = NULL;
}

#define CKF(call)                                                                                    \
    do {                                                                                             \
        cudaError_t e_ = (call);                                                                     \
        if (e_ != cudaSuccess) {                                                                     \
            snprintf(err, errlen, "%s: %s (line %d)", #call, cudaGetErrorString(e_), __LINE__);      \
            rc = -1;                                                                                 \
            goto done;                                                                               \
        }                                                                                            \
    } while (0)

static int evidence_impl(const float *obs, long long n_obs, int ntask, const int *unit, const long long *sst,
                         const int *slen, const int *srev, const long long *w0, const int *nlag, const float *sign,
                         int mode, const long long *off, float *out, char *err, int errlen)
{
    int rc = 0;
    float *d_obs = NULL, *d_sign = NULL, *d_out = NULL;
    double *d_e2 = NULL;
    int *d_unit = NULL, *d_nlag = NULL, *d_slen = NULL, *d_srev = NULL;
    long long *d_w0 = NULL, *d_off = NULL, *d_sst = NULL;
    double *e2 = (double *)malloc(sizeof(double) * (n_obs + 1));
    long long nout = mode == 1 ? 0 : ntask;
    int maxL = 1;
    e2[0] = 0.0;
    for (long long t = 0; t < n_obs; t++) {
        e2[t + 1] = e2[t] + (double)obs[t] * obs[t];
    }
    for (int i = 0; i < ntask; i++) {
        int L = sst ? slen[i] : h_udu[unit[i]];
        if (L > maxL && L <= MAX_UNIT) {
            maxL = L;
        }
        if (mode == 1 && off[i] + nlag[i] > nout) {
            nout = off[i] + nlag[i];
        }
    }
    size_t shm = sizeof(float) * (64 + (size_t)maxL);
    if (shm > 48 * 1024) {
        CKF(cudaFuncSetAttribute(k_evidence, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm));
    }
    CKF(cudaMalloc(&d_obs, sizeof(float) * n_obs));
    CKF(cudaMalloc(&d_e2, sizeof(double) * (n_obs + 1)));
    CKF(cudaMalloc(&d_nlag, sizeof(int) * ntask));
    CKF(cudaMalloc(&d_w0, sizeof(long long) * ntask));
    CKF(cudaMalloc(&d_sign, sizeof(float) * ntask));
    CKF(cudaMalloc(&d_out, sizeof(float) * nout));
    CKF(cudaMemcpy(d_obs, obs, sizeof(float) * n_obs, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_e2, e2, sizeof(double) * (n_obs + 1), cudaMemcpyHostToDevice));
    if (sst) {
        CKF(cudaMalloc(&d_sst, sizeof(long long) * ntask));
        CKF(cudaMalloc(&d_slen, sizeof(int) * ntask));
        CKF(cudaMemcpy(d_sst, sst, sizeof(long long) * ntask, cudaMemcpyHostToDevice));
        CKF(cudaMemcpy(d_slen, slen, sizeof(int) * ntask, cudaMemcpyHostToDevice));
        if (srev) {
            CKF(cudaMalloc(&d_srev, sizeof(int) * ntask));
            CKF(cudaMemcpy(d_srev, srev, sizeof(int) * ntask, cudaMemcpyHostToDevice));
        }
    } else {
        CKF(cudaMalloc(&d_unit, sizeof(int) * ntask));
        CKF(cudaMemcpy(d_unit, unit, sizeof(int) * ntask, cudaMemcpyHostToDevice));
    }
    CKF(cudaMemcpy(d_nlag, nlag, sizeof(int) * ntask, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_w0, w0, sizeof(long long) * ntask, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_sign, sign, sizeof(float) * ntask, cudaMemcpyHostToDevice));
    if (mode == 1) {
        CKF(cudaMalloc(&d_off, sizeof(long long) * ntask));
        CKF(cudaMemcpy(d_off, off, sizeof(long long) * ntask, cudaMemcpyHostToDevice));
    }
    k_evidence<<<ntask, THREADS, shm>>>(d_tom, g_ntom, d_obs, n_obs, d_e2, d_ust, d_udu, d_unit, d_sst, d_slen, d_srev,
                                        d_w0, d_nlag, d_sign, mode, d_off, d_out);
    CKF(cudaGetLastError());
    CKF(cudaMemcpy(out, d_out, sizeof(float) * nout, cudaMemcpyDeviceToHost));
done:
    cudaFree(d_obs);
    cudaFree(d_e2);
    cudaFree(d_unit);
    cudaFree(d_sst);
    cudaFree(d_slen);
    cudaFree(d_srev);
    cudaFree(d_nlag);
    cudaFree(d_w0);
    cudaFree(d_sign);
    cudaFree(d_out);
    cudaFree(d_off);
    free(e2);
    return rc;
}

extern "C" int gpu_evidence(const float *obs, long long n_obs, int ntask, const int *unit, const long long *w0,
                            const int *nlag, const float *sign, int mode, const long long *off, float *out, char *err,
                            int errlen)
{
    return evidence_impl(obs, n_obs, ntask, unit, NULL, NULL, NULL, w0, nlag, sign, mode, off, out, err, errlen);
}

extern "C" int gpu_evidence_span(const float *obs, long long n_obs, int ntask, const long long *sst, const int *slen,
                                 const int *srev, const long long *w0, const int *nlag, const float *sign, int mode,
                                 const long long *off, float *out, char *err, int errlen)
{
    return evidence_impl(obs, n_obs, ntask, NULL, sst, slen, srev, w0, nlag, sign, mode, off, out, err, errlen);
}

/* WSOLA frame emissions: one block per (task, frame). The take's Hann-weighted window (win samples at t0 + f*hop)
   sits in shared memory; thread strides over the unit's frame offsets q = 2*qi. Emission = atanh(clip(sign * NCC_w))
   with the Hann-weighted NCC, MT_NEG where the haystack window leaves tom8. */
__global__ void k_frame(const float *tom, long long ntom, const float *obs, long long n_obs, const int *ust,
                        const int *unit, const long long *t0, const int *nq, const float *sign, const long long *eoff,
                        const int *bt, const int *bf, int hop, int win, int hoff, float *out)
{
    extern __shared__ float sh[];
    float *red = sh;
    float *w = sh + 64;
    float *a = w + win;
    int b = blockIdx.x;
    int i = bt[b], f = bf[b];
    long long ta = t0[i] + (long long)f * hop;
    float acc = 0.0f;
    for (int n = threadIdx.x; n < win; n += blockDim.x) {
        float wn = 0.5f - 0.5f * cospif(2.0f * (n + 1) / (win + 1));
        float v = (ta + n >= 0 && ta + n < n_obs) ? obs[ta + n] : 0.0f;
        w[n] = wn;
        a[n] = v;
        acc += wn * v * v;
    }
    float ea = block_sum(acc, red);
    float sg = sign[i];
    long long base = (long long)ust[unit[i]] + hoff;
    int n_q = nq[i];
    float *o = out + eoff[i] + (long long)f * n_q;
    for (int qi = threadIdx.x; qi < n_q; qi += blockDim.x) {
        long long s = base + 2LL * qi;
        float ev = NEGF;
        if (s >= 0 && s + win <= ntom && ea > 0.0f) {
            const float *h = tom + s;
            float dot = 0.0f, eb = 0.0f;
            for (int n = 0; n < win; n++) {
                float x = __ldg(h + n), wx = w[n] * x;
                dot = fmaf(wx, a[n], dot);
                eb = fmaf(wx, x, eb);
            }
            float c = sg * dot / (sqrtf(ea * eb) + 1e-12f);
            c = fminf(fmaxf(c, -0.99f), 0.99f);
            ev = atanhf(c);
        }
        o[qi] = ev;
    }
}

__device__ void atomic_max_f(float *a, float v)
{
    int *ai = (int *)a;
    int old = *ai, assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= v) {
            break;
        }
        old = atomicCAS(ai, assumed, __float_as_int(v));
    } while (old != assumed);
}

/* the same emission, reduced: out[i] = max over the task's frames and offsets (candidate ranking) */
__global__ void k_frame_max(const float *tom, long long ntom, const float *obs, long long n_obs, const int *ust,
                            const int *unit, const long long *t0, const int *nq, const float *sign, const int *bt,
                            const int *bf, int hop, int win, int hoff, float *out)
{
    extern __shared__ float sh[];
    float *red = sh;
    float *w = sh + 64;
    float *a = w + win;
    int b = blockIdx.x;
    int i = bt[b], f = bf[b];
    long long ta = t0[i] + (long long)f * hop;
    float acc = 0.0f;
    for (int n = threadIdx.x; n < win; n += blockDim.x) {
        float wn = 0.5f - 0.5f * cospif(2.0f * (n + 1) / (win + 1));
        float v = (ta + n >= 0 && ta + n < n_obs) ? obs[ta + n] : 0.0f;
        w[n] = wn;
        a[n] = v;
        acc += wn * v * v;
    }
    float ea = block_sum(acc, red);
    float sg = sign[i], best = NEGF;
    long long base = (long long)ust[unit[i]] + hoff;
    for (int qi = threadIdx.x; qi < nq[i]; qi += blockDim.x) {
        long long s = base + 2LL * qi;
        if (s >= 0 && s + win <= ntom && ea > 0.0f) {
            const float *h = tom + s;
            float dot = 0.0f, eb = 0.0f;
            for (int n = 0; n < win; n++) {
                float x = __ldg(h + n), wx = w[n] * x;
                dot = fmaf(wx, a[n], dot);
                eb = fmaf(wx, x, eb);
            }
            float c = sg * dot / (sqrtf(ea * eb) + 1e-12f);
            best = fmaxf(best, atanhf(fminf(fmaxf(c, -0.99f), 0.99f)));
        }
    }
    best = block_max(best, red);
    if (threadIdx.x == 0) {
        atomic_max_f(out + i, best);
    }
}

extern "C" int gpu_frame_max(const float *obs, long long n_obs, int ntask, const int *unit, const long long *t0,
                             const int *nf, const int *nq, const float *sign, int hop, int win, int hoff, float *out,
                             char *err, int errlen)
{
    int rc = 0;
    float *d_obs = NULL, *d_sign = NULL, *d_out = NULL;
    int *d_unit = NULL, *d_nq = NULL, *d_bt = NULL, *d_bf = NULL;
    long long *d_t0 = NULL;
    long long nblk = 0;
    int *bt = NULL, *bf = NULL;
    float *init = NULL;
    for (int i = 0; i < ntask; i++) {
        nblk += nf[i];
    }
    if (nblk == 0) {
        return 0;
    }
    bt = (int *)malloc(sizeof(int) * nblk);
    bf = (int *)malloc(sizeof(int) * nblk);
    init = (float *)malloc(sizeof(float) * ntask);
    for (int i = 0, b = 0; i < ntask; i++) {
        init[i] = NEGF;
        for (int f = 0; f < nf[i]; f++, b++) {
            bt[b] = i;
            bf[b] = f;
        }
    }
    size_t shm = sizeof(float) * (64 + 2 * (size_t)win);
    CKF(cudaMalloc(&d_obs, sizeof(float) * n_obs));
    CKF(cudaMalloc(&d_unit, sizeof(int) * ntask));
    CKF(cudaMalloc(&d_nq, sizeof(int) * ntask));
    CKF(cudaMalloc(&d_t0, sizeof(long long) * ntask));
    CKF(cudaMalloc(&d_sign, sizeof(float) * ntask));
    CKF(cudaMalloc(&d_bt, sizeof(int) * nblk));
    CKF(cudaMalloc(&d_bf, sizeof(int) * nblk));
    CKF(cudaMalloc(&d_out, sizeof(float) * ntask));
    CKF(cudaMemcpy(d_obs, obs, sizeof(float) * n_obs, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_unit, unit, sizeof(int) * ntask, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_nq, nq, sizeof(int) * ntask, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_t0, t0, sizeof(long long) * ntask, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_sign, sign, sizeof(float) * ntask, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_bt, bt, sizeof(int) * nblk, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_bf, bf, sizeof(int) * nblk, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_out, init, sizeof(float) * ntask, cudaMemcpyHostToDevice));
    for (long long b0 = 0; b0 < nblk; b0 += 1LL << 30) {
        int nb = (int)(nblk - b0 < (1LL << 30) ? nblk - b0 : (1LL << 30));
        k_frame_max<<<nb, 128, shm>>>(d_tom, g_ntom, d_obs, n_obs, d_ust, d_unit, d_t0, d_nq, d_sign, d_bt + b0,
                                      d_bf + b0, hop, win, hoff, d_out);
        CKF(cudaGetLastError());
    }
    CKF(cudaMemcpy(out, d_out, sizeof(float) * ntask, cudaMemcpyDeviceToHost));
done:
    cudaFree(d_obs);
    cudaFree(d_unit);
    cudaFree(d_nq);
    cudaFree(d_t0);
    cudaFree(d_sign);
    cudaFree(d_bt);
    cudaFree(d_bf);
    cudaFree(d_out);
    free(bt);
    free(bf);
    free(init);
    return rc;
}

extern "C" int gpu_frame(const float *obs, long long n_obs, int ntask, const int *unit, const long long *t0,
                         const int *nf, const int *nq, const float *sign, const long long *eoff, int hop, int win,
                         int hoff, float *out, char *err, int errlen)
{
    int rc = 0;
    float *d_obs = NULL, *d_sign = NULL, *d_out = NULL;
    int *d_unit = NULL, *d_nq = NULL, *d_bt = NULL, *d_bf = NULL;
    long long *d_t0 = NULL, *d_eoff = NULL;
    long long nout = 0, nblk = 0;
    int *bt = NULL, *bf = NULL;
    for (int i = 0; i < ntask; i++) {
        nblk += nf[i];
        if (eoff[i] + (long long)nf[i] * nq[i] > nout) {
            nout = eoff[i] + (long long)nf[i] * nq[i];
        }
    }
    if (nblk == 0) {
        return 0;
    }
    bt = (int *)malloc(sizeof(int) * nblk);
    bf = (int *)malloc(sizeof(int) * nblk);
    for (int i = 0, b = 0; i < ntask; i++) {
        for (int f = 0; f < nf[i]; f++, b++) {
            bt[b] = i;
            bf[b] = f;
        }
    }
    size_t shm = sizeof(float) * (64 + 2 * (size_t)win);
    CKF(cudaMalloc(&d_obs, sizeof(float) * n_obs));
    CKF(cudaMalloc(&d_unit, sizeof(int) * ntask));
    CKF(cudaMalloc(&d_nq, sizeof(int) * ntask));
    CKF(cudaMalloc(&d_t0, sizeof(long long) * ntask));
    CKF(cudaMalloc(&d_eoff, sizeof(long long) * ntask));
    CKF(cudaMalloc(&d_sign, sizeof(float) * ntask));
    CKF(cudaMalloc(&d_bt, sizeof(int) * nblk));
    CKF(cudaMalloc(&d_bf, sizeof(int) * nblk));
    CKF(cudaMalloc(&d_out, sizeof(float) * nout));
    CKF(cudaMemcpy(d_obs, obs, sizeof(float) * n_obs, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_unit, unit, sizeof(int) * ntask, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_nq, nq, sizeof(int) * ntask, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_t0, t0, sizeof(long long) * ntask, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_eoff, eoff, sizeof(long long) * ntask, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_sign, sign, sizeof(float) * ntask, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_bt, bt, sizeof(int) * nblk, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_bf, bf, sizeof(int) * nblk, cudaMemcpyHostToDevice));
    for (long long b0 = 0; b0 < nblk; b0 += 1LL << 30) {
        int nb = (int)(nblk - b0 < (1LL << 30) ? nblk - b0 : (1LL << 30));
        k_frame<<<nb, 128, shm>>>(d_tom, g_ntom, d_obs, n_obs, d_ust, d_unit, d_t0, d_nq, d_sign, d_eoff, d_bt + b0,
                                  d_bf + b0, hop, win, hoff, d_out);
        CKF(cudaGetLastError());
    }
    CKF(cudaMemcpy(out, d_out, sizeof(float) * nout, cudaMemcpyDeviceToHost));
done:
    cudaFree(d_obs);
    cudaFree(d_unit);
    cudaFree(d_nq);
    cudaFree(d_t0);
    cudaFree(d_eoff);
    cudaFree(d_sign);
    cudaFree(d_bt);
    cudaFree(d_bf);
    cudaFree(d_out);
    free(bt);
    free(bf);
    return rc;
}
