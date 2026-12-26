#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <mutex>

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

#ifndef TILE
#define TILE 8
#endif

__device__ __forceinline__ float obs_at(const float *obs, long long n, long long i)
{
    return i >= 0 && i < n ? __ldg(obs + i) : 0.0f;
}

/* one lag's evidence from its dot product (the template is normalised; the clip's energy over the lag from e2) */
__device__ __forceinline__ void lag_ev(float dot, long long a, int L, const double *e2, float sg, float scale, int mode,
                                       float *ev, float *evn)
{
    double e = e2[a + L] - e2[a];
    float c0 = sg * dot / (float)(sqrt(e > 0.0 ? e : 0.0) + 1e-9);
    *ev = atanhf(fminf(fmaxf(c0, -0.99f), 0.99f)) * scale;
    if (mode == 2) {
        *evn = atanhf(fminf(fmaxf(-c0, -0.99f), 0.99f)) * scale;
    }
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
    float scale = sqrtf(L / 80.0f), sg = sign[i], best = NEGF, bestn = NEGF;
    long long base = w0[i];
    int nl = nlag[i];
    /* mode bits 8+: lag stride for the max (a coarse first pass; 0 = every lag) */
    int step = mode >> 8 > 0 ? mode >> 8 : 1;
    mode &= 255;
    /* mode 2: the max for sign and for -sign in one pass (out[i], out[ntask + i]) */
    if (step == 1) {
        /* TILE consecutive lags per thread, the clip's samples slid through registers: one shared and one global
           load per TILE multiply-adds instead of per one. Each lag's dot product is the same fmaf chain as below. */
        for (int p0 = threadIdx.x * TILE; p0 < nl; p0 += blockDim.x * TILE) {
            long long a0 = base + p0;
            float d[TILE], w[2 * TILE];
#pragma unroll
            for (int k = 0; k < TILE; k++) {
                d[k] = 0.0f;
            }
            if (ok) {
                /* w[0 .. TILE) = obs[a0 + j ..] at the top of each block of TILE template samples; the next TILE
                   samples go in w[TILE ..], so lag k at sample j + jj reads w[jj + k] without moving anything */
#pragma unroll
                for (int k = 0; k < TILE; k++) {
                    w[k] = obs_at(obs, n_obs, a0 + k);
                }
                int j = 0;
                for (; j + TILE <= L; j += TILE) {
#pragma unroll
                    for (int k = 0; k < TILE; k++) {
                        w[TILE + k] = obs_at(obs, n_obs, a0 + j + TILE + k);
                    }
#pragma unroll
                    for (int jj = 0; jj < TILE; jj++) {
                        float t = tpl[j + jj];
#pragma unroll
                        for (int k = 0; k < TILE; k++) {
                            d[k] = fmaf(t, w[jj + k], d[k]);
                        }
                    }
#pragma unroll
                    for (int k = 0; k < TILE; k++) {
                        w[k] = w[TILE + k];
                    }
                }
                for (; j < L; j++) {
                    float t = tpl[j];
#pragma unroll
                    for (int k = 0; k < TILE; k++) {
                        d[k] = fmaf(t, w[k], d[k]);
                    }
#pragma unroll
                    for (int k = 0; k < TILE - 1; k++) {
                        w[k] = w[k + 1];
                    }
                    w[TILE - 1] = obs_at(obs, n_obs, a0 + j + TILE);
                }
            }
#pragma unroll
            for (int k = 0; k < TILE; k++) {
                int p = p0 + k;
                if (p < nl) {
                    long long a = a0 + k;
                    float ev = NEGF, evn = NEGF;
                    if (ok && a >= 0 && a + L <= n_obs) {
                        lag_ev(d[k], a, L, e2, sg, scale, mode, &ev, &evn);
                    }
                    if (mode == 1) {
                        out[off[i] + p] = ev;
                    } else {
                        best = fmaxf(best, ev);
                        bestn = fmaxf(bestn, evn);
                    }
                }
            }
        }
    } else if (step == 2) {
        /* the coarse pass (wb_tile COARSE_STEP 2): TILE lags 2 apart per thread, w[m] = obs[a0 + j + m] slid by one
           sample per template sample, lag k reading w[2k]; the same fmaf chain per lag as the strided loop */
        for (int p0 = threadIdx.x * TILE * 2; p0 < nl; p0 += blockDim.x * TILE * 2) {
            long long a0 = base + p0;
            float d[TILE], w[2 * (TILE - 1) + 1];
#pragma unroll
            for (int k = 0; k < TILE; k++) {
                d[k] = 0.0f;
            }
            if (ok) {
#pragma unroll
                for (int m = 0; m < 2 * (TILE - 1); m++) {
                    w[m] = obs_at(obs, n_obs, a0 + m);
                }
                for (int j = 0; j < L; j++) {
                    w[2 * (TILE - 1)] = obs_at(obs, n_obs, a0 + j + 2 * (TILE - 1));
                    float t = tpl[j];
#pragma unroll
                    for (int k = 0; k < TILE; k++) {
                        d[k] = fmaf(t, w[2 * k], d[k]);
                    }
#pragma unroll
                    for (int m = 0; m < 2 * (TILE - 1); m++) {
                        w[m] = w[m + 1];
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < TILE; k++) {
                int p = p0 + 2 * k;
                if (p < nl) {
                    long long a = a0 + 2 * k;
                    float ev = NEGF, evn = NEGF;
                    if (ok && a >= 0 && a + L <= n_obs) {
                        lag_ev(d[k], a, L, e2, sg, scale, mode, &ev, &evn);
                    }
                    if (mode == 1) {
                        out[off[i] + p] = ev;
                    } else {
                        best = fmaxf(best, ev);
                        bestn = fmaxf(bestn, evn);
                    }
                }
            }
        }
    } else {
        for (int p = threadIdx.x * step; p < nl; p += blockDim.x * step) {
            long long a = base + p;
            float ev = NEGF, evn = NEGF;
            if (ok && a >= 0 && a + L <= n_obs) {
                const float *o = obs + a;
                float dot = 0.0f;
                for (int j = 0; j < L; j++) {
                    dot = fmaf(tpl[j], __ldg(o + j), dot);
                }
                lag_ev(dot, a, L, e2, sg, scale, mode, &ev, &evn);
            }
            if (mode == 1) {
                out[off[i] + p] = ev;
            } else {
                best = fmaxf(best, ev);
                bestn = fmaxf(bestn, evn);
            }
        }
    }
    if (mode == 0 || mode == 2) {
        best = block_max(best, red);
        if (mode == 2) {
            bestn = block_max(bestn, red);
        }
        if (threadIdx.x == 0) {
            out[i] = best;
            if (mode == 2) {
                out[gridDim.x + i] = bestn;
            }
        }
    }
}

/* ---------------------------------------------------------------- k_evidence_sh
   k_evidence with the block's window of the clip staged in shared memory and the block sized to its lags. Same
   results bit for bit: every lag's dot product is the same fmaf chain, and the template's mean and norm are summed in
   the order a 256-thread block sums them (each thread carries 256 / blockDim "virtual" lanes). k_evidence loaded
   the clip with each lane TILE samples from its neighbour, 8 cache lines per warp load, and the L1 saturated at 39%
   FMA use; the shared window is read conflict-free through a skew of one word per 32 (lane stride 8 or 16 then
   covers all 32 banks). Lags run in chunks of blockDim * TILE * step, the window restaged per chunk. */
#define VLANES 256

__device__ __forceinline__ float vsum256(const float *accv, int vpt, float *red)
{
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
#pragma unroll
    for (int v = 0; v < 4; v++) {
        if (v < vpt) {
            float x = accv[v];
            for (int o = 16; o > 0; o >>= 1) {
                x += __shfl_down_sync(0xffffffff, x, o);
            }
            if (lane == 0) {
                red[w + v * nw] = x;
            }
        }
    }
    __syncthreads();
    float s = 0.0f;
    if (threadIdx.x < 32) {
        s = threadIdx.x < (VLANES >> 5) ? red[threadIdx.x] : 0.0f;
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

#define SKW(i) ((i) + ((i) >> 5))

template <int T, int STEP>
__global__ void k_evidence_sh(const float *tom, long long ntom, const float *obs, long long n_obs, const double *e2,
                              const int *ust, const int *udu, const int *unit, const long long *sst, const int *slen,
                              const int *srev, const long long *w0, const int *nlag, const float *sign, int mode,
                              const long long *off, float *out, int tpl_cap)
{
    extern __shared__ float sh[];
    float *red = sh;
    float *tpl = sh + 64;
    float *win = tpl + tpl_cap;
    int i = blockIdx.x, bd = blockDim.x, vpt = VLANES / bd;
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
    float accv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int v = 0; v < 4; v++) {
        if (v < vpt) {
            for (int j = threadIdx.x + v * bd; j < L; j += VLANES) {
                float x = ok ? tom[rev ? s0 + L - 1 - j : s0 + j] : 0.0f;
                tpl[j] = x;
                accv[v] += x;
            }
        }
    }
    float mean = vsum256(accv, vpt, red) / (L > 0 ? L : 1);
#pragma unroll
    for (int v = 0; v < 4; v++) {
        accv[v] = 0.0f;
        if (v < vpt) {
            for (int j = threadIdx.x + v * bd; j < L; j += VLANES) {
                float x = tpl[j] - mean;
                tpl[j] = x;
                accv[v] += x * x;
            }
        }
    }
    float inv = rsqrtf(vsum256(accv, vpt, red) + 1e-24f);
    for (int j = threadIdx.x; j < L; j += bd) {
        tpl[j] *= inv;
    }
    __syncthreads();
    float scale = sqrtf(L / 80.0f), sg = sign[i], best = NEGF, bestn = NEGF;
    long long base = w0[i];
    int nl = nlag[i];
    mode &= 255;
    const int CH = bd * T * STEP;
    const int r0 = threadIdx.x * T * STEP;
    for (int c0 = 0; c0 < nl; c0 += CH) {
        if (ok) {
            int wn = min(CH, nl - c0) + L + 2 * T;
            long long wb = base + c0;
            for (int q = threadIdx.x; q < wn; q += bd) {
                win[SKW(q)] = obs_at(obs, n_obs, wb + q);
            }
        }
        __syncthreads();
        if (c0 + r0 < nl) {
            float d[T];
#pragma unroll
            for (int k = 0; k < T; k++) {
                d[k] = 0.0f;
            }
            if (ok) {
                if (STEP == 1) {
                    float w[2 * T];
#pragma unroll
                    for (int k = 0; k < T; k++) {
                        w[k] = win[SKW(r0 + k)];
                    }
                    int j = 0;
                    for (; j + T <= L; j += T) {
#pragma unroll
                        for (int k = 0; k < T; k++) {
                            w[T + k] = win[SKW(r0 + j + T + k)];
                        }
                        float tv[T];
#pragma unroll
                        for (int q = 0; q < T; q += 4) {
                            float4 f = *reinterpret_cast<const float4 *>(tpl + j + q);
                            tv[q] = f.x;
                            tv[q + 1] = f.y;
                            tv[q + 2] = f.z;
                            tv[q + 3] = f.w;
                        }
#pragma unroll
                        for (int jj = 0; jj < T; jj++) {
#pragma unroll
                            for (int k = 0; k < T; k++) {
                                d[k] = fmaf(tv[jj], w[jj + k], d[k]);
                            }
                        }
#pragma unroll
                        for (int k = 0; k < T; k++) {
                            w[k] = w[T + k];
                        }
                    }
                    for (; j < L; j++) {
                        float t = tpl[j];
#pragma unroll
                        for (int k = 0; k < T; k++) {
                            d[k] = fmaf(t, w[k], d[k]);
                        }
#pragma unroll
                        for (int k = 0; k < T - 1; k++) {
                            w[k] = w[k + 1];
                        }
                        w[T - 1] = win[SKW(r0 + j + T)];
                    }
                } else {
                    float w[2 * (T - 1) + 1];
#pragma unroll
                    for (int m = 0; m < 2 * (T - 1); m++) {
                        w[m] = win[SKW(r0 + m)];
                    }
                    for (int j = 0; j < L; j++) {
                        w[2 * (T - 1)] = win[SKW(r0 + j + 2 * (T - 1))];
                        float t = tpl[j];
#pragma unroll
                        for (int k = 0; k < T; k++) {
                            d[k] = fmaf(t, w[2 * k], d[k]);
                        }
#pragma unroll
                        for (int m = 0; m < 2 * (T - 1); m++) {
                            w[m] = w[m + 1];
                        }
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < T; k++) {
                int p = c0 + r0 + STEP * k;
                if (p < nl) {
                    long long a = base + p;
                    float ev = NEGF, evn = NEGF;
                    if (ok && a >= 0 && a + L <= n_obs) {
                        lag_ev(d[k], a, L, e2, sg, scale, mode, &ev, &evn);
                    }
                    if (mode == 1) {
                        out[off[i] + p] = ev;
                    } else {
                        best = fmaxf(best, ev);
                        bestn = fmaxf(bestn, evn);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (mode == 0 || mode == 2) {
        best = block_max(best, red);
        if (mode == 2) {
            bestn = block_max(bestn, red);
        }
        if (threadIdx.x == 0) {
            out[i] = best;
            if (mode == 2) {
                out[gridDim.x + i] = bestn;
            }
        }
    }
}

/* the k_evidence_sh launch for these tasks, or 0 when the window does not fit in shared memory (k_evidence then) */
typedef void (*ev_kernel)(const float *, long long, const float *, long long, const double *, const int *,
                          const int *, const int *, const long long *, const int *, const int *, const long long *,
                          const int *, const float *, int, const long long *, float *, int);

static int sh_plan(int step, int maxL, int nlmax, int *bd, size_t *shm, int *tpl_cap, ev_kernel *fn)
{
    static int tile = -1, old = -1;
    if (old < 0) {
        const char *e = getenv("MTCUF_GPU_OLD");
        old = e && *e && *e != '0';
        const char *t = getenv("MTCUF_GPU_TILE");
        tile = t && atoi(t) == 16 ? 16 : 8;
    }
    if (old || (step != 1 && step != 2)) {
        return 0;
    }
    int per = tile * step, groups = (nlmax + per - 1) / per;
    int b = groups <= 64 ? 64 : groups <= 128 ? 128 : 256;
    int cap = (maxL + 3) & ~3;
    long long wn = (long long)b * per + maxL + 2 * tile;
    size_t need = sizeof(float) * (64 + (size_t)cap + (size_t)(wn + (wn >> 5) + 1));
    if (need > 99 * 1024) {
        return 0;
    }
    *bd = b;
    *shm = need;
    *tpl_cap = cap;
    if (tile == 16) {
        *fn = step == 1 ? k_evidence_sh<16, 1> : k_evidence_sh<16, 2>;
    } else {
        *fn = step == 1 ? k_evidence_sh<8, 1> : k_evidence_sh<8, 2>;
    }
    return 1;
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

/* The decoder asks for evidence hundreds of times per clip on the same observation. Uploading it (with its energy
 * prefix sums, recomputed on the CPU) and allocating every buffer on every call cost more than the kernel, and the
 * driver serialises cudaMalloc/cudaFree across threads and jobs. Observations are kept on the device by a hash of
 * their samples (LRU, never evicted while a call uses them) and per-call task buffers come from a pool, so a
 * steady-state call is a few small copies and one launch. Results are unchanged: the kernel gets the same inputs. */
#define OBS_CACHE 8
#define TASK_POOL 64
struct ObsEntry {
    unsigned long long hash, used;
    long long n;
    float *d_obs;
    double *d_e2;
    int users;
};
struct TaskBufs {
    int cap_task;
    long long cap_out;
    int *d_unit, *d_nlag, *d_slen, *d_srev;
    long long *d_w0, *d_off, *d_sst;
    float *d_sign, *d_out;
};
static ObsEntry g_obs[OBS_CACHE];
static unsigned long long g_tick;
static TaskBufs *g_pool[TASK_POOL];
static int g_npool;
static std::mutex g_mu;

static unsigned long long obs_hash(const float *obs, long long n)
{
    const unsigned int *w = (const unsigned int *)obs;
    unsigned long long h = 1469598103934665603ULL ^ (unsigned long long)n;
    for (long long i = 0; i < n; i++) {
        h = (h ^ w[i]) * 1099511628211ULL;
    }
    return h;
}

static void task_free(TaskBufs *b)
{
    cudaFree(b->d_unit);
    cudaFree(b->d_nlag);
    cudaFree(b->d_slen);
    cudaFree(b->d_srev);
    cudaFree(b->d_w0);
    cudaFree(b->d_off);
    cudaFree(b->d_sst);
    cudaFree(b->d_sign);
    cudaFree(b->d_out);
    memset(b, 0, sizeof(*b));
}

static cudaError_t task_reserve(TaskBufs *b, int ntask, long long nout)
{
    cudaError_t e = cudaSuccess;
    if (b->cap_task < ntask) {
        long long keep_out = b->cap_out;
        float *out = b->d_out;
        b->d_out = NULL;
        task_free(b);
        b->d_out = out;
        b->cap_out = keep_out;
        int n = ntask < 64 ? 64 : ntask;
        if ((e = cudaMalloc(&b->d_unit, sizeof(int) * n)) != cudaSuccess ||
            (e = cudaMalloc(&b->d_nlag, sizeof(int) * n)) != cudaSuccess ||
            (e = cudaMalloc(&b->d_slen, sizeof(int) * n)) != cudaSuccess ||
            (e = cudaMalloc(&b->d_srev, sizeof(int) * n)) != cudaSuccess ||
            (e = cudaMalloc(&b->d_w0, sizeof(long long) * n)) != cudaSuccess ||
            (e = cudaMalloc(&b->d_off, sizeof(long long) * n)) != cudaSuccess ||
            (e = cudaMalloc(&b->d_sst, sizeof(long long) * n)) != cudaSuccess ||
            (e = cudaMalloc(&b->d_sign, sizeof(float) * n)) != cudaSuccess) {
            return e;
        }
        b->cap_task = n;
    }
    if (b->cap_out < nout) {
        cudaFree(b->d_out);
        b->d_out = NULL;
        long long n = nout < 256 ? 256 : nout;
        if ((e = cudaMalloc(&b->d_out, sizeof(float) * n)) != cudaSuccess) {
            b->cap_out = 0;
            return e;
        }
        b->cap_out = n;
    }
    return e;
}

static int evidence_impl(const float *obs, long long n_obs, int ntask, const int *unit, const long long *sst,
                         const int *slen, const int *srev, const long long *w0, const int *nlag, const float *sign,
                         int mode, const long long *off, float *out, char *err, int errlen)
{
    int rc = 0;
    int slot = -1;
    float *d_obs = NULL, *t_obs = NULL;
    double *d_e2 = NULL, *t_e2 = NULL;
    double *e2 = NULL;
    TaskBufs *b = NULL;
    unsigned long long h = obs_hash(obs, n_obs);
    long long nout = mode == 1 ? 0 : ((mode & 255) == 2 ? 2LL * ntask : ntask);
    int maxL = 1, nlmax = 1, bd = THREADS, tpl_cap = 0, use_sh = 0;
    ev_kernel fn = NULL;
    size_t shm = 0;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        for (int i = 0; i < OBS_CACHE; i++) {
            if (g_obs[i].d_obs && g_obs[i].hash == h && g_obs[i].n == n_obs) {
                slot = i;
                g_obs[i].users++;
                g_obs[i].used = ++g_tick;
                break;
            }
        }
        b = g_npool ? g_pool[--g_npool] : NULL;
    }
    if (!b) {
        b = (TaskBufs *)calloc(1, sizeof(TaskBufs));
    }
    if (slot < 0) {
        e2 = (double *)malloc(sizeof(double) * (n_obs + 1));
        e2[0] = 0.0;
        for (long long t = 0; t < n_obs; t++) {
            e2[t + 1] = e2[t] + (double)obs[t] * obs[t];
        }
        CKF(cudaMalloc(&t_obs, sizeof(float) * n_obs));
        CKF(cudaMalloc(&t_e2, sizeof(double) * (n_obs + 1)));
        CKF(cudaMemcpy(t_obs, obs, sizeof(float) * n_obs, cudaMemcpyHostToDevice));
        CKF(cudaMemcpy(t_e2, e2, sizeof(double) * (n_obs + 1), cudaMemcpyHostToDevice));
        std::lock_guard<std::mutex> lk(g_mu);
        int hit = -1, victim = -1;
        for (int i = 0; i < OBS_CACHE; i++) {
            if (g_obs[i].d_obs && g_obs[i].hash == h && g_obs[i].n == n_obs) {
                hit = i;
            }
            if (!g_obs[i].d_obs) {
                if (victim < 0 || g_obs[victim].d_obs) {
                    victim = i;
                }
            } else if (g_obs[i].users == 0 && (victim < 0 || (g_obs[victim].d_obs && g_obs[i].used < g_obs[victim].used))) {
                victim = i;
            }
        }
        if (hit >= 0) {  /* another call uploaded the same observation meanwhile: use it, drop ours below */
            slot = hit;
            g_obs[hit].users++;
            g_obs[hit].used = ++g_tick;
        } else if (victim >= 0) {
            cudaFree(g_obs[victim].d_obs);
            cudaFree(g_obs[victim].d_e2);
            g_obs[victim].hash = h;
            g_obs[victim].n = n_obs;
            g_obs[victim].d_obs = t_obs;
            g_obs[victim].d_e2 = t_e2;
            g_obs[victim].users = 1;
            g_obs[victim].used = ++g_tick;
            slot = victim;
            t_obs = NULL;
            t_e2 = NULL;
        }
    }
    d_obs = slot >= 0 ? g_obs[slot].d_obs : t_obs;
    d_e2 = slot >= 0 ? g_obs[slot].d_e2 : t_e2;
    for (int i = 0; i < ntask; i++) {
        int L = sst ? slen[i] : h_udu[unit[i]];
        if (L > maxL && L <= MAX_UNIT) {
            maxL = L;
        }
        if (nlag[i] > nlmax) {
            nlmax = nlag[i];
        }
        if (mode == 1 && off[i] + nlag[i] > nout) {
            nout = off[i] + nlag[i];
        }
    }
    use_sh = sh_plan((mode >> 8) > 0 ? (mode >> 8) : 1, maxL, nlmax, &bd, &shm, &tpl_cap, &fn);
    if (!use_sh) {
        shm = sizeof(float) * (64 + (size_t)maxL);
    }
    if (shm > 48 * 1024) {
        /* The limit belongs to the FUNCTION, not the launch, and the decoder's chunk threads launch concurrently:
         * a smaller call setting it between a bigger call's set and launch failed that launch with "invalid
         * argument". So it is only ever raised, under the lock. */
        static const void *set_fn[8];
        static size_t set_shm[8];
        const void *key = use_sh ? (const void *)fn : (const void *)k_evidence;
        std::lock_guard<std::mutex> lk(g_mu);
        int i = 0;
        while (i < 8 && set_fn[i] && set_fn[i] != key) {
            i++;
        }
        if (i == 8 || set_shm[i] < shm) {
            if (use_sh) {
                CKF(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm));
            } else {
                CKF(cudaFuncSetAttribute(k_evidence, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm));
            }
            if (i < 8) {
                set_fn[i] = key;
                set_shm[i] = shm;
            }
        }
    }
    if (!b) {
        snprintf(err, errlen, "evidence: out of host memory");
        rc = -1;
        goto done;
    }
    CKF(task_reserve(b, ntask, nout));
    if (sst) {
        CKF(cudaMemcpy(b->d_sst, sst, sizeof(long long) * ntask, cudaMemcpyHostToDevice));
        CKF(cudaMemcpy(b->d_slen, slen, sizeof(int) * ntask, cudaMemcpyHostToDevice));
        if (srev) {
            CKF(cudaMemcpy(b->d_srev, srev, sizeof(int) * ntask, cudaMemcpyHostToDevice));
        }
    } else {
        CKF(cudaMemcpy(b->d_unit, unit, sizeof(int) * ntask, cudaMemcpyHostToDevice));
    }
    CKF(cudaMemcpy(b->d_nlag, nlag, sizeof(int) * ntask, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(b->d_w0, w0, sizeof(long long) * ntask, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(b->d_sign, sign, sizeof(float) * ntask, cudaMemcpyHostToDevice));
    if (mode == 1) {
        CKF(cudaMemcpy(b->d_off, off, sizeof(long long) * ntask, cudaMemcpyHostToDevice));
    }
    if (use_sh) {
        fn<<<ntask, bd, shm>>>(d_tom, g_ntom, d_obs, n_obs, d_e2, d_ust, d_udu, sst ? NULL : b->d_unit,
                               sst ? b->d_sst : NULL, sst ? b->d_slen : NULL, (sst && srev) ? b->d_srev : NULL,
                               b->d_w0, b->d_nlag, b->d_sign, mode, mode == 1 ? b->d_off : NULL, b->d_out, tpl_cap);
    } else {
        k_evidence<<<ntask, THREADS, shm>>>(d_tom, g_ntom, d_obs, n_obs, d_e2, d_ust, d_udu, sst ? NULL : b->d_unit,
                                            sst ? b->d_sst : NULL, sst ? b->d_slen : NULL,
                                            (sst && srev) ? b->d_srev : NULL, b->d_w0, b->d_nlag, b->d_sign, mode,
                                            mode == 1 ? b->d_off : NULL, b->d_out);
    }
    CKF(cudaGetLastError());
    CKF(cudaMemcpy(out, b->d_out, sizeof(float) * nout, cudaMemcpyDeviceToHost));
done:
    {
        std::lock_guard<std::mutex> lk(g_mu);
        if (slot >= 0) {
            g_obs[slot].users--;
        }
        if (b && g_npool < TASK_POOL) {
            g_pool[g_npool++] = b;
            b = NULL;
        }
    }
    if (b) {
        task_free(b);
        free(b);
    }
    cudaFree(t_obs);
    cudaFree(t_e2);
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

/* ---------------------------------------------------------------- tensor-core first pass (mt_maxima_tc)
   What gpu_evidence mode 2 gives over every lag of the clip (w0 0, nlag n_obs - L + 1), for Find units' first pass.
   The clip's sliding windows are a Hankel matrix H (lag x sample), so every unit's correlation at a block of lags is
   one matrix product H (TM x Lpad) . T (Lpad x units): FP16 in, FP32 sums, on the tensor cores (cuBLAS). Units are
   grouped by length rounded up to TC_PAD so T is dense; a kernel then divides each column by the clip's energy over
   the lag (from the same double prefix sums as k_evidence) and keeps each unit's max and min. FP16 inputs: not the
   same bits as k_evidence (the NCC moves by about 1e-3). The clip is scaled to unit RMS first (NCC does not change). */
#define TC_TM 8192
#define TC_PAD 64
#define TC_NB 1024

static cublasHandle_t g_blas;

__global__ void k_tc_tpl(const float *tom, long long ntom, const int *ust, const int *udu, const int *unit,
                         const int *order, int lpad, __half *T)
{
    __shared__ float red[33];
    int u = unit[order[blockIdx.x]];
    long long s0 = ust[u];
    int L = udu[u];
    bool ok = L > 0 && L <= lpad && s0 >= 0 && s0 + L <= ntom;
    float acc = 0.0f;
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        acc += ok ? tom[s0 + j] : 0.0f;
    }
    float mean = block_sum(acc, red) / (L > 0 ? L : 1);
    acc = 0.0f;
    for (int j = threadIdx.x; j < L; j += blockDim.x) {
        float v = ok ? tom[s0 + j] - mean : 0.0f;
        acc += v * v;
    }
    float inv = rsqrtf(block_sum(acc, red) + 1e-24f);
    __half *col = T + (long long)blockIdx.x * lpad;
    for (int j = threadIdx.x; j < lpad; j += blockDim.x) {
        col[j] = __float2half(ok && j < L ? (tom[s0 + j] - mean) * inv : 0.0f);
    }
}

__global__ void k_tc_half(const float *x, long long n, float scale, __half *out)
{
    for (long long k = blockIdx.x * (long long)blockDim.x + threadIdx.x; k < n; k += (long long)gridDim.x * blockDim.x) {
        out[k] = __float2half(x[k] * scale);
    }
}

/* H[a + j * tm] = x[a0 + a + j]: column j is the clip from a0 + j */
__global__ void k_tc_hankel(const __half *x, long long n, long long a0, int tm, int lmax, __half *H)
{
    long long total = (long long)tm * lmax;
    for (long long k = blockIdx.x * (long long)blockDim.x + threadIdx.x; k < total;
         k += (long long)gridDim.x * blockDim.x) {
        long long s = a0 + k % tm + k / tm;
        H[k] = s < n ? x[s] : __float2half(0.0f);
    }
}

/* one block per unit (column of C): max and min of C / norm over the lags of this block where the unit fits */
__global__ void k_tc_max(const __half *C, int tm, long long a0, long long n_obs, const double *e2, const int *Lcol,
                         float *hi, float *lo)
{
    __shared__ float red[33];
    int c = blockIdx.x, L = Lcol[c];
    const __half *col = C + (long long)c * tm;
    float mx = NEGF, mn = NEGF;
    for (int a = threadIdx.x; a < tm; a += blockDim.x) {
        long long s = a0 + a;
        if (L > 0 && s + L <= n_obs) {
            float e = (float)(e2[s + L] - e2[s]);
            float r = __half2float(col[a]) / (sqrtf(e > 0.0f ? e : 0.0f) + 1e-9f);
            mx = fmaxf(mx, r);
            mn = fmaxf(mn, -r);
        }
    }
    mx = block_max(mx, red);
    mn = block_max(mn, red);
    if (threadIdx.x == 0) {
        hi[c] = fmaxf(hi[c], mx);
        lo[c] = fmaxf(lo[c], mn);
    }
}

__global__ void k_tc_fill(float *p, int n, float v)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) {
        p[k] = v;
    }
}

extern "C" int gpu_maxima_tc(const float *obs, long long n_obs, int ntask, const int *unit, float *out, char *err,
                             int errlen)
{
    int rc = 0;
    float *d_obs = NULL, *d_hi = NULL, *d_lo = NULL;
    __half *d_x = NULL, *d_T = NULL, *d_H = NULL, *d_C = NULL;
    double *d_e2 = NULL;
    int *d_unit = NULL, *d_order = NULL, *d_L = NULL;
    long long *toff = NULL;
    int *order = NULL, *Ls = NULL, *lpad = NULL;
    float *hi = NULL, *lo = NULL;
    double *e2 = (double *)malloc(sizeof(double) * (n_obs + 1));
    double ss = 0.0;
    for (long long t = 0; t < n_obs; t++) {
        ss += (double)obs[t] * obs[t];
    }
    /* unit RMS: the FP16 clip keeps its precision whatever the level; the energies are of the same scaled clip */
    float scale = ss > 0.0 ? (float)(1.0 / sqrt(ss / (double)n_obs)) : 1.0f;
    e2[0] = 0.0;
    for (long long t = 0; t < n_obs; t++) {
        double v = (double)(obs[t] * scale);
        e2[t + 1] = e2[t] + v * v;
    }
    order = (int *)malloc(sizeof(int) * ntask);
    Ls = (int *)malloc(sizeof(int) * ntask);
    lpad = (int *)malloc(sizeof(int) * ntask);
    toff = (long long *)malloc(sizeof(long long) * (ntask + 1));
    hi = (float *)malloc(sizeof(float) * ntask);
    lo = (float *)malloc(sizeof(float) * ntask);
    int lmax = TC_PAD;
    for (int i = 0; i < ntask; i++) {
        int L = h_udu[unit[i]];
        Ls[i] = L > 0 && L <= MAX_UNIT && L <= n_obs ? L : 0;
        lpad[i] = Ls[i] ? (Ls[i] + TC_PAD - 1) / TC_PAD * TC_PAD : TC_PAD;
        order[i] = i;
        if (lpad[i] > lmax) {
            lmax = lpad[i];
        }
    }
    /* tasks sorted by padded length (counting sort over the TC_PAD steps), so each length is one dense block of T */
    {
        int nb = MAX_UNIT / TC_PAD + 2;
        int *cnt = (int *)calloc(nb + 1, sizeof(int));
        for (int i = 0; i < ntask; i++) {
            cnt[lpad[i] / TC_PAD + 1]++;
        }
        for (int b = 0; b < nb; b++) {
            cnt[b + 1] += cnt[b];
        }
        for (int i = 0; i < ntask; i++) {
            order[cnt[lpad[i] / TC_PAD]++] = i;
        }
        free(cnt);
    }
    int *Lsorted = (int *)malloc(sizeof(int) * ntask);
    toff[0] = 0;
    for (int b = 0; b < ntask; b++) {
        Lsorted[b] = Ls[order[b]];
        toff[b + 1] = toff[b] + lpad[order[b]];
    }
    int tm = n_obs < TC_TM ? (int)((n_obs + 7) / 8 * 8) : TC_TM;
    if (!g_blas) {
        if (cublasCreate(&g_blas) != CUBLAS_STATUS_SUCCESS) {
            snprintf(err, errlen, "cublasCreate failed");
            rc = -1;
            goto done;
        }
    }
    CKF(cudaMalloc(&d_obs, sizeof(float) * n_obs));
    CKF(cudaMalloc(&d_x, sizeof(__half) * n_obs));
    CKF(cudaMalloc(&d_e2, sizeof(double) * (n_obs + 1)));
    CKF(cudaMalloc(&d_unit, sizeof(int) * ntask));
    CKF(cudaMalloc(&d_order, sizeof(int) * ntask));
    CKF(cudaMalloc(&d_L, sizeof(int) * ntask));
    CKF(cudaMalloc(&d_hi, sizeof(float) * ntask));
    CKF(cudaMalloc(&d_lo, sizeof(float) * ntask));
    CKF(cudaMalloc(&d_T, sizeof(__half) * toff[ntask]));
    CKF(cudaMalloc(&d_H, sizeof(__half) * (size_t)tm * lmax));
    CKF(cudaMalloc(&d_C, sizeof(__half) * (size_t)tm * TC_NB));
    CKF(cudaMemcpy(d_obs, obs, sizeof(float) * n_obs, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_e2, e2, sizeof(double) * (n_obs + 1), cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_unit, unit, sizeof(int) * ntask, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_order, order, sizeof(int) * ntask, cudaMemcpyHostToDevice));
    CKF(cudaMemcpy(d_L, Lsorted, sizeof(int) * ntask, cudaMemcpyHostToDevice));
    k_tc_half<<<1024, 256>>>(d_obs, n_obs, scale, d_x);
    k_tc_fill<<<(ntask + 255) / 256, 256>>>(d_hi, ntask, NEGF);
    k_tc_fill<<<(ntask + 255) / 256, 256>>>(d_lo, ntask, NEGF);
    /* each padded length: its templates, one column each */
    for (int b0 = 0; b0 < ntask;) {
        int lp = lpad[order[b0]], b1 = b0;
        while (b1 < ntask && lpad[order[b1]] == lp) {
            b1++;
        }
        k_tc_tpl<<<b1 - b0, 128>>>(d_tom, g_ntom, d_ust, d_udu, d_unit, d_order + b0, lp, d_T + toff[b0]);
        b0 = b1;
    }
    CKF(cudaGetLastError());
    for (long long a0 = 0; a0 < n_obs; a0 += tm) {
        k_tc_hankel<<<2048, 256>>>(d_x, n_obs, a0, tm, lmax, d_H);
        for (int b0 = 0; b0 < ntask;) {
            int lp = lpad[order[b0]], b1 = b0;
            while (b1 < ntask && lpad[order[b1]] == lp) {
                b1++;
            }
            for (int c0 = b0; c0 < b1; c0 += TC_NB) {
                int nc = b1 - c0 < TC_NB ? b1 - c0 : TC_NB;
                const float one = 1.0f, zero = 0.0f;
                cublasStatus_t st = cublasGemmEx(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, tm, nc, lp, &one, d_H, CUDA_R_16F,
                                                 tm, d_T + toff[c0], CUDA_R_16F, lp, &zero, d_C, CUDA_R_16F, tm,
                                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS) {
                    snprintf(err, errlen, "cublasGemmEx failed (%d)", (int)st);
                    rc = -1;
                    goto done;
                }
                k_tc_max<<<nc, 256>>>(d_C, tm, a0, n_obs, d_e2, d_L + c0, d_hi + c0, d_lo + c0);
            }
            b0 = b1;
        }
    }
    CKF(cudaGetLastError());
    CKF(cudaMemcpy(hi, d_hi, sizeof(float) * ntask, cudaMemcpyDeviceToHost));
    CKF(cudaMemcpy(lo, d_lo, sizeof(float) * ntask, cudaMemcpyDeviceToHost));
    for (int b = 0; b < ntask; b++) {
        int i = order[b];
        float sc = sqrtf(Ls[i] / 80.0f);
        out[i] = hi[b] > NEGF ? atanhf(fminf(fmaxf(hi[b], -0.99f), 0.99f)) * sc : NEGF;
        out[ntask + i] = lo[b] > NEGF ? atanhf(fminf(fmaxf(lo[b], -0.99f), 0.99f)) * sc : NEGF;
    }
done:
    cudaFree(d_obs);
    cudaFree(d_x);
    cudaFree(d_e2);
    cudaFree(d_unit);
    cudaFree(d_order);
    cudaFree(d_L);
    cudaFree(d_hi);
    cudaFree(d_lo);
    cudaFree(d_T);
    cudaFree(d_H);
    cudaFree(d_C);
    free(e2);
    free(order);
    free(Ls);
    free(lpad);
    free(toff);
    free(hi);
    free(lo);
    free(Lsorted);
    return rc;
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
