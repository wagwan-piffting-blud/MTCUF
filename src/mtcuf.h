#ifndef MTCUF_H
#define MTCUF_H

#if defined(_WIN32)
#ifdef MTCUF_BUILD
#define MT_API __declspec(dllexport)
#else
#define MT_API __declspec(dllimport)
#endif
#else
#define MT_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define MT_NEG (-1e30f)

/* Load tom8 (float32 PCM) and the unit table (units.bin), band-pass tom8 with the given SOS cascade
   (nsec x 6, scipy layout) zero-phase on all cores, and upload it to the GPU. 0 = ok. */
MT_API int mt_open(const char *tom8_f32, const char *units_bin, const double *sos, int nsec);
MT_API void mt_close(void);
MT_API int mt_nunits(void);
MT_API const char *mt_error(void);

/* OpenMP threads used inside each decode / confidence call (0 = all cores). Set 1 when the caller runs many decodes
   concurrently from its own threads. */
MT_API void mt_set_threads(int n);

/* Same zero-phase band-pass on an arbitrary signal (multithreaded for long inputs). */
MT_API void mt_bandpass(const float *x, int n, float *y);

/* Coherent evidence of tom8 units against band-passed observation buffer obs (several takes may be concatenated).
   Task i: unit[i] placed at every start w0[i] + p, p < nlag[i]; evidence = atanh(clip(sign[i] * NCC)) * sqrt(L / 80).
   mode 0: out[i] = max over p.  mode 1: out[off[i] + p] = evidence (off[i] = output offset of task i). */
MT_API int mt_evidence(const float *obs, long long n_obs, int ntask, const int *unit, const long long *w0,
                       const int *nlag, const float *sign, int mode, const long long *off, float *out);
/* mt_evidence for arbitrary tom8 spans (start sst[i], length slen[i] <= 12000), e.g. a whole contiguous run;
   srev[i] != 0 (srev may be NULL) scores the span time-reversed: a decoy with the same length, spectrum and
   periodicity that is never actually present. */
MT_API int mt_evidence_span(const float *obs, long long n_obs, int ntask, const long long *sst, const int *slen,
                            const int *srev, const long long *w0, const int *nlag, const float *sign, int mode,
                            const long long *off, float *out);

/* Sample-exact semi-Markov tiling. P layers; layer k has nopt[k] options (flattened order); S holds one evidence map of
   length R per option (relative start coordinate); dur/pred per option (pred = index of the u-1 option in the previous
   layer or -1). First option starts in [s_lo, s_hi]; non-contiguous joins may slip +-D samples; contiguous u -> u+1
   joins are exact and earn beta. Option (fk, fi) is forbidden when fk >= 0. Returns the best score (MT_NEG if none) and
   the option index per layer in seq (may be NULL). */
MT_API double mt_decode(int P, const int *nopt, const float *S, int R, const int *dur, const int *pred, int s_lo,
                        int s_hi, int D, float beta, int fk, int fi, int *seq);

/* Per-layer confidence: score(best) - score(best with seq[k] forbidden) (99 if nothing else fits), from one forward
   and one backward pass. */
MT_API void mt_confidence(int P, const int *nopt, const float *S, int R, const int *dur, const int *pred, int s_lo,
                          int s_hi, int D, float beta, const int *seq, double *conf);

/* Sparse variants: option o's evidence is maps[soff[o] + (r - sr0[o])] for r in [sr0[o], sr0[o] + slen[o]), MT_NEG
   elsewhere (the GPU's mode-1 output can be passed as is). R = length of the relative axis. Dc > 0 lets contiguous
   u -> u+1 joins slip +-Dc too (stations whose TTS speed WSOLA-time-scales the units; pass dur already scaled). */
MT_API double mt_decode_sparse(int P, const int *nopt, const float *maps, const long long *soff, const int *sr0,
                               const int *slen, int R, const int *dur, const int *pred, int s_lo, int s_hi, int D,
                               int Dc, float beta, int fk, int fi, int *seq);
/* mt_decode_sparse (nothing forbidden) that also returns each layer's chosen start on the relative axis in tst. */
MT_API double mt_decode_sparse_t(int P, const int *nopt, const float *maps, const long long *soff, const int *sr0,
                                 const int *slen, int R, const int *dur, const int *pred, int s_lo, int s_hi, int D,
                                 int Dc, float beta, int *seq, int *tst);
MT_API void mt_confidence_sparse(int P, const int *nopt, const float *maps, const long long *soff, const int *sr0,
                                 const int *slen, int R, const int *dur, const int *pred, int s_lo, int s_hi, int D,
                                 int Dc, float beta, const int *seq, double *conf);
/* mt_confidence_sparse + thr[option] = best complete-path score through that option (flat, layer order). */
MT_API void mt_through_sparse(int P, const int *nopt, const float *maps, const long long *soff, const int *sr0,
                              const int *slen, int R, const int *dur, const int *pred, int s_lo, int s_hi, int D,
                              int Dc, float beta, const int *seq, double *conf, double *thr);

/* WSOLA frame tracker (src/mtcuf_frame.c, kernel in mtcuf_gpu.cu).
   Emissions: task i = unit[i] over nf[i] output frames; frame f's take window = obs[t0[i] + f*hop, + win) (t0 already
   includes the (80 - win) / 2 centring), compared with the band-passed tom8 window at ust[unit] + 2*qi + (80 - win)/2,
   qi < nq[i]; out[eoff[i] + f*nq[i] + qi] = atanh(clip(sign * Hann-weighted NCC)), MT_NEG off tom8. */
MT_API int mt_frame_evidence(const float *obs, long long n_obs, int ntask, const int *unit, const long long *t0,
                             const int *nf, const int *nq, const float *sign, const long long *eoff, int hop, int win,
                             float *out);
/* Candidate ranking: out[i] = max of the same emissions over task i's frames and offsets. */
MT_API int mt_frame_max(const float *obs, long long n_obs, int ntask, const int *unit, const long long *t0,
                        const int *nf, const int *nq, const float *sign, int hop, int win, float *out);
/* Viterbi over P layers of options (flattened; option g has nq[g] offsets of 2 samples, active frames [ka, ka+nf),
   emissions E + eoff[g], pred = local index of the u-1 contiguous option in the previous layer or -1). Per frame q
   advances by d in [dmin, dmax] (even), d = hop free, others cost pen; leaving an option enters the next layer at
   q' = q + d - 2*nq, + beta via pred. Returns the best score; seq = local option per layer, ent = entry frame per
   layer, path (path_n frames): frame, global option, qi (buffers >= K). */
MT_API double mt_frame_decode(int P, const int *nopt, int K, const int *nq, const int *ka, const int *nf,
                              const long long *eoff, const float *E, const int *pred, int hop, int dmin, int dmax,
                              float pen, float beta, int *seq, int *ent, int *path_n, int *pk, int *pg, int *pq);
/* conf[j] = best - best path through any other option of layer j (forward + backward pass); _rerun = the same by
   re-running the Viterbi with seq[j] forbidden (one pass per layer, OpenMP with `threads`), kept for parity. */
MT_API void mt_frame_confidence_rerun(int P, const int *nopt, int K, const int *nq, const int *ka, const int *nf,
                                      const long long *eoff, const float *E, const int *pred, int hop, int dmin,
                                      int dmax, float pen, float beta, double best, const int *seq, double *conf,
                                      int threads);
MT_API void mt_frame_confidence(int P, const int *nopt, int K, const int *nq, const int *ka, const int *nf,
                                const long long *eoff, const float *E, const int *pred, int hop, int dmin, int dmax,
                                float pen, float beta, double best, const int *seq, double *conf, int threads);
/* mt_frame_confidence + thr_out[g] = best complete-path score through global option g (NULL = not wanted). */
MT_API void mt_frame_through(int P, const int *nopt, int K, const int *nq, const int *ka, const int *nf,
                             const long long *eoff, const float *E, const int *pred, int hop, int dmin, int dmax,
                             float pen, float beta, double best, const int *seq, double *conf, int threads,
                             double *thr_out);

#ifdef __cplusplus
}
#endif

#endif
