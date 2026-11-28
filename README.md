# MTCUF -- Multi-Take Coherent (or Concatenative) Unit Forensics

Identifies **which recorded units** Speechify 2.1.5 (NWS CRS "Tom"/"Donna") concatenated for a word, from broadcast archive recordings, and says how sure it is. 2.1.5 plays tom8 samples verbatim (no prosody modification), so the true unit is **waveform-coherent** with the broadcast. A different recording of the same half-phone looks the same on a spectrogram but is incoherent: different glottal timing and phase. That difference survives the radio channel.

## Downloads for the CRS Wayback Machine/CRS Archive

Looking for the CRS Wayback Machine/CRS Archive audio?

- DIRECT CRS Wayback Machine audio: [Download from Internet Archive](https://archive.org/details/crs-wayback-archive).
- Off-Air CRS Archive audio: [Download from Google Drive](https://drive.google.com/drive/folders/1ADyB0wB8_RL4XS_OQOT6Hdo4fdEA3bc4).

Neither folder is **required** to run the decoder, but they are the primary sources of data for the Speechify 2.1.5 recreation effort/project. See [the Speechify 2.1.5/Speechify 3.0.5 project on GitHub](https://github.com/wagwan-piffting-blud/Speechify).

## Layout

| Path | What |
|---|---|
| `src/` | engine: `mtcuf_gpu.cu` (CUDA evidence kernel), `mtcuf_core.c` (tom8 band-pass, semi-Markov decoder, confidence; OpenMP), `mtcuf.h` (C API) |
| `mtcuf/` | Python package: `engine` (ctypes wrapper), `voicedb` (vendored tom8.vdb / tom.vin readers, unit table), `paths`, `prepare`, `reference` (pure-Python engine for parity) |
| `tools/` | `cut_cues.py` (CRS cues -> clips), `phase_b.py` (decode a word from real takes), `headtohead.py` (decoder-free run check), `compare_b.py` / `same_takes.py` (compare reports), `uid_labels.py`, `parity.py`, `bench_gpu.py` |
| `specs/` | Phase B word specs (`transmitted.json`) |
| `research/` | the experiment record that led here (Phase A simulation, spectral decoders, coherence tests, severity calibration) |
| `data/` | git-ignored: run outputs |

## Setup (once)

1. Build the DLL/Shared Object (VS 2022 C++ tools + CUDA 12.9; driver 576.x supports CUDA <= 12.9): `.\build.bat` -> `mtcuf\mtcuf.dll`. Zero warnings expected. Override `CUDA_PATH_MTCUF` / `MTCUF_ARCH` (default `sm_89`, RTX 40xx) for other machines. Every machine is different in hardware, so pre-compiled binaries are not provided. The Python package is pure-Python and does not need to be rebuilt.
2. Prepare the data: `python -m mtcuf.prepare` -> `data\tom8.f32` (2.06 h, float32) and `data\units.bin` (169,579 units, 46 labels). Needs the Speechify voice (`en-US\tom\tom8.vdb`, `tom.vin`) and `spfy_dump_voice.exe` (unit labels).
3. Check: `python tools\parity.py` -> evidence, decoder (dense, sparse windows, +/- Dc joins) and confidence identical to the Python reference, exit 0.

Requirements: Python with numpy, scipy, soundfile, librosa (research), parselmouth (research). `ffmpeg` on PATH for `cut_cues.py` and the research channel simulator.

## Locations (environment, all optional)

| Variable | Default | Used for |
|---|---|---|
| `MTCUF_DATA` | `<repo>\data` | generated data and outputs |
| `MTCUF_SPEECHIFY` | `~\Documents\Speechify` | `en-US\tom\tom8.vdb`, `tom.vin` (prepare) |
| `MTCUF_SPFY_DUMP` | `<SPEECHIFY>\..\spfy_build32\src\cli\spfy_dump_voice.exe`, else `C:\tmp\spfy_build32\...` | unit labels (prepare) |
| `MTCUF_CRS` | `D:\__crs` | `corpus.db` (opened read-only), `wayback_by_speaker\tom` |
| `MTCUF_WBMATCH` | `C:\tmp\spfy2` | landmark matcher + `wb_match\tom_vs_tom8.json` (research only) |

## Use

Decode a word from archive takes:

```powershell
python tools\cut_cues.py "transmitted" Tom cues\tom_transmitted     # CRS cues -> data\cues\tom_transmitted\clips
python tools\phase_b.py specs\transmitted.json                       # ~27 s (88 takes); writes ...\phase_b.json
python tools\headtohead.py specs\transmitted.json phase_b 61180:61184 160682:160686   # decoder-free run check
python tools\uid_labels.py 26915-26925                               # labels / durations / recording breaks
```

A spec names the cue set, an **anchor** (a contiguous tom8 uid chain that many takes agree on, located per take by full-clip NCC), the half-phone **label set per position** after the anchor (several labels allowed, e.g. `dx`/`t`), and optional **reference chains** to score against. Output per position: units ranked by confidence-weighted votes across takes, the consensus chain, and agreement with each reference.

Python API:

```python
import sys; sys.path.insert(0, r"/home/wags/Documents/mtcuf")
from mtcuf import engine, voicedb
ev = engine.evidence(engine.bandpass(take), units, w0, nlag, sign)          # max evidence per (unit, window), GPU
maps, off = engine.evidence(obs, units, w0, nlag, sign, full=True)        # full evidence maps
score, seq, conf = engine.decode_sparse(maps, nopt, off, sr0, slen, R, dur, pred, 0, 8)
score = engine.decode_sparse(..., score_only=True)                          # no back-pointers: cheapest
score, seq, conf, starts = engine.decode_sparse(..., times=True)            # + chosen start per position
engine.set_threads(1)   # before decoding from a Python thread pool (ctypes releases the GIL)
```

## Method (short)

- **Evidence.** Both sides are band-passed to 200-1800 Hz, the band MP3 and FM keep coherent. Evidence for unit `u` at sample `p` is `atanh(clip(+/- NCC, 0.99)) * sqrt(len/80)`, a Fisher-z weighted by length. Polarity is fixed per take from the anchor.
- **Decoder.** A sample-exact semi-Markov tiling. Each half-phone position picks one unit with exactly its recorded duration. Non-contiguous joins may slip +/- 8 samples; contiguous `u -> u+1` joins are exact and earn a bonus β. The path score is the sum of unit evidence; all paths have the same number of units, so there is no length bias.
- **Confidence.** For each position: the best score minus the best score with that position's pick forbidden. Computed exactly from one forward and one backward pass: every path uses one option per position, so "best with the pick forbidden" is the best forward + backward score through any other option.
- **Takes are decoded separately, then voted.** Each forecast office set its own TTS speed, so takes don't share sample timing, and summing evidence across takes fails.
- **Station speed (`--rho`).** 2.1.5's rate setting WSOLA-time-scales its output (`mtcuf.wsola`: 80-sample Hann frames, hop 40, +/- 80 lag search). Whole-unit NCC survives that; chain timing does not. So speed is a hidden variable: each take is decoded at every rho on the grid (durations * rho, all joins slip +/- 48 samples) and keeps the best score. Simulation (`research/speed_matrix.ps1`): joins at rho 0.9 / 1.15 / 1.3 go from 46 / 61 / 49% to 74 / 83 / 81% exact; +/- 96 adds little and loses accuracy at rho 1.
- **Verify (`--verify`).** Wide slack lets a long contiguous run collect the contiguity bonus at every join even where it is poorly aligned. Where the runner-up's vote weight is ≥ 25% of the top's, the rival contiguous runs over their shared positions are each matched whole (WSOLA-scaled over the rho grid) in every take, within +/- 400 samples of where that take's decode placed them; the run winning more takes gets the positions. ("transmitted": the false 160682-160686 ending loses 9 to 79.)
- **Engine speed.** Each option's scores live only on its own evidence window, the decoder keeps two rolling layers, and join windows use an O(n) sliding maximum, and Python runs one single-threaded decode per core. "transmitted" (88 takes * 14 rho): 255 s -> 27 s, every take decoded identically.

## Research record (`research/`)

These scripts read the same `data/` and `mtcuf` package. Most need the Wayback set and the landmark trace (`MTCUF_CRS`, `MTCUF_WBMATCH`).

| Script | Question it answered |
|---|---|
| `phaseA.py` | Simulated broadcast chain (EQ, 3-band compression, AGC, noise, office speed, MP3) and the spectral scorers M0-M2 (Procrustes multi-take consensus) |
| `phaseA_fail.py` | Why M2 misses: wrong-duration winners |
| `phaseA2.py` | Duration enforcement (passes only with exact boundaries); F0 hurts |
| `phaseA3.py` | Spectral half-phone tiling decoder, fixed-window scoring, joins (`PA3_SPLICE=1`), confidence |
| `sim_clips.py`, `query_simclips.ps1`, `match_stats.py`, `real_by_year.py`, `severity_cal.py` | How harsh is the real archive channel (≈ sev 1.5-2 by landmark statistics) |
| `coherence_test.py`, `coherence_multi.py` | Waveform coherence identifies the exact unit (single take / aligned multi-take) |
| `coh_decode.py` | Coherent tiling decoder in simulation (`CD_SPLICE=1` for joins) |
| `coh_real.py` | First (pure-Python) Phase B; superseded by `tools/phase_b.py` |

Windows note: these scripts rewrite `sys.argv` before importing `phaseA`, and spawn workers inherit the rewritten argv. Extra arguments therefore travel through environment variables (`PA2_JIT`, `PA3_EXTRA`, `CD_SPLICE`, ...).

## GenAI Disclosure Notice: Portions of this repository have been generated using Generative AI tools (Claude Code).
