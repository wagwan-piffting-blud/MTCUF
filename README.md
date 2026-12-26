# MTCUF -- Multi-Take Coherent (or Concatenative) Unit Forensics

MTCUF listens to a recording of Speechify 2.1.5 (the NOAA Weather Radio voices "Tom" and "Donna") and works out **which recorded units** the engine stitched together, half-phone by half-phone, and how sure it is of each one.

It works because 2.1.5 plays its recorded samples verbatim, with no prosody modification. The true unit is therefore **waveform-coherent** with the broadcast. A different recording of the same half-phone looks the same on a spectrogram but is incoherent: different glottal timing and phase. That difference survives MP3 encoding and the radio channel, so MTCUF can tell the two apart where a spectral matcher cannot.

## Who made it

MTCUF was developed as part of the [Speechify 2.1.5 / 3.0.5 recreation project](https://github.com/wagwan-piffting-blud/Speechify) and conceptualized by Wags, with immense help from Claude for the actual code used, specifically for the Speechify project. It is the project's measuring instrument: every claim about how closely a rebuilt voice matches the real 2.1.5 broadcasts rests on MTCUF's decodes of those broadcasts.

## How accurate it is

Tested on 50 renders whose units are known exactly: real NWS product texts (15-60 s each) spoken by Tom through the project's engine, then decoded blind. Two degradations were tested: 24 kbps MP3 (like the Wayback Machine captures) and a simulated off-air chain (random station EQ of +/- 6 dB, phase rotation, noise at 25 dB SNR, then MP3).

| | MP3 | Off-air chain |
|---|---|---|
| half-phones scored | 31,066 | 30,668 |
| exact unit right, all half-phones | **98.2%** | **93.2%** |
| right when confidence >= 1 (share of half-phones) | **100.0%** (93%) | **99.9%** (75%) |
| right when confidence 0.5-1 | 94.2% | 95.6% |
| right when confidence < 0.5 | 55.9% | 53.3% |
| inside a decoded run / at a run's edge | 100.0 / 98.8% | 99.2 / 94.5% |
| 2-unit runs / single isolated units | 98.0 / 84.7% | 88.4 / 60.4% |

Forecast offices could set their own speaking rate, so the same test was repeated at other rates (25 texts each, MP3):

| Rate | Right, all half-phones | Right when confidence >= 1 (share) | Single units right |
|---|---|---|---|
| 80 | 86.8% | 99.8% (68%) | 40.7% |
| 90 | 92.3% | 99.9% (78%) | 53.5% |
| 100 | 98.2% | 100.0% (93%) | 84.7% |
| 110 | 89.1% | 99.8% (71%) | 44.0% |
| 120 | 83.4% | 99.7% (60%) | 33.3% |

**How to read this:** a pick with confidence >= 1 is right 99.7-100% of the time at every rate tested, so treat those as facts and the rest as leads. Off-default rates and rough channels lower the share of confident picks, not their accuracy. Single units that sit alone between joins are the weakest case; units inside a run of consecutive recorded units are the strongest.

Caveat: the test renders only use units that exist in the voice. Real 2.1.5 broadcasts also play some audio that Speechify 3.0.5's Tom lacks (about one half-phone in twenty in the project's test set). MTCUF cannot name a unit its inventory does not hold, so those positions come out low-confidence.

## Downloads for the CRS Wayback Machine/CRS Archive

Looking for the CRS Wayback Machine/CRS Archive audio?

- DIRECT CRS Wayback Machine audio: [Download from Internet Archive](https://archive.org/details/crs-wayback-archive).
- Off-Air CRS Archive audio: [Download from Google Drive](https://drive.google.com/drive/folders/1ADyB0wB8_RL4XS_OQOT6Hdo4fdEA3bc4).

Neither folder is **required** to run the decoder, but they are the primary sources of data for the Speechify 2.1.5 recreation effort/project.

## What you need

- **Linux** (the current build). A Windows build script (`build.bat`, VS 2022 + CUDA 12.9) is kept from the first version but is no longer tested. Windows support is best-effort only; the Python package itself is pure Python and works on any platform.
- **An NVIDIA GPU** with a CUDA toolkit. Developed on an RTX 4070 Ti SUPER (`sm_89`); other CUDA GPUs work with `MTCUF_ARCH` set for them.
- **CUDA 13.x packages** from NVIDIA's apt repository: `cuda-nvcc-13-5`, `cuda-cudart-dev-13-5`, `libcublas-dev-13-5` (cuBLAS runs the tensor-core first pass).
- **gcc/g++ with OpenMP** and a CPU with AVX2 and FMA.
- **Python 3.10 or newer** with `numpy`, `scipy` and `soundfile`. The research scripts also use `librosa` and `praat-parselmouth`. `ffmpeg` on `PATH` for `tools/cut_cues.py` and the research channel simulator.
- **The voice you want to decode against.** MTCUF identifies units of a known inventory, so it needs that voice's audio and unit table. For Tom that is Speechify 3.0.5's Tom voice files (`en-US/tom/tom8.vdb`, `tom.vin`). These are SpeechWorks files and are in the Speechify repo.

## Setup (once)

1. **Build the library.**
   ```bash
   ./build.sh                       # -> mtcuf/libmtcuf.so
   ```
   Override `CUDA_PATH_MTCUF` (default `/usr/local/cuda-13.5`) or `MTCUF_ARCH` (default `sm_89`, RTX 40xx; `sm_86` for RTX 30xx). Pre-built binaries are not provided because every GPU and driver differs. The Python package itself is pure Python and needs no build.
2. **Prepare Tom's inventory.**
   ```bash
   export MTCUF_SPEECHIFY=/path/to/Speechify            # holds en-US/tom/tom8.vdb and tom.vin
   export MTCUF_SPFY_DUMP=/path/to/spfy_dump_voice      # from a build of the Speechify project's spfy (unit labels)
   python -m mtcuf.prepare                              # -> data/tom8.f32 (2.06 h, float32), data/units.bin (169,579 units, 46 labels)
   ```
3. **Check the build.**
   ```bash
   python tools/parity.py           # evidence, decoder and confidence must match the pure-Python reference; exit 0
   ```

**Other voices.** `data/` holds one inventory at a time (`tom8.f32` + `units.bin`); point `MTCUF_DATA` at another folder to switch.
- Donna: 2.1.5's Donna was cut from AT&T NaturalVoices Crystal. `python tools/prepare_crystal.py data_crystal` builds her inventory from the Crystal 1.4 recordings and `Mara.dat`, keeping Crystal's unit numbering. This needs your own copy of those files; edit the path at the top of the script.
- Any Speechify-format voice: the Speechify project's tracer builds an MTCUF inventory ("pack") from a voice's `.vin` and `<voice>8.vdb` automatically (next section).

## Use

There are three ways in, from easiest to most hands-on.

### 1. Decode one clip from its audio and its text (recommended)

If you have a clip, and know what was said in that clip and by which voice, use [the publicly available Speechify Visualizer](https://speechifyviz.wagspuzzle.space/). Select the "Reverse" tab, upload the clip and paste the text, and it will return a mapped decode of the audio. It allows you to download the raw JSON output as well. It will even run a transcript pass for the text to feed into the decoder, if needed. **NOTE: The text must be exactly what was said, AS THE ENGINE WOULD HAVE READ IT, in the clip, or the decoder will fail to find the correct units and give poor/incorrect results.** Therefore, normalize the text to match the engine's reading before running the decoder. This is the easiest way to run the decoder, and it is recommended for most users.

Otherwise, you can also run the decoder directly from a clone of the Speechify repo, using the traced build of the Speechify engine (`spfy_synth_trace`) to generate the inventory for the voice you want to decode against. The following example decodes a clip with Tom's voice:

```bash
# in a checkout of the Speechify project, with spfy built (spfy_synth_trace)
export MTCUF_ROOT=/path/to/mtcuf                       # this repo
export SPFY_SYNTH_TRACE=/path/to/spfy_synth_trace      # traced spfy build
python viz/tools/reverse/mtcuf_trace.py clip.wav "The National Weather Service in Pittsburgh, has issued..." \
    --voice en-US/tom --json result.json
```

- `--voice` takes a voice folder of the project (`en-US/tom`, `en-US/crysmara`), or `auto` to detect which voice is speaking first.
- Any sample rate soundfile can read is accepted; the audio is analysed at 8 kHz. Clips up to 300 s (`SPFY_MTCUF_MAX_S`).
- The text must be what was actually said. A wrong word leaves that word's half-phones with nothing to match.
- For Tom, the tracer also searches the ScanSoft 2004 and RealSpeak 2006 Tom inventories when they are present (they hold recordings Speechify 3.0.5 lacks); `SPFY_REVERSE_ENGINES=0` searches Speechify alone.
- The same decoder is the **MTCUF** tab of the project's visualizer and the `mtcuf_trace` tool of its MCP server.

The result JSON has, per half-phone (`positions`):

| Field | Meaning |
|---|---|
| `word`, `label` | the word and half-phone label from the text |
| `uid`, `sound`, `rec`, `lp` | the unit picked: its id, its half-phone name, its source recording, its offset in that recording (ms) |
| `t0`, `t1` | where it sits in the clip (s) |
| `conf` | confidence: best path score minus the best path that avoids this pick. **>= 1: trust it** (see the accuracy tables) |
| `contig` | the pick continues the previous unit's recording (a contiguous join) |
| `runners_up` | the next-best units, each with `delta`, its score below the best path |

`runs` lists stretches of consecutive recorded units (`uid0`-`uid1`, recording, words, minimum and median confidence). At the top level, `rho` is the station's speaking-rate factor found and `failed_words` lists words that could not be decoded.

### 2. Batch-decode clean Wayback clips that have forced-alignment files

If you have clips with a `.fe` phone file and an MFA `.TextGrid` each (the project's Wayback set), the whole-clip decoder runs directly from this repo:

```bash
python tools/wb_dense.py out/dense --fe /path/to/wayback_by_speaker/tom --jobs 4    # every clip with .wav + .TextGrid
python tools/wb_dense.py out/dense --fe /path/to/clips STEM1 STEM2                  # selected clips
```

Finished clips are skipped, so a run can be restarted. `--cands DIR` restricts each position to a shortlist you supply (`--cands-soft` makes it a bonus instead of a restriction). `tools/wb_tile.py` decodes one phrase across many clips. The docstring at the top of each file lists every option.

### 3. One word across many archive takes

The original "Phase B" workflow votes one word's units across every take of it in the CRS archive:

```bash
python tools/cut_cues.py "transmitted" Tom cues/tom_transmitted        # CRS cues -> data/cues/tom_transmitted/clips
python tools/phase_b.py specs/transmitted.json                         # ~27 s (88 takes); writes .../phase_b.json
python tools/headtohead.py specs/transmitted.json phase_b 61180:61184 160682:160686   # decoder-free run check
python tools/uid_labels.py 26915-26925                                 # labels / durations / recording breaks
```

A spec names the cue set, an **anchor** (a contiguous tom8 uid chain that many takes agree on, located per take by full-clip NCC), the half-phone **label set per position** after the anchor (several labels allowed, e.g. `dx`/`t`), and optional **reference chains** to score against. Output per position: units ranked by confidence-weighted votes across takes, the consensus chain, and agreement with each reference. `specs/` holds the word specs used so far.

### Python API

```python
import sys; sys.path.insert(0, "/path/to/mtcuf")
from mtcuf import engine, voicedb
ev = engine.evidence(engine.bandpass(take), units, w0, nlag, sign)          # max evidence per (unit, window), GPU
maps, off = engine.evidence(obs, units, w0, nlag, sign, full=True)        # full evidence maps
score, seq, conf = engine.decode_sparse(maps, nopt, off, sr0, slen, R, dur, pred, 0, 8)
score = engine.decode_sparse(..., score_only=True)                          # no back-pointers: cheapest
score, seq, conf, starts = engine.decode_sparse(..., times=True)            # + chosen start per position
engine.set_threads(1)   # before decoding from a Python thread pool (ctypes releases the GIL)
```

## Locations (environment, all optional)

| Variable | Default | Used for |
|---|---|---|
| `MTCUF_DATA` | `<repo>/data` | the inventory (`tom8.f32`, `units.bin`) and run outputs |
| `MTCUF_SPEECHIFY` | `~/Documents/Speechify` | `en-US/tom/tom8.vdb`, `tom.vin` (prepare) |
| `MTCUF_SPFY_DUMP` | `<SPEECHIFY>/../spfy_build32/src/cli/spfy_dump_voice.exe` if present | unit labels (prepare); set it on Linux |
| `MTCUF_DLL` | `mtcuf/libmtcuf.so` (`mtcuf.dll` on Windows) | load another build, such as a test build beside the installed one |
| `MTCUF_CRS` | `/mnt/d/__crs` (`D:\__crs` on Windows) | `corpus.db` (opened read-only), `wayback_by_speaker/tom` |
| `MTCUF_WBMATCH` | `C:\tmp\spfy2` | landmark matcher + `wb_match/tom_vs_tom8.json` (research only) |
| `MTCUF_COARSE_STEP` | `2` | first-pass lag step of the whole-clip decoders (1 = one exact stage) |

## Layout

| Path | What |
|---|---|
| `src/` | engine: `mtcuf_gpu.cu` (CUDA evidence kernels, including the tensor-core first pass), `mtcuf_core.c` (band-pass, semi-Markov decoder, confidence; OpenMP), `mtcuf_frame.c` (WSOLA frame tracker), `mtcuf.h` (C API) |
| `mtcuf/` | Python package: `engine` (ctypes wrapper), `voicedb` (tom8.vdb / tom.vin readers, unit table), `paths`, `prepare`, `wsola` (2.1.5's rate scaling), `reference` and `frame_ref` (pure-Python engines for parity) |
| `tools/` | `wb_dense.py` / `wb_tile.py` (whole-clip and whole-phrase decoders), `phase_b.py` and helpers (one word across takes), `cut_cues.py`, `headtohead.py`, `uid_labels.py`, `prepare_crystal.py`, `parity.py`, `bench_gpu.py`, and analysis scripts |
| `specs/` | Phase B word specs (`transmitted.json` and others) |
| `research/` | the experiment record that led here (Phase A simulation, spectral decoders, coherence tests, severity calibration) |
| `data/` | git-ignored: the inventory and run outputs |

## Method (short)

- **Evidence.** Both sides are band-passed to 200-1800 Hz, the band MP3 and FM keep coherent. Evidence for unit `u` at sample `p` is `atanh(clip(+/- NCC, 0.99)) * sqrt(len/80)`, a Fisher-z weighted by length. Polarity is fixed per take from the anchor. The first pass scores every unit at every lag on the GPU's tensor cores (the clip as a Hankel matrix times the units' FP16 templates, through cuBLAS), and the best candidates are re-scored exactly.
- **Decoder.** A sample-exact semi-Markov tiling. Each half-phone position picks one unit with exactly its recorded duration. Non-contiguous joins may slip +/- 8 samples; contiguous `u -> u+1` joins are exact and earn a bonus β. The path score is the sum of unit evidence; all paths have the same number of units, so there is no length bias.
- **Confidence.** For each position: the best score minus the best score with that position's pick forbidden. Computed exactly from one forward and one backward pass: every path uses one option per position, so "best with the pick forbidden" is the best forward + backward score through any other option.
- **Takes are decoded separately, then voted.** Each forecast office set its own TTS speed, so takes don't share sample timing, and summing evidence across takes fails.
- **Station speed (`--rho`).** 2.1.5's rate setting WSOLA-time-scales its output (`mtcuf.wsola`: 80-sample Hann frames, hop 40, +/- 80 lag search). Whole-unit NCC survives that; chain timing does not. So speed is a hidden variable: each take is decoded at every rho on the grid (durations * rho, all joins slip +/- 48 samples) and keeps the best score. Simulation (`research/speed_matrix.ps1`): joins at rho 0.9 / 1.15 / 1.3 go from 46 / 61 / 49% to 74 / 83 / 81% exact; +/- 96 adds little and loses accuracy at rho 1.
- **Verify (`--verify`).** Wide slack lets a long contiguous run collect the contiguity bonus at every join even where it is poorly aligned. Where the runner-up's vote weight is >= 25% of the top's, the rival contiguous runs over their shared positions are each matched whole (WSOLA-scaled over the rho grid) in every take, within +/- 400 samples of where that take's decode placed them; the run winning more takes gets the positions. ("transmitted": the false 160682-160686 ending loses 9 to 79.)
- **Engine speed.** Each option's scores live only on its own evidence window, the decoder keeps two rolling layers, join windows use an O(n) sliding maximum, and Python runs one single-threaded decode per core. "transmitted" (88 takes * 14 rho): 255 s -> 27 s, every take decoded identically.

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
