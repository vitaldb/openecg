# openecg core

`openecg-core` is the ECG engine of openecg: beat detection (batch and streaming), per-beat
signal quality and artefact flags, rule-based AFib, and the codec_v7 network for beat types,
in Rust with no dependencies. One implementation serves openvital-core, vrnserver, Vital
Recorder and the `openecg` package for Python (`openecg._core`, crate `openecg-py`).

| Rust | Python binding |
|---|---|
| `detect_qrs`, `detect_qrs_opt`, `detect_qrs_with(&QrsParams)` | `openecg.detect_qrs` |
| `measure_qrs_widths`, `measure_qrs_widths_with(&WidthParams)` | `openecg.measure_qrs_widths` |
| `is_afib`, `afib_score`, `afib_score_with` | `openecg.is_afib`, `openecg.afib_score` |
| `QrsStream` (streaming beats, SQI, artefact flag, codec beat types) | `openecg._core.QrsStream` |
| `codec::Codec` (feature `codec`) | `openecg._core.codec_logits`, `codec_qrs_prob` |
| `codec::classify_beats` (beat types, feature `codec`) | `openecg._core.codec_classify_beats` |

Inputs are `f64` slices (NaN allowed) and a sampling rate in Hz (`Res<T> = Result<T, String>`).
The crate has **no dependencies** (the `codec` feature adds none either). It must not panic: clippy denies `unwrap`/`expect`/`panic`,
and `tests/no_panic.rs` feeds it empty, NaN, ±inf, flat and huge inputs at sampling rates from
NaN and 0 to 1e9. Sampling rates outside [1, 100000] Hz are an `Err`.

## Accuracy (same numbers as the NumPy reference)

MIT-BIH Arrhythmia DB, 48 records, lead 0, ±100 ms matching:

| | Se | PPV | F1 (micro) | time, 48 records |
|---|---|---|---|---|
| NumPy reference | 0.9823 | 0.9982 | 0.9902 | 12.7 s |
| Rust (exact) | 0.9823 | 0.9982 | 0.9902 | 6.8 s |
| Rust (`fast`) | 0.9823 | 0.9982 | 0.9902 | 1.2 s |

Exact mode gives the same R peaks and the same QRS widths/boundaries as NumPy on every record.
`fast` mode also gives the same peaks on all 48 records.

`is_afib` on 10 s windows (AFib vs every other rhythm label):

| cohort | windows | Se | Sp | NumPy = Rust = fast |
|---|---|---|---|---|
| Lydus test | 22,229 | 0.650 | 0.984 | 22,229 / 22,229 |
| CODE-test | 827 | 0.636 | 0.969 | 827 / 827 |

Two deliberate differences from openecg ≤ 0.12 (the old behaviour was a bug):

- A flat line: the NumPy high-pass left rounding noise that read as 3 beats; now no beat.
- A signal without any QRS region: `detect_qrs(..., return_widths=True)` returned a bare empty
  array, so `is_afib`/`afib_score` raised `ValueError`. Now empty arrays in the requested
  shape, and AFib reports "insufficient beats". `measure_qrs_widths` on an all-NaN signal no
  longer raises either.

## Speed (10 s window at 500 Hz, one core, `cargo run --release --example bench`)

| stage | time |
|---|---|
| 0.5 Hz high-pass (filtfilt) | 82 µs |
| boxcar 100 ms (convolution) | 163 µs |
| boxcar 750 ms (convolution) | 1,181 µs |
| boxcar 750 ms (running sum, `fast`) | 26 µs |
| `detect_qrs`, exact / fast | 1,470 / 184 µs |
| `measure_qrs_widths` | 42 µs |

Through Python on real windows: `afib_score` takes 2.3 ms (NumPy), 1.55 ms (Rust exact) and
0.24 ms (Rust fast). `fast` (`QrsParams { fast: true, .. }`) swaps the O(n·k) boxcar convolution
for an O(n) compensated running sum. The sums differ from numpy in the last bits, so a sample
lying exactly on the threshold could flip; none did on MIT-BIH, Lydus or CODE-test.

## Streaming (`QrsStream`)

`QrsStream::new(fs, StreamParams)` / `push(&[f64]) -> Vec<Beat>` / `flush()` / `reset()`: one
state per bed. A `Beat` carries the R peak, the QRS width (ms) and the onset/offset samples.
Every `step_s` (1 s) it re-runs the `fast` detector on the last `context_s` (10 s) and emits the
peaks older than `lookahead_s` (1.5 s) that follow the last emitted beat. Beats therefore come
out 1.5–2.5 s after they happen, not at the end of a 40 s segment, and segment overlaps are not
computed twice. A peak the detector first finds in a later run comes out later. That happens
when large artefacts leave the context and the thresholds drop. `max_delay_s` (4 s, since
0.5) drops peaks found later than that: a host that keeps the last `max_delay_s + step_s`
(5 s) of output sees every beat. Before 0.5, late finds came up to `context_s` late (9 s).
Delay at which beats came out with the defaults (MIT-BIH 48 records; NSTDB 118/119 at
24 to −6 dB; em, ma and bw noise records with no ECG):

| delay | MIT-BIH true / false | NSTDB true / false | noise only (all false) |
|---|---|---|---|
| ≤ 2.5 s | 107,758 / 277 | 22,956 / 3,136 | 3,365 |
| 2.5–3 s | 344 / 8 | 95 / 45 | 83 |
| 3–4 s | 65 / 4 | 31 / 16 | 89 |
| 4–9 s (dropped since 0.5) | 10 / 20 | 8 / 2 | 618 |

On a 3.2 h operating-room record the dropped late finds were 542 beats, all with SQI < 0.67,
from the last 9 minutes after the leads came off. The detector runs at every multiple of the step in the total sample count,
so the output does not depend on how the input is cut into frames (tested at 62.5–1000 Hz).
Seconds become samples as `max(1, round(s · fs))`, halves away from zero (62.5 Hz: step 63,
lookahead 94, context 625 samples). Fill short gaps with NaN; after a long break call `reset()`.
`afib_from_beats(peaks, widths_ms, fs)` applies the AFib rules to streamed beats, for example
every 10 s.

MIT-BIH, 48 records (86,640 s of ECG), `fast` detector:

| mode | Se | PPV | F1 | CPU per second of ECG |
|---|---|---|---|---|
| whole record at once | 0.9823 | 0.9982 | 0.9902 | 0.02 ms |
| 40 s segments, 3 s overlap, every beat kept (openvital today: overlap beats twice) | 0.9861 | 0.9269 | 0.9556 | 0.014 ms |
| same, duplicates within 300 ms removed | 0.9861 | 0.9972 | 0.9916 | 0.014 ms |
| stream, context 10 s, lookahead 1.5 s | 0.9890 | 0.9973 | 0.9931 | 0.13 ms (0.33 ms with SQI) |
| stream, context 5 s, lookahead 1 s | 0.9916 | 0.9966 | 0.9941 | 0.07 ms (0.24 ms with SQI) |

Streamed widths equal the widths measured on the whole record for the same peaks
(108,608 beats; all but a few identical, max difference 16 ms). The local context helps sensitivity, because the region-length and amplitude gates adapt to
the last few seconds instead of a whole record. Without SQI, 300 beds take about 4 % of one
core (context 10 s) or 2 % (context 5 s); with SQI, about 10 % or 7 %.

## Beat signal quality (`Beat::sqi`, experimental)

Each streamed beat carries a logistic quality score in [0, 1] (`openecg_core::sqi`). It is
computed from six unit-free features of the 0.5 Hz high-passed signal around the beat:
kurtosis of ±1 s, the 5–15 / 5–40 Hz power ratio, the largest and the median |slope| outside
the QRS relative to the QRS slope, the R amplitude relative to the previous 8 beats, and the
QRS width. The RR interval is deliberately not used, so genuine premature beats are not
penalised.

It was trained on MIT-BIH (first 10 min of each record, records 118/119 held out) with NSTDB
electrode-motion, muscle and baseline-wander noise added at 18/12/6/0 dB. Results for
`SQI_THRESHOLD` = 0.67 (drop beats below it), streamed with context 10 s:

| data | Se | PPV |
|---|---|---|
| MIT-BIH, 48 full records, clean | 0.9890 → 0.9869 | 0.9973 → 0.9986 |
| NSTDB 118/119, 18 dB (noisy minutes) | 0.999 → 0.999 | 0.990 → 0.998 |
| NSTDB 12 dB | 0.975 → 0.974 | 0.900 → 0.943 |
| NSTDB 6 dB | 0.802 → 0.788 | 0.718 → 0.761 |
| NSTDB 0 dB | 0.547 → 0.459 | 0.495 → 0.490 |
| NSTDB −6 dB | 0.349 → 0.245 | 0.323 → 0.283 |

The score helps at 6–18 dB. At 0 dB and below, NSTDB electrode-motion noise looks like beats
to these features, and the score only removes true beats. Such stretches need a
segment-level decision (for example a learned noise classifier), not a beat filter.
The score and the artefact features together cost about 0.04 ms CPU per second of ECG (see the
cost table below); `StreamParams { sqi: false, .. }` turns them off.

## Artefact flag (`Beat::is_artifact`, `consistency`, `step`)

The detector has no amplitude gate, so input without ECG still yields beats. Two unit-free
features flag them. Both are needed, because the SQI passes periodic artefacts.

- `consistency`: the largest correlation of the beat's ±100 ms high-passed waveform with any
  other beat of the context, or with one of the last 256 remembered beats
  (`StreamParams::memory_beats`). Only beats that pass the SQI or the consistency test are
  remembered, so noise cannot vouch for noise. Real beats repeat, ectopic ones included.
- `step`: the baseline shift across the beat over its amplitude. A QRS returns to baseline; a
  square-wave edge or calibration pulse does not.

`is_artifact()` is `consistency < CONSISTENCY_MIN (0.7) || step > STEP_MAX (0.7)`. Both constants are
exported at the crate root and in Python (`openecg._core`). No long-term amplitude memory is needed,
so a fresh stream (first call, after `reset()`) behaves the same as a warmed-up one. The first
beat compares only with its lookahead neighbours.

Beats per minute on 180 s of input without ECG:

| input | all | SQI ≥ 0.67 | not artifact | both |
|---|---|---|---|---|
| NSTDB electrode motion (em) | 58.0 | 38.3 | 46.7 | 34.3 |
| NSTDB muscle (ma) | 35.0 | 11.3 | 3.7 | 1.3 |
| NSTDB baseline wander (bw) | 15.7 | 3.3 | 0 | 0 |
| white noise | 2.0 | 0 | 0 | 0 |
| square wave 1 Hz | 99.3 | 99.3 | 0 | 0 |
| calibration pulse 1 Hz | 60.0 | 60.0 | 0 | 0 |
| flat + tiny noise | 1.3 | 0 | 0 | 0 |

On clean MIT-BIH (48 records) the flag marks 0.24 % of true beats, 1.7 % of PVCs (9.2 %
without the memory). Keeping only beats with SQI ≥ 0.67 and not flagged gives Se 0.9852,
PPV 0.9992 (all beats: 0.9890 / 0.9973).

Electrode-motion noise is the case these features cannot handle: it repeats like a rhythm.
NSTDB 118/119 use exactly that noise, which is why neither the SQI nor the flag helps there
at ≤ 0 dB. The codec check below does help. At 0 dB and below, only another channel helps
(a pulse following the beat on PLETH/ART).

CPU per second of ECG (stream, MIT-BIH at 360 Hz, best of 3 runs, CPU time):

| setting | ms per s of ECG | note |
|---|---|---|
| context 10 s, step 1 s, quality off | 0.126 | detector only |
| context 10 s, step 1 s (default) | 0.162 | about 5 % of one core for 300 beds |
| context 8 s, step 1 s | 0.136 | same accuracy on MIT-BIH; NSTDB 6 dB Se 0.746 → 0.737 |
| context 10 s, step 2 s | 0.099 | same accuracy, but beats arrive up to 1 s later |

The quality features cost 0.04 ms per second of ECG. They reuse the detector's NaN-filled,
high-passed window instead of filtering it again. The 5–40 Hz band power is computed with
eight Goertzel recurrences run side by side, which is 4x faster than a phasor DFT and gives the
same values up to rounding. The detector's medians use selection rather than a full sort,
which gives the same values. Together these cut the stream cost from 0.43 to 0.16 ms per
second, and the beats, widths and scores are the same as before.

## Codec check (`StreamParams::codec_sqi`, feature `codec`)

The crate feature `codec` adds `openecg_core::codec`, the codec_v7 network (1.2 M parameters)
in plain Rust, embedded in the binary as `weights/codec_v7_int8.oecq` (2.0 MB). The token-level
convolutions and the transformer's linear layers run in int8. Weights are scaled per output
channel and activations per token, both symmetric to ±127. Products are summed exactly in i32
with AVX2 `madd` and then scaled back. The tokenizer, attention, softmax, GELU, the
sample-level refine and the heads stay float32 (register-tiled AVX2/FMA kernel). The CPU is
checked at run time; without AVX2 the same arithmetic runs in portable code.

The original float32 weights (`weights/codec_v7.oecw`, 4.9 MB, exported from `codec_v7.pt`)
stay in the repository but not in the published crate. Feature `codec-f32` embeds them as
well: `Codec::v7_f32()` gives the same logits as PyTorch to 2e-5, and a test checks that the
int8 file is exactly `Codec::quantize()` of them. Against the float32 network:

| | int8 (shipped) | old onnxruntime int8 (removed) |
|---|---|---|
| fixture window: sample labels same / max frame-logit error | 0.9994 / 0.17 | 0.998 / 0.32 |
| MIT-BIH, 6 records × 2 min, `encode_stream` labels same (frame / beat / rhythm) | 0.997 / 0.999 / 0.996 | 0.965 / 0.990 / 0.994 |
| stream Se / PPV, MIT-BIH and NSTDB, gate 0.95 / 0.99 / every step | same to ±0.001 | — |

Time per run, one core:

| | float32 | int8 |
|---|---|---|
| one token convolution (k = 7) | 0.75 ms | 0.36 ms |
| one QKV projection | 0.32 ms | 0.20 ms |
| whole check (5 s window, 3 beats) | 10.9 ms | 8.8 ms |

The whole check gains only 1.25x because the parts that stay float32 (attention and its
softmax, GELU) are now most of the time.

With `codec_sqi > 0`, the stream runs the network on the last 5 s (resampled to 500 Hz) in every
step where a new beat has `sqi` below the gate. It sets `Beat::qrs_prob`: the largest
probability, within ±40 ms of the R peak, of the QRS frame class or of a PVC, paced or fusion
beat (beat head). The frame head alone rejects about half of MIT-BIH's PVCs and paced beats.
`qrs_prob < QRS_PROB_MIN` (0.5) makes `is_artifact()` true. `CODEC_SQI` (0.95) is the
recommended gate; 0 (the default) turns the check off.

Keeping beats with SQI ≥ 0.67 and not flagged (gate 0.95: the shipped int8 network, from
`scripts/validate_rust_core.py`; every step: float32, which int8 matches to ±0.001):

| | without codec | codec, gate 0.95 | codec, every step |
|---|---|---|---|
| MIT-BIH Se / PPV | 0.9852 / 0.9992 | 0.9848 / 0.9996 | 0.9844 / 0.9997 |
| NSTDB 12 dB Se / PPV | 0.966 / 0.945 | 0.966 / 0.980 | 0.964 / 0.986 |
| NSTDB 6 dB Se / PPV | 0.746 / 0.761 | 0.726 / 0.850 | 0.719 / 0.873 |
| NSTDB 0 dB Se / PPV | 0.410 / 0.478 | 0.373 / 0.521 | 0.367 / 0.540 |
| em noise only, beats/min | 34.3 | 26.7 | — |
| steps the network runs (clean MIT-BIH) | 0 | 5 % | 100 % |
| CPU per s of ECG | 0.16 ms | 0.67 ms (float32 0.75) | about 12 ms (float32) |

10 s windows cost 2.5x more than 5 s and were not more accurate. The last transformer layer and
the sample-level layers run only for the tokens and samples around the beats being checked;
everything else runs at roughly half the AVX2 peak of the core, so batching several beds
together would not help on a CPU. On a 3.2 h operating-room record, the gate ran the network in
5.5 % of the steps. The 10 beats it flagged beyond the SQI and artefact flags had an arterial
pulse 80–450 ms later in 3 of 9 cases (kept beats: 99.7 %).

`scripts/export_codec_weights.py` writes the float32 weight file and the parity fixture from
the packaged `codec_v7.pt`; then
`cargo test --release -p openecg-core --features codec-f32 --lib write_int8_weights -- --ignored`
writes the int8 file. Python (`openecg._core`, built with the feature): `codec_logits(x500)`,
`codec_qrs_prob(x500, at, half=20)`, `QrsStream(..., codec_sqi=0.95)`;
`openecg.load_codec_rust()` / `openecg.deploy.RustCodec` plug it into `openecg.encode` and
`openecg.report` (the default there when the core is built).

## Beat types (`codec::classify_beats`, feature `codec`)

`classify_beats(x, fs, at, margin_s)` gives, for each R peak in `at` (for instance the beats of
`QrsStream`), the codec_v7 beat-head probabilities (none, sinus, PVC, paced, fusion, unknown) and
rhythm-head probabilities (sinus, AVB, paced, AF, BBB, ventricular), averaged over ±40 ms, plus
`qrs_prob`. `BeatClass::kind()` is the most likely type, ignoring `none`. The signal is resampled
to 500 Hz and cut into windows of up to 10.24 s. Each beat gets at least `margin_s` of context on
both sides, and only the samples around the beats run through the sample-level layers
(`Codec::beats`).

The codec's training labels map supraventricular beats (A, a, J, S) to sinus, so it does not
detect them. An RR prematurity rule fits poorly:

| RR rule | INCART S Se / PPV | DS2 S Se / PPV |
|---|---|---|
| RR < 0.85 × median of the previous 8, off in AF | 0.89 / 0.33 | 0.10 / 0.29 |

Most DS2 S beats are in record 232, where they are not premature.

Beats of `QrsStream(codec_sqi = 0.95)`, `margin_s` = 1, ±150 ms matching. The evaluation sets
are held out from codec training:
- MIT-BIH DS2 (22 records);
- INCART I09–I23, lead II (the test split of the codec's training cache; the codec trained on
  I24–I75).

Low-SQI and artefact beats count as unclassified.

| | MIT-BIH DS2 | INCART I09–I23 |
|---|---|---|
| beats found, Se / PPV | 0.9931 / 0.9983 | 0.9719 / 0.9981 |
| sinus (N, AAMI N class) Se / PPV | 0.990 / 0.952 | 0.961 / 0.983 |
| PVC (AAMI V class) Se / PPV | 0.933 / 0.958 | 0.810 / 0.968 |
| true beats left unclassified (low SQI or artefact) | 0.37 % | 1.45 % |

N PPV includes the supraventricular beats called sinus.

`margin_s` hardly matters:
- 1 s against 2 s gives the same type for 99.2 % (MIT-BIH) and 99.3 % (INCART) of beats;
- the class Se/PPV above move by at most 0.006;
- 0.5 s is also within that.

CPU on a 3.2 h operating-room record (14,153 beats, one core):

| | ms per s of ECG |
|---|---|
| whole recording in one call, `margin_s` 1 / 0.5 / 2 | 2.8 / 2.6 / 3.8 |
| calls of 10 s every 8 s, beats of the middle 8 s | 3.5 |
| calls of 15 s every 10 s, beats of the middle 10 s | 5.6 (two windows per call) |
| for comparison: `QrsStream` with SQI and codec gate | 0.27 |
| full logits (`Codec::logits`) on 10 s windows every 6 s | 10.8 |

### In the stream (`StreamParams::codec_batch_s`, since 0.7)

With `codec_batch_s` > 0 (`CODEC_BATCH_S` = 4 s recommended), `QrsStream` holds its beats.
Every 4 s it runs the network once over them, with at least 1.5 s of signal before the first
held beat and the lookahead after the last. Every beat then has `Beat::kind` (`BEAT_*`;
Python: the 10th tuple element, −1 when off) and `qrs_prob`, which replaces the `codec_sqi`
gate. Detection is unchanged (same R peaks). With a 1 s left margin, the network's left edge
rejected 1–3 % of true beats that came first in their batch; 1.5 s removes that.

Kept beats (SQI ≥ 0.67 and not artefact), Se / PPV:

| | gate 0.95 (no types) | batch 4 s |
|---|---|---|
| MIT-BIH 48, lead 0 (`validate_rust_core.py`) | 0.9848 / 0.9996 | 0.9844 / 0.9997 |
| MIT-BIH DS2, ±150 ms | 0.9897 / 0.9998 | 0.9887 / 0.9999 |
| INCART I09–I23, ±150 ms | 0.9575 / 0.9991 | 0.9554 / 0.9991 |
| NSTDB noisy minutes 24 / 18 dB | 0.998 / 1.000, 0.998 / 0.999 | same |
| NSTDB 12 dB | 0.966 / 0.980 | 0.963 / 0.986 |
| NSTDB 6 dB | 0.726 / 0.850 | 0.732 / 0.860 |
| NSTDB 0 dB | 0.373 / 0.521 | 0.380 / 0.518 |
| em / ma noise only (180 s), false beats/min | 26.7 / 0.7 | 26.0 / 0.3 |

Beat types of kept beats in batch 4 s mode (Se / PPV among kept beats matched to an
annotation):

| | N | V |
|---|---|---|
| DS2 | 0.999 / 0.952 | 0.960 / 0.961 |
| INCART | 0.999 / 0.984 | 0.935 / 0.966 |

On the 3.2 h operating-room record (one core), detection with SQI and types costs 3.4 ms per
second of ECG (MIT-BIH: 3.6 ms); the gate alone costs 0.27 ms (0.65 ms). Beats come out later:

| | median | p99 | max |
|---|---|---|---|
| gate | 2.0 s | 2.5 s | 3.2 s |
| batch 4 s | 3.5 s | 5.5 s | 5.5 s |

## Re-running the evaluation

`python scripts/validate_rust_core.py` re-measures everything above: MIT-BIH parity and
accuracy, streaming, NSTDB with SQI, and `is_afib` on the private bench (skipped when that data
is not present). Run it on every `core-v*` tag.

## Build

```sh
cargo test --release -p openecg-core       # core tests incl. no-panic sweep
cargo test --release --features openecg-core/codec-f32   # plus the codec, PyTorch parity
cargo run --release --example bench -p openecg-core
PYO3_PYTHON=python cargo build --release -p openecg-py
cp target/release/lib_core.so ../openecg/_core.abi3.so   # local dev; wheels via maturin
```

Without `openecg._core` (or with `OPENECG_PURE_PYTHON=1`), the package uses the NumPy
reference. `tests/test_rust_core.py` checks the two against each other.
