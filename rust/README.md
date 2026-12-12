# openecg Rust core

`openecg-core` holds the signal algorithms of the `openecg` Python package in Rust; one
implementation serves the Python package (`openecg._core`, crate `openecg-py`), openvital-core,
vrnserver and Vital Recorder.

| Rust | Python |
|---|---|
| `detect_qrs`, `detect_qrs_opt`, `detect_qrs_with(&QrsParams)` | `openecg.detect_qrs` |
| `measure_qrs_widths`, `measure_qrs_widths_with(&WidthParams)` | `openecg.measure_qrs_widths` |
| `is_afib`, `afib_score`, `afib_score_with` | `openecg.is_afib`, `openecg.afib_score` |

Inputs are `f64` slices (NaN allowed) and a sampling rate in Hz (`Res<T> = Result<T, String>`).
The crate has **no dependencies**. It must not panic: clippy denies `unwrap`/`expect`/`panic`,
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

## Streaming (`QrsStream`, experimental)

`QrsStream::new(fs, StreamParams)` / `push(&[f64]) -> Vec<Beat>` / `flush()` / `reset()`: one
state per bed. A `Beat` carries the R peak, the QRS width (ms) and the onset/offset samples.
Every `step_s` (1 s) it re-runs the `fast` detector on the last `context_s` (10 s) and emits the
peaks older than `lookahead_s` (1.5 s) that follow the last emitted beat. Beats therefore come
out 1.5–2.5 s after they happen, not at the end of a 40 s segment, and segment overlaps are not
computed twice. The detector runs at every multiple of the step in the total sample count,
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
| stream, context 10 s, lookahead 1.5 s | 0.9891 | 0.9971 | 0.9931 | 0.13 ms |
| stream, context 5 s, lookahead 1 s | 0.9917 | 0.9961 | 0.9939 | 0.07 ms |

Streamed widths equal the widths measured on the whole record for the same peaks
(108,608 beats; all but a few identical, max difference 16 ms). The local context helps sensitivity, because the region-length and amplitude gates adapt to
the last few seconds instead of a whole record. 300 beds take about 4 % of one core
(context 10 s) or 2 % (context 5 s).

## Build

```sh
cargo test --release                       # core tests incl. no-panic sweep
cargo run --release --example bench -p openecg-core
PYO3_PYTHON=python cargo build --release -p openecg-py
cp target/release/lib_core.so ../openecg/_core.abi3.so   # local dev; wheels via maturin
```

Without `openecg._core` (or with `OPENECG_PURE_PYTHON=1`), the package uses the NumPy
reference. `tests/test_rust_core.py` checks the two against each other.
