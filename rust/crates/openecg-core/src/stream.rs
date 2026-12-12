//! Stable since openecg-core 0.2 (the per-beat `sqi` score is still experimental).
//!
//! Streaming R-peak detection: feed samples as they arrive, get each beat (R peak and QRS
//! width) about `lookahead_s` after it happened instead of at the end of a 40 s segment.
//!
//! The detector is the batch one ([`detect_qrs_with`]) run over a sliding context: every
//! `step_s` of new signal it re-detects the last `context_s` seconds and emits the peaks that
//! are older than `lookahead_s` (far enough from the right edge that the zero-phase high-pass
//! and the centred 750 ms average no longer change) and newer than the last emitted beat.
//! No sample is processed by more than `context_s / step_s` runs, and nothing is computed
//! twice across segment overlaps. Memory is bounded by `context_s + step_s`.
//!
//! Determinism: the detector runs exactly when the total number of samples pushed reaches a
//! multiple of the step, so the output does not depend on how the input is cut into frames.
//!
//! Seconds become samples as `max(1, round(s * fs))`, rounding halves away from zero: at
//! 62.5 Hz, step 1 s = 63 samples, lookahead 1.5 s = 94, context 10 s = 625; at 250, 300, 500
//! and 1000 Hz all defaults are whole numbers of samples. Any fs in [1, 100000] Hz works as
//! long as `lookahead + step < context` in samples.
//!
//! Gaps: fill short gaps with NaN (they are interpolated, like in `detect_qrs`); a context
//! that is entirely NaN or flat yields no beat. After a long break call [`QrsStream::reset`].

use crate::dsp::{check_fs, ms_to_samples, Res};
use crate::dsp::{gradient, interp_nan};
use crate::qrs::{detect_qrs_with, highpass_05, measure_qrs_widths_with, QrsParams, WidthParams};
use crate::sqi::{beat_amp, beat_sqi};

/// One detected beat. Sample indices count from the first sample pushed since creation or
/// the last [`QrsStream::reset`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Beat {
    /// R peak
    pub index: u64,
    /// QRS width, as `measure_qrs_widths` gives it (80 ms where it cannot be measured)
    pub width_ms: f64,
    /// QRS onset and offset
    pub on: u64,
    pub off: u64,
    /// Signal quality in [0, 1] (experimental, see [`crate::sqi`]); below
    /// [`crate::sqi::SQI_THRESHOLD`] the beat is likely noise. NaN if it cannot be computed.
    pub sqi: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamParams {
    pub context_s: f64,
    pub step_s: f64,
    pub lookahead_s: f64,
    pub qrs: QrsParams,
    /// Compute [`Beat::sqi`] (experimental). Costs about 0.2 ms CPU per second of ECG;
    /// when off, `sqi` is NaN.
    pub sqi: bool,
}

impl Default for StreamParams {
    fn default() -> Self {
        StreamParams { context_s: 10.0, step_s: 1.0, lookahead_s: 1.5, qrs: QrsParams { fast: true, ..Default::default() }, sqi: true }
    }
}

/// Per-bed (per-signal) state; any number can live in one process.
#[derive(Clone, Debug)]
pub struct QrsStream {
    fs: f64,
    p: StreamParams,
    context: usize,
    step: usize,
    lookahead: usize,
    mindelay: usize,
    buf: Vec<f64>,
    /// absolute sample index of buf[0]
    start: u64,
    pending: usize,
    last: Option<u64>,
    /// R amplitudes of the last emitted beats (for the SQI amplitude reference)
    amps: Vec<f64>,
}

impl QrsStream {
    pub fn new(fs: f64, p: StreamParams) -> Res<QrsStream> {
        check_fs(fs)?;
        let secs = |s: f64, what: &str| -> Res<usize> {
            if s.is_finite() && s > 0.0 && s <= 3600.0 {
                Ok(((s * fs).round() as usize).max(1))
            } else {
                Err(format!("{what} must be in (0, 3600] s; got {s}"))
            }
        };
        let (context, step, lookahead) = (secs(p.context_s, "context_s")?, secs(p.step_s, "step_s")?, secs(p.lookahead_s, "lookahead_s")?);
        if lookahead + step >= context {
            return Err("context_s must exceed step_s + lookahead_s".into());
        }
        let mindelay = ms_to_samples(p.qrs.mindelay_ms, fs);
        Ok(QrsStream { fs, p, context, step, lookahead, mindelay, buf: Vec::with_capacity(context + step), start: 0, pending: 0, last: None, amps: Vec::with_capacity(8) })
    }

    /// Append samples (NaN for gaps); returns the beats that became final.
    pub fn push(&mut self, x: &[f64]) -> Vec<Beat> {
        let mut out = vec![];
        let mut rest = x;
        while !rest.is_empty() {
            let take = (self.step - self.pending).min(rest.len());
            self.buf.extend_from_slice(&rest[..take]);
            self.pending += take;
            rest = &rest[take..];
            if self.pending >= self.step {
                self.pending = 0;
                out.extend(self.run(self.lookahead));
                self.trim();
            }
        }
        out
    }

    /// End of stream: emit every remaining beat, including those within the lookahead.
    /// The stream then starts over as after [`QrsStream::reset`]: indices and
    /// [`QrsStream::samples_seen`] restart at 0, so read `samples_seen()` *before* `flush()`
    /// if you need the end of the flushed stretch (e.g. to close an AFib window).
    pub fn flush(&mut self) -> Vec<Beat> {
        let out = self.run(0);
        self.reset();
        out
    }

    /// Forget all state (after a long break in the signal); indices restart at 0.
    pub fn reset(&mut self) {
        self.buf.clear();
        self.start = 0;
        self.pending = 0;
        self.last = None;
        self.amps.clear();
    }

    /// Total samples pushed since creation or the last reset.
    pub fn samples_seen(&self) -> u64 {
        self.start + self.buf.len() as u64
    }

    fn run(&mut self, hold: usize) -> Vec<Beat> {
        let n = self.buf.len();
        let from = n.saturating_sub(self.context);
        let win = &self.buf[from..];
        let peaks = match detect_qrs_with(win, self.fs, &self.p.qrs) {
            Ok(Some(p)) => p,
            _ => return vec![], // too short so far, or no QRS region
        };
        let limit = win.len().saturating_sub(hold);
        let base = self.start + from as u64;
        let mut new = vec![];
        for p in peaks.into_iter().filter(|&p| p < limit) {
            let abs = base + p as u64;
            if self.last.is_none_or(|l| abs > l + self.mindelay as u64) {
                new.push(p);
                self.last = Some(abs);
            }
        }
        let w = measure_qrs_widths_with(win, self.fs, &new, &WidthParams::default()).unwrap_or_default();
        let hp = if self.p.sqi && !new.is_empty() { highpass_05(&interp_nan(win), self.fs).unwrap_or_default() } else { vec![] };
        let g: Vec<f64> = gradient(&hp).iter().map(|v| v.abs()).collect();
        let mut out = Vec::with_capacity(new.len());
        for (i, &p) in new.iter().enumerate() {
            let width_ms = w.ms.get(i).copied().unwrap_or(WidthParams::default().default_width_ms);
            let (amp, sqi) = if hp.len() == win.len() {
                let amp = beat_amp(&hp, self.fs, p);
                (amp, beat_sqi(&hp, &g, self.fs, p, amp, &self.amps, width_ms))
            } else {
                (f64::NAN, f64::NAN)
            };
            if amp.is_finite() {
                if self.amps.len() == 8 {
                    self.amps.remove(0);
                }
                self.amps.push(amp);
            }
            out.push(Beat {
                index: base + p as u64,
                width_ms,
                on: base + w.on.get(i).copied().unwrap_or(p) as u64,
                off: base + w.off.get(i).copied().unwrap_or(p) as u64,
                sqi,
            });
        }
        out
    }

    fn trim(&mut self) {
        if self.buf.len() > self.context {
            let drop = self.buf.len() - self.context;
            self.buf.drain(..drop);
            self.start += drop as u64;
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn ecg(n: usize, fs: f64, gap: std::ops::Range<usize>) -> Vec<f64> {
        let mut seed = 7u64;
        (0..n)
            .map(|i| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let noise = ((seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
                let t = i as f64 / fs;
                let ph = (t * (1.2 + 0.2 * (t * 0.05).sin())).fract();
                let v = (-((ph - 0.3) / 0.012).powi(2)).exp() + 0.05 * noise;
                if gap.contains(&i) { f64::NAN } else { v }
            })
            .collect()
    }

    fn run(x: &[f64], fs: f64, frames: &[usize]) -> Vec<Beat> {
        let mut s = QrsStream::new(fs, StreamParams::default()).unwrap();
        let (mut out, mut i, mut k) = (vec![], 0, 0);
        while i < x.len() {
            let f = frames[k % frames.len()].max(1);
            out.extend(s.push(&x[i..(i + f).min(x.len())]));
            i += f;
            k += 1;
        }
        out.extend(s.flush());
        out
    }

    #[test]
    fn output_does_not_depend_on_framing() {
        for fs in [62.5, 250.0, 300.0, 500.0, 1000.0] {
            let x = ecg((60.0 * fs) as usize, fs, 0..0);
            let a = run(&x, fs, &[x.len()]);
            assert!(a.len() > 60, "fs={fs}: {} beats", a.len());
            assert!(a.windows(2).all(|w| w[1].index > w[0].index));
            assert!(a.iter().all(|b| b.on <= b.index && b.index <= b.off && b.width_ms > 0.0));
            for frames in [&[1usize][..], &[7], &[137, 1, 999], &[(fs as usize) / 2 + 3]] {
                assert_eq!(a, run(&x, fs, frames), "fs={fs} frames={frames:?}");
            }
        }
    }

    #[test]
    fn nan_gaps_and_reset() {
        let fs = 500.0;
        let x = ecg(40_000, fs, 10_000..22_000); // 24 s of NaN, more than the 10 s context
        let beats = run(&x, fs, &[250]);
        // no beat inside the gap except where interpolation meets the edges
        assert!(beats.iter().filter(|b| (11_000..21_000).contains(&b.index)).count() == 0);
        assert!(beats.len() > 25);
        let mut s = QrsStream::new(fs, StreamParams::default()).unwrap();
        assert!(s.push(&vec![f64::NAN; 20_000]).is_empty());
        assert!(s.push(&vec![1.0; 20_000]).is_empty());
        assert!(s.flush().is_empty());
        let _ = s.push(&x[..5000]);
        s.reset();
        assert_eq!(s.samples_seen(), 0);
        assert_eq!(run(&x, fs, &[333]), beats);
    }

    #[test]
    fn bad_parameters_are_errors() {
        assert!(QrsStream::new(f64::NAN, StreamParams::default()).is_err());
        assert!(QrsStream::new(0.5, StreamParams::default()).is_err());
        let p = StreamParams { context_s: 2.0, ..Default::default() };
        assert!(QrsStream::new(500.0, p).is_err());
        let p = StreamParams { step_s: f64::INFINITY, ..Default::default() };
        assert!(QrsStream::new(500.0, p).is_err());
        let mut s = QrsStream::new(500.0, StreamParams::default()).unwrap();
        let _ = s.push(&[f64::INFINITY, f64::NEG_INFINITY, 1e308, -1e308]);
        let _ = s.push(&[]);
        let _ = s.flush();
    }
}
