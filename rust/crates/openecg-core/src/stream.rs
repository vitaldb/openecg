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
//! Delay: a beat is emitted between `lookahead_s` and `lookahead_s + step_s` after it happened,
//! unless the detector first finds it in a later run (after a stretch without beats, thresholds
//! change as large artefacts leave the context). Such late finds are emitted up to
//! `max_delay_s` (default 4 s) after the beat and dropped beyond that, so a host keeping the
//! last `max_delay_s + step_s` of output sees every beat. With defaults on MIT-BIH, 0.4 % of
//! beats arrive 2.5–4 s late (95 % true beats); of those found more than 4 s late, 10 of 30 were
//! true beats, and in noise-only input 618 of 4155 detections were. With
//! [`StreamParams::codec_batch_s`] on, beats are held for up to one more batch (4 s: median
//! 3.5 s, at most 5.5 s after the beat on a 3.2 h operating-room record).
//!
//! Gaps: fill short gaps with NaN (they are interpolated, like in `detect_qrs`); a context
//! that is entirely NaN or flat yields no beat. After a long break call [`QrsStream::reset`].

use crate::dsp::{check_fs, ms_to_samples, Res};
use crate::dsp::gradient;
use crate::qrs::{detect_core, highpass_05, measure_qrs_widths_with, QrsParams, WidthParams};
use crate::sqi::{beat_amp, beat_sqi, consistency, step_ratio, CONSISTENCY_MIN, SQI_THRESHOLD};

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
    /// Largest waveform correlation with another beat of the context (past 10 s and the
    /// lookahead); see [`crate::sqi::consistency`]. NaN when the quality features are off.
    pub consistency: f64,
    /// Baseline step across the beat relative to its amplitude; see [`crate::sqi::step_ratio`].
    pub step: f64,
    /// Largest probability, within ±40 ms of the R peak, that the codec_v7 network sees a beat
    /// (QRS frame, or a PVC, paced or fusion beat; see [`crate::codec::Codec::qrs_prob`] and
    /// [`StreamParams::codec_sqi`]). NaN when the network did not run.
    pub qrs_prob: f64,
    /// Beat type from the codec_v7 beat head (see [`crate::codec::BeatClass::kind`]):
    /// `BEAT_SINUS`, `BEAT_PVC`, `BEAT_PACED`, `BEAT_FUSION` or `BEAT_UNKNOWN` of
    /// [`crate::codec`]; `None` unless [`StreamParams::codec_batch_s`] is on.
    /// Supraventricular beats come out as sinus.
    pub kind: Option<u8>,
}

impl Beat {
    /// The beat matches no other beat (context or remembered) or is a step edge: likely noise
    /// or an artefact (square wave, calibration pulse). Flags 0.24 % of true beats on clean
    /// MIT-BIH (1.7 % of PVCs). False when the quality features are off (NaN).
    /// With the codec on, also when the network does not see a QRS at the beat
    /// (`qrs_prob` < [`crate::sqi::QRS_PROB_MIN`]).
    pub fn is_artifact(&self) -> bool {
        self.consistency < crate::sqi::CONSISTENCY_MIN || self.step > crate::sqi::STEP_MAX || self.qrs_prob < crate::sqi::QRS_PROB_MIN
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamParams {
    pub context_s: f64,
    pub step_s: f64,
    pub lookahead_s: f64,
    pub qrs: QrsParams,
    /// Compute [`Beat::sqi`] (experimental) and the artefact features. Costs about 0.04 ms CPU
    /// per second of ECG; when off, `sqi`, `consistency` and `step` are NaN.
    pub sqi: bool,
    /// Waveforms of this many previously emitted beats are remembered for the
    /// consistency feature, so that an ectopic beat matches an earlier one of its kind.
    pub memory_beats: usize,
    /// Check new beats with the codec_v7 network (crate feature `codec`) in every step where
    /// one of them has `sqi` below this value: 0 never (default), above 1 always,
    /// [`crate::sqi::CODEC_SQI`] (0.95) recommended. One run covers the last 5 s and costs
    /// about 12 ms CPU; with the gate it runs in 5 % of the steps of clean ECG.
    pub codec_sqi: f64,
    /// Beats first found more than this many seconds after they happened are dropped
    /// (see the module documentation). Must exceed `lookahead_s + step_s`; infinite keeps them all
    /// (as before 0.5), which can mean up to `context_s - step_s` late.
    pub max_delay_s: f64,
    /// Classify every beat with the codec_v7 network (crate feature `codec`): 0 never (default);
    /// otherwise beats are held and, every this many seconds (rounded to whole steps), the
    /// network runs once over the held beats with at least 1.5 s of signal before them. This
    /// sets [`Beat::kind`] and [`Beat::qrs_prob`] for every beat, replacing the
    /// [`StreamParams::codec_sqi`] gate. Beats then arrive up to this much later. 4 s
    /// (`CODEC_BATCH_S`) costs about 3.5 ms CPU per second of ECG with the same Se/PPV as the
    /// gate (see the crate README); at most 10 s.
    pub codec_batch_s: f64,
}

/// Recommended [`StreamParams::codec_batch_s`].
pub const CODEC_BATCH_S: f64 = 4.0;
/// Signal the network sees before the first beat of a batch (s); after the last one it sees at
/// least the lookahead. With 1 s the codec's left edge made it reject 1–3 % of true beats
/// that sat first in their batch (INCART kept Se 0.943 against 0.958 for the gate); 1.5 s
/// matches the gate to 0.003 for 10 % more CPU.
#[cfg(feature = "codec")]
const BATCH_MARGIN_S: f64 = 1.5;

impl Default for StreamParams {
    fn default() -> Self {
        StreamParams { context_s: 10.0, step_s: 1.0, lookahead_s: 1.5, qrs: QrsParams { fast: true, ..Default::default() }, sqi: true, memory_beats: 256, codec_sqi: 0.0, max_delay_s: 4.0, codec_batch_s: 0.0 }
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
    /// in samples; usize::MAX when unbounded
    max_delay: usize,
    mindelay: usize,
    buf: Vec<f64>,
    /// absolute sample index of buf[0]
    start: u64,
    pending: usize,
    last: Option<u64>,
    /// R amplitudes of the last emitted beats (for the SQI amplitude reference)
    amps: Vec<f64>,
    /// normalised waveforms of the last `memory_beats` emitted beats (oldest first)
    waves: std::collections::VecDeque<Vec<f64>>,
    /// codec batch: steps per batch (0 = off), steps since the last batch, beats held
    batch_steps: usize,
    steps: usize,
    held: Vec<Beat>,
    /// samples kept in `buf` (at least `context`; more when batching)
    keep: usize,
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
        let max_delay = if p.max_delay_s == f64::INFINITY { usize::MAX } else { secs(p.max_delay_s, "max_delay_s")? };
        if max_delay <= lookahead + step {
            return Err("max_delay_s must exceed lookahead_s + step_s".into());
        }
        if p.codec_sqi.is_nan() || p.codec_sqi < 0.0 {
            return Err(format!("codec_sqi must be >= 0; got {}", p.codec_sqi));
        }
        #[cfg(not(feature = "codec"))]
        if p.codec_sqi > 0.0 {
            return Err("codec_sqi > 0 needs openecg-core built with the `codec` feature".into());
        }
        #[cfg(feature = "codec")]
        if p.codec_sqi > 0.0 {
            crate::codec::Codec::v7()?;
        }
        if !(0.0..=10.0).contains(&p.codec_batch_s) {
            return Err(format!("codec_batch_s must be in [0, 10] s; got {}", p.codec_batch_s));
        }
        #[cfg(not(feature = "codec"))]
        if p.codec_batch_s > 0.0 {
            return Err("codec_batch_s > 0 needs openecg-core built with the `codec` feature".into());
        }
        let batch_steps = if p.codec_batch_s > 0.0 { ((p.codec_batch_s * fs / step as f64).round() as usize).max(1) } else { 0 };
        #[cfg_attr(not(feature = "codec"), allow(unused_mut))]
        let mut keep = context;
        #[cfg(feature = "codec")]
        if batch_steps > 0 {
            crate::codec::Codec::v7()?;
            // a held beat is at most one batch plus its own delay old, and needs the margin before it
            let delay = max_delay.min(context);
            keep = keep.max(batch_steps * step + delay + step + secs(BATCH_MARGIN_S, "margin")?);
        }
        let mindelay = ms_to_samples(p.qrs.mindelay_ms, fs);
        Ok(QrsStream {
            fs, p, context, step, lookahead, max_delay, mindelay, buf: Vec::with_capacity(keep + step), start: 0, pending: 0, last: None,
            amps: Vec::with_capacity(8), waves: std::collections::VecDeque::new(), batch_steps, steps: 0, held: vec![], keep,
        })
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
                let new = self.run(self.lookahead);
                if self.batch_steps == 0 {
                    out.extend(new);
                } else {
                    self.held.extend(new);
                    self.steps += 1;
                    if self.steps >= self.batch_steps {
                        self.steps = 0;
                        out.extend(self.classify_held());
                    }
                }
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
        let mut out = self.run(0);
        if self.batch_steps > 0 {
            self.held.append(&mut out);
            out = self.classify_held();
        }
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
        self.waves.clear();
        self.steps = 0;
        self.held.clear();
    }

    /// Total samples pushed since creation or the last reset.
    pub fn samples_seen(&self) -> u64 {
        self.start + self.buf.len() as u64
    }

    fn run(&mut self, hold: usize) -> Vec<Beat> {
        let n = self.buf.len();
        let from = n.saturating_sub(self.context);
        let win = &self.buf[from..];
        let det = match detect_core(win, self.fs, &self.p.qrs) {
            Ok(d) => d,
            Err(_) => return vec![], // too short so far
        };
        let Some(peaks) = det.peaks else { return vec![] }; // no QRS region
        let limit = win.len().saturating_sub(hold);
        let oldest = win.len().saturating_sub(self.max_delay);
        let base = self.start + from as u64;
        let mut new = vec![];
        let all = peaks.clone();
        for p in peaks.into_iter().filter(|&p| p < limit && p >= oldest) {
            let abs = base + p as u64;
            if self.last.is_none_or(|l| abs > l + self.mindelay as u64) {
                new.push(p);
                self.last = Some(abs);
            }
        }
        let w = measure_qrs_widths_with(win, self.fs, &new, &WidthParams::default()).unwrap_or_default();
        // the detector's own NaN-interpolated and high-passed window (no second filtering)
        let quality = self.p.sqi && !new.is_empty();
        let raw = det.sig;
        let hp = if quality && det.hp.len() == win.len() {
            det.hp
        } else if quality {
            highpass_05(&raw, self.fs).unwrap_or_default() // detector ran without high-pass
        } else {
            vec![]
        };
        let g: Vec<f64> = gradient(&hp).iter().map(|v| v.abs()).collect();
        let mut out = Vec::with_capacity(new.len());
        for (i, &p) in new.iter().enumerate() {
            let width_ms = w.ms.get(i).copied().unwrap_or(WidthParams::default().default_width_ms);
            let (amp, sqi, cons, step) = if hp.len() == win.len() {
                let amp = beat_amp(&hp, self.fs, p);
                let sqi = beat_sqi(&hp, &g, self.fs, p, amp, &self.amps, width_ms);
                let (cons, w) = consistency(&hp, self.fs, &all, p, self.waves.make_contiguous());
                // Remember the waveform only of beats that look like ECG, so that a stretch of
                // noise cannot build up a memory of noise picks that later vouch for each other.
                if let Some(w) = w {
                    if self.p.memory_beats > 0 && (sqi >= SQI_THRESHOLD || cons >= CONSISTENCY_MIN) {
                        if self.waves.len() >= self.p.memory_beats {
                            self.waves.pop_front();
                        }
                        self.waves.push_back(w);
                    }
                }
                (amp, sqi, cons, step_ratio(&raw, self.fs, p))
            } else {
                (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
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
                consistency: cons,
                step,
                qrs_prob: f64::NAN,
                kind: None,
            });
        }
        #[cfg(feature = "codec")]
        if self.batch_steps == 0 && self.p.codec_sqi > 0.0 && out.iter().any(|b| b.sqi.is_nan() || b.sqi < self.p.codec_sqi) {
            let at: Vec<usize> = new.clone();
            for (b, q) in out.iter_mut().zip(codec_qrs(&raw, self.fs, &at)) {
                b.qrs_prob = q;
            }
        }
        out
    }

    /// Run the codec over the held beats; returns them with `kind` and `qrs_prob` set.
    fn classify_held(&mut self) -> Vec<Beat> {
        #[cfg_attr(not(feature = "codec"), allow(unused_mut))]
        let mut held = std::mem::take(&mut self.held);
        #[cfg(feature = "codec")]
        if let Some(first) = held.first().map(|b| b.index) {
            let margin = ((BATCH_MARGIN_S * self.fs).round() as u64).max(1);
            let from = first.saturating_sub(margin).max(self.start);
            let s = (from - self.start) as usize;
            let at: Vec<usize> = held.iter().map(|b| b.index.saturating_sub(from) as usize).collect();
            if let Ok(r) = crate::codec::classify_beats(&self.buf[s.min(self.buf.len())..], self.fs, &at, BATCH_MARGIN_S) {
                for (b, c) in held.iter_mut().zip(r) {
                    if b.index >= from {
                        b.qrs_prob = c.qrs_prob;
                        b.kind = c.kind().and_then(|k| u8::try_from(k).ok());
                    }
                }
            }
        }
        held
    }

    fn trim(&mut self) {
        if self.buf.len() > self.keep {
            let drop = self.buf.len() - self.keep;
            self.buf.drain(..drop);
            self.start += drop as u64;
        }
    }
}

/// Seconds of signal the codec sees, ending at the newest sample. 5 s is as accurate as 10 s on
/// MIT-BIH and NSTDB (the beats checked sit 1.5–2.5 s before the end) at 40 % of the cost.
#[cfg(feature = "codec")]
const CODEC_WINDOW_S: f64 = 5.0;

/// codec_v7 beat probability at window samples `at` (window sampled at `fs`): the last
/// [`CODEC_WINDOW_S`] are resampled linearly to 500 Hz. NaN where it cannot be computed.
#[cfg(feature = "codec")]
fn codec_qrs(x: &[f64], fs: f64, at: &[usize]) -> Vec<f64> {
    use crate::codec::{Codec, CODEC_FS, MAX_SAMPLES};
    let nan = || vec![f64::NAN; at.len()];
    let Ok(c) = Codec::v7() else { return nan() };
    if x.len() < 2 {
        return nan();
    }
    let r = fs / CODEC_FS; // input samples per output sample
    let span = (x.len() - 1) as f64;
    let m = ((span / r).floor() as usize + 1).min((CODEC_WINDOW_S * CODEC_FS) as usize).min(MAX_SAMPLES);
    let t0 = span - (m - 1) as f64 * r; // input time of the first output sample
    let y: Vec<f64> = (0..m)
        .map(|j| {
            let t = t0 + j as f64 * r;
            let i = (t.floor() as usize).min(x.len() - 2);
            let f = t - i as f64;
            x[i] * (1.0 - f) + x[i + 1] * f
        })
        .collect();
    let idx: Vec<Option<usize>> = at.iter().map(|&p| {
        let j = ((p as f64 - t0) / r).round();
        (j >= 0.0 && (j as usize) < m).then_some(j as usize)
    }).collect();
    let valid: Vec<usize> = idx.iter().flatten().copied().collect();
    let Ok(q) = c.qrs_prob(&y, &valid, (0.04 * CODEC_FS) as usize) else { return nan() };
    let mut it = q.into_iter();
    idx.iter().map(|o| if o.is_some() { it.next().unwrap_or(f64::NAN) } else { f64::NAN }).collect()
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
                assert_eq!(format!("{a:?}"), format!("{:?}", run(&x, fs, frames)), "fs={fs} frames={frames:?}"); // NaN-aware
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
        assert_eq!(format!("{:?}", run(&x, fs, &[333])), format!("{beats:?}"));
    }

    #[test]
    fn artefacts_are_flagged_and_ecg_is_not() {
        let fs = 360.0;
        let x = ecg((60.0 * fs) as usize, fs, 0..0);
        let b = run(&x, fs, &[360]);
        let flagged = b.iter().filter(|b| b.is_artifact()).count();
        assert!(flagged * 50 < b.len(), "{flagged} of {} ECG beats flagged", b.len());
        let sq: Vec<f64> = (0..(60.0 * fs) as usize).map(|i| if (i as f64 / fs).fract() < 0.5 { 1.0 } else { -1.0 }).collect();
        let b = run(&sq, fs, &[360]);
        assert!(!b.is_empty() && b.iter().all(|b| b.is_artifact()), "{:?}", b.iter().filter(|b| !b.is_artifact()).count());
        let off = QrsStream::new(fs, StreamParams { sqi: false, ..Default::default() }).unwrap().push(&x);
        assert!(off.iter().all(|b| b.sqi.is_nan() && !b.is_artifact()));
    }

    #[cfg(feature = "codec")]
    #[test]
    fn codec_checks_beats() {
        let fs = 360.0;
        let p = StreamParams { codec_sqi: 2.0, ..Default::default() };
        let x = ecg((30.0 * fs) as usize, fs, 0..0);
        let mut s = QrsStream::new(fs, p).unwrap();
        let mut b = s.push(&x);
        b.extend(s.flush());
        let checked: Vec<_> = b.iter().filter(|b| b.qrs_prob.is_finite()).collect();
        assert!(checked.len() * 10 > b.len() * 9, "{} of {} checked", checked.len(), b.len());
        let low = checked.iter().filter(|b| b.qrs_prob < crate::sqi::QRS_PROB_MIN).count();
        assert!(low * 20 < checked.len(), "{low} of {} beats rejected by the codec", checked.len());
        // gate: clean beats above the gate are not checked
        let mut s = QrsStream::new(fs, StreamParams { codec_sqi: 1e-9, ..Default::default() }).unwrap();
        assert!(s.push(&x).iter().all(|b| b.qrs_prob.is_nan() || b.sqi.is_nan() || b.sqi < 1e-9));
    }

    /// Batched codec: the same beats as without it, each typed and checked, independent of
    /// how the input is cut, at most one batch later.
    #[cfg(feature = "codec")]
    #[test]
    fn codec_batch_types_every_beat() {
        let fs = 360.0;
        let x = ecg((40.0 * fs) as usize, fs, 0..0);
        let collect = |p: StreamParams, chunk: usize| -> (Vec<Beat>, u64) {
            let mut s = QrsStream::new(fs, p).unwrap();
            let (mut out, mut worst, mut seen) = (vec![], 0u64, 0u64);
            for c in x.chunks(chunk) {
                seen += c.len() as u64;
                let b = s.push(c);
                worst = b.iter().map(|b| seen - b.index).max().unwrap_or(0).max(worst);
                out.extend(b);
            }
            out.extend(s.flush());
            (out, worst)
        };
        let (plain, plain_delay) = collect(StreamParams::default(), 100);
        let p = StreamParams { codec_batch_s: CODEC_BATCH_S, ..Default::default() };
        let (typed, delay) = collect(p, 100);
        assert_eq!(plain.iter().map(|b| b.index).collect::<Vec<_>>(), typed.iter().map(|b| b.index).collect::<Vec<_>>());
        assert!(plain.iter().all(|b| b.kind.is_none()));
        assert!(typed.iter().all(|b| b.kind.is_some() && b.qrs_prob.is_finite()));
        let sinus = typed.iter().filter(|b| b.kind == Some(crate::codec::BEAT_SINUS as u8)).count();
        assert!(sinus * 10 > typed.len() * 9, "{sinus} of {} sinus", typed.len());
        assert!(delay <= plain_delay + (CODEC_BATCH_S * fs) as u64, "{delay} vs {plain_delay}");
        let (other, _) = collect(p, 997);
        assert_eq!(typed, other);
        assert!(QrsStream::new(fs, StreamParams { codec_batch_s: 10.5, ..Default::default() }).is_err());
        assert!(QrsStream::new(fs, StreamParams { codec_batch_s: f64::NAN, ..Default::default() }).is_err());
        assert!(QrsStream::new(fs, StreamParams { codec_batch_s: -1.0, ..Default::default() }).is_err());
    }

    /// Every beat leaves the stream at most `max_delay_s` after it happened, also after a
    /// burst of large artefacts followed by small noise (the case that produced late finds).
    #[test]
    fn delay_is_bounded() {
        let fs = 250.0;
        let base = ecg(fs as usize * 120, fs, 0..0);
        let x: Vec<f64> = base
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let t = i as f64 / fs;
                let spike = if (40.0..42.0).contains(&t) && i % 50 == 0 { 20.0 } else { 0.0 };
                if t < 40.0 { v } else { 0.05 * (v * 997.0).sin() + spike }
            })
            .collect();
        let late = |max_delay_s: f64| -> u64 {
            let p = StreamParams { max_delay_s, ..Default::default() };
            let mut s = QrsStream::new(fs, p).unwrap();
            let mut worst = 0;
            for (k, c) in x.chunks(100).enumerate() {
                let seen = (k * 100 + c.len()) as u64;
                worst = s.push(c).iter().map(|b| seen - b.index).max().unwrap_or(0).max(worst);
            }
            worst
        };
        eprintln!("worst delay unbounded: {} samples", late(f64::INFINITY));
        for max_delay_s in [3.0, 4.0, 6.0] {
            assert!(late(max_delay_s) <= (max_delay_s * fs) as u64);
        }
    }

    #[test]
    fn bad_parameters_are_errors() {
        assert!(QrsStream::new(360.0, StreamParams { codec_sqi: f64::NAN, ..Default::default() }).is_err());
        assert!(QrsStream::new(360.0, StreamParams { codec_sqi: -1.0, ..Default::default() }).is_err());
        assert!(QrsStream::new(360.0, StreamParams { max_delay_s: 2.5, ..Default::default() }).is_err());
        assert!(QrsStream::new(360.0, StreamParams { max_delay_s: f64::NAN, ..Default::default() }).is_err());
        assert!(QrsStream::new(360.0, StreamParams { max_delay_s: f64::INFINITY, ..Default::default() }).is_ok());
        #[cfg(not(feature = "codec"))]
        assert!(QrsStream::new(360.0, StreamParams { codec_sqi: 0.95, ..Default::default() }).is_err());
        #[cfg(not(feature = "codec"))]
        assert!(QrsStream::new(360.0, StreamParams { codec_batch_s: 4.0, ..Default::default() }).is_err());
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

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod profile {
    use super::*;
    use crate::dsp::*;
    use crate::qrs::{detect_qrs_with, highpass_05};
    use crate::sqi::*;
    use std::time::Instant;

    /// cargo test --release -p openecg-core profile -- --ignored --nocapture
    #[test]
    #[ignore]
    fn stage_times() {
        let fs = 500.0;
        let x: Vec<f64> = (0..5000)
            .map(|i| {
                let ph = (i as f64 / fs * 1.2).fract();
                (-((ph - 0.3) / 0.012f64).powi(2)).exp() + 0.01 * ((i * 7919 % 1000) as f64 / 1000.0 - 0.5)
            })
            .collect();
        let reps = 2000;
        let t = |label: &str, f: &mut dyn FnMut()| {
            let t0 = Instant::now();
            for _ in 0..reps {
                f();
            }
            println!("{label:<36} {:>8.1} us", t0.elapsed().as_secs_f64() * 1e6 / reps as f64);
        };
        let qp = QrsParams { fast: true, ..Default::default() };
        let pk = detect_qrs_with(&x, fs, &qp).unwrap().unwrap();
        let hp = highpass_05(&x, fs).unwrap();
        let g: Vec<f64> = gradient(&hp).iter().map(|v| v.abs()).collect();
        let p = pk[pk.len() - 3];
        let mem: Vec<Vec<f64>> = pk.iter().filter_map(|&q| wave(&hp, fs, q)).cycle().take(256).collect();
        t("detect_qrs fast (10 s window)", &mut || { std::hint::black_box(detect_qrs_with(&x, fs, &qp).unwrap()); });
        t("  of which: highpass filtfilt", &mut || { std::hint::black_box(highpass_05(&x, fs).unwrap()); });
        t("measure_qrs_widths (1 beat)", &mut || { std::hint::black_box(measure_qrs_widths_with(&x, fs, &[p], &WidthParams::default()).unwrap()); });
        t("interp_nan + highpass (SQI)", &mut || { std::hint::black_box(highpass_05(&interp_nan(&x), fs).unwrap()); });
        t("gradient |.| (SQI)", &mut || { std::hint::black_box(gradient(&hp).iter().map(|v| v.abs()).collect::<Vec<f64>>()); });
        t("beat_sqi (1 beat, incl. DFT)", &mut || { std::hint::black_box(beat_sqi(&hp, &g, fs, p, 1.0, &[1.0; 8], 80.0)); });
        let seg = &hp[p - 500..p + 500];
        t("  band_ratio (2 s, Goertzel)", &mut || { std::hint::black_box(band_ratio(seg, 0.0, fs)); });
        t("consistency (1 beat, 256 memory)", &mut || { std::hint::black_box(consistency(&hp, fs, &pk, p, &mem)); });
        t("step_ratio (1 beat)", &mut || { std::hint::black_box(step_ratio(&x, fs, p)); });
        let mut s = QrsStream::new(fs, StreamParams::default()).unwrap();
        let long: Vec<f64> = x.iter().cycle().take(5000 * 30).copied().collect();
        let t0 = Instant::now();
        let n = s.push(&long).len();
        println!("stream 300 s at 500 Hz: {:.3} ms per s of ECG ({n} beats)", t0.elapsed().as_secs_f64() * 1e3 / 300.0);
    }
}
