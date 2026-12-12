//! Per-beat signal quality (SQI) for streamed beats. **Experimental.**
//!
//! A logistic score in [0, 1] from six unit-free features of the 0.5 Hz high-passed signal
//! around the beat: kurtosis of ±1 s, the 5–15 / 5–40 Hz power ratio of ±1 s, the largest and
//! the median |slope| outside the QRS (±80 ms) relative to the QRS slope, the R amplitude
//! relative to the previous (up to 8) beats, and the QRS width. Trained on MIT-BIH with NSTDB
//! electrode-motion, muscle and baseline noise added at 0–18 dB (records 118 and 119 held
//! out); see `rust/README.md` for the evaluation. Higher is cleaner.

/// Score below which a beat is likely noise. On clean MIT-BIH it drops about 0.2 % of true
/// beats; on NSTDB at 12 dB it raises PPV from 0.90 to about 0.94.
pub const SQI_THRESHOLD: f64 = 0.67;

const COEF: [f64; 6] = [2.176, 1.547, -0.766, -1.204, 2.985, 0.203];
const BIAS: f64 = -4.192;

/// Features of the beat at `p` in the high-passed window `x`; `amp_hist` holds the R
/// amplitudes (peak-to-peak of ±60 ms) of the previous beats, newest last.
pub(crate) fn beat_amp(x: &[f64], fs: f64, p: usize) -> f64 {
    let q = (0.06 * fs) as usize;
    let lo = p.saturating_sub(q);
    let hi = (p + q + 1).min(x.len());
    if lo >= hi {
        return 0.0;
    }
    let s = &x[lo..hi];
    let mx = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mn = s.iter().copied().fold(f64::INFINITY, f64::min);
    mx - mn
}

fn median(v: &[f64]) -> f64 {
    crate::dsp::median(v)
}

/// Logistic SQI of one beat. `g` is |gradient(x)|. Never panics; NaN features give NaN.
pub(crate) fn beat_sqi(x: &[f64], g: &[f64], fs: f64, p: usize, amp: f64, amp_hist: &[f64], width_ms: f64) -> f64 {
    let n = x.len();
    if p >= n || g.len() != n {
        return f64::NAN;
    }
    let h1 = fs as usize;
    let q = (0.06 * fs) as usize;
    let e = (0.08 * fs) as usize;
    let lo = p.saturating_sub(h1);
    let hi = (p + h1).min(n);
    let seg = &x[lo..hi];
    let m = seg.len() as f64;
    if seg.len() < 4 {
        return f64::NAN;
    }
    let mean = seg.iter().sum::<f64>() / m;
    let var = seg.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / m;
    let sd = var.sqrt() + 1e-12;
    let kurt = seg.iter().map(|v| ((v - mean) / sd).powi(4)).sum::<f64>() / m;
    let psqi = band_ratio(seg, mean, fs);
    let qrs_slope = g[p.saturating_sub(q)..(p + q + 1).min(n)].iter().copied().fold(0.0, f64::max) + 1e-12;
    let (elo, ehi) = (p.saturating_sub(e), (p + e + 1).min(n));
    let outside: Vec<f64> = (lo..hi).filter(|&i| i < elo || i >= ehi).map(|i| g[i]).collect();
    let (out_max, out_med) = if outside.is_empty() {
        (0.0, 0.0)
    } else {
        (outside.iter().copied().fold(0.0, f64::max), median(&outside))
    };
    let ref_amp = if amp_hist.len() >= 3 { median(amp_hist) } else { amp };
    let f = [kurt, psqi, out_max / qrs_slope, out_med / qrs_slope, amp / (ref_amp + 1e-12), width_ms];
    let mut z = BIAS;
    for (c, v) in COEF.iter().zip(f) {
        z += c * v.clamp(1e-3, 1e4).ln();
    }
    1.0 / (1.0 + (-z).exp())
}

/// Power in 5–15 Hz over power in 5–40 Hz of `seg - mean`, on the rfft bins k·fs/N
/// (numpy `rfft` bins, so it matches the Python feature). Each bin's power comes from the
/// Goertzel recurrence: one multiply and two adds per sample, about 3x cheaper than
/// rotating a phasor; equal to the DFT up to rounding.
pub(crate) fn band_ratio(seg: &[f64], mean: f64, fs: f64) -> f64 {
    const L: usize = 8; // bins run side by side: the recurrence is latency-bound, lanes are not
    let n = seg.len();
    let bins: Vec<(f64, bool)> = (0..=n / 2)
        .filter_map(|k| {
            let f = k as f64 * fs / n as f64;
            (5.0..=40.0).contains(&f).then(|| (2.0 * (2.0 * std::f64::consts::PI * k as f64 / n as f64).cos(), f <= 15.0))
        })
        .collect();
    let (mut num, mut den) = (0.0, 0.0);
    for chunk in bins.chunks(L) {
        let mut c2 = [0.0f64; L];
        for (c, b) in c2.iter_mut().zip(chunk) {
            *c = b.0;
        }
        let (mut s1, mut s2) = ([0.0f64; L], [0.0f64; L]);
        for v in seg {
            let d = v - mean;
            for l in 0..L {
                let s0 = d + c2[l] * s1[l] - s2[l];
                s2[l] = s1[l];
                s1[l] = s0;
            }
        }
        for (l, b) in chunk.iter().enumerate() {
            let pw = s1[l] * s1[l] + s2[l] * s2[l] - c2[l] * s1[l] * s2[l];
            den += pw;
            if b.1 {
                num += pw;
            }
        }
    }
    num / (den + 1e-12)
}

/// Beats whose [`consistency`] is below this, or whose [`step_ratio`] is above
/// [`STEP_MAX`], are likely artefacts (see [`crate::Beat::is_artifact`]).
pub const CONSISTENCY_MIN: f64 = 0.7;
pub const STEP_MAX: f64 = 0.7;
/// [`crate::stream::Beat::qrs_prob`] below this flags the beat (codec on only).
pub const QRS_PROB_MIN: f64 = 0.5;
/// Recommended [`crate::stream::StreamParams::codec_sqi`] gate.
pub const CODEC_SQI: f64 = 0.95;

/// Largest Pearson correlation of the beat's ±100 ms high-passed waveform with that of any
/// other R peak in `peaks` (all peaks of the current context, past and lookahead). Real
/// beats repeat; picks in noise do not. 0 when there is no other beat.
pub(crate) fn wave(x: &[f64], fs: f64, q: usize) -> Option<Vec<f64>> {
    let h = (0.1 * fs) as usize;
    if q < h || q + h + 1 > x.len() {
        return None;
    }
    let w = &x[q - h..q + h + 1];
    let m = w.iter().sum::<f64>() / w.len() as f64;
    let v: Vec<f64> = w.iter().map(|a| a - m).collect();
    let nrm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
    if nrm.is_finite() && nrm > 0.0 {
        Some(v.iter().map(|a| a / nrm).collect())
    } else {
        None
    }
}

/// Largest Pearson correlation of the beat's ±100 ms high-passed waveform with that of any
/// other R peak in `peaks` (all peaks of the current context, past and lookahead) and with the
/// remembered waveforms of earlier beats in `memory`. Real beats — ectopic ones included —
/// repeat; picks in noise do not. 0 when there is nothing to compare with.
pub(crate) fn consistency(x: &[f64], fs: f64, peaks: &[usize], p: usize, memory: &[Vec<f64>]) -> (f64, Option<Vec<f64>>) {
    let Some(me) = wave(x, fs, p) else { return (0.0, None) };
    let dot = |o: &[f64]| -> f64 { if o.len() == me.len() { me.iter().zip(o).map(|(a, b)| a * b).sum() } else { 0.0 } };
    let mut best = 0.0f64;
    for &q in peaks {
        if q != p {
            if let Some(o) = wave(x, fs, q) {
                best = best.max(dot(&o));
            }
        }
    }
    for o in memory {
        best = best.max(dot(o));
    }
    (best, Some(me))
}

/// |median(raw[p+60..p+200 ms]) − median(raw[p−200..p−60 ms])| / peak-to-peak(raw[p±60 ms]).
/// A QRS returns to the baseline it left (small); a step edge — square wave, calibration
/// pulse, electrode pop — does not (about 1).
pub(crate) fn step_ratio(raw: &[f64], fs: f64, p: usize) -> f64 {
    let n = raw.len();
    let (q, a) = ((0.06 * fs) as usize, (0.2 * fs) as usize);
    if p >= n {
        return f64::NAN;
    }
    let pre = &raw[p.saturating_sub(a)..p.saturating_sub(q)];
    let post = &raw[(p + q).min(n)..(p + a).min(n)];
    if pre.is_empty() || post.is_empty() {
        return 0.0;
    }
    let s = &raw[p.saturating_sub(q)..(p + q + 1).min(n)];
    let amp = s.iter().copied().fold(f64::NEG_INFINITY, f64::max) - s.iter().copied().fold(f64::INFINITY, f64::min);
    (median(post) - median(pre)).abs() / (amp + 1e-12)
}
