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
/// (numpy `rfft` bins, so it matches the Python feature). Phasor recurrence, no trig per sample.
fn band_ratio(seg: &[f64], mean: f64, fs: f64) -> f64 {
    let n = seg.len();
    let (mut num, mut den) = (0.0, 0.0);
    for k in 0..=n / 2 {
        let f = k as f64 * fs / n as f64;
        if !(5.0..=40.0).contains(&f) {
            continue;
        }
        let w = -2.0 * std::f64::consts::PI * k as f64 / n as f64;
        let (c, s) = (w.cos(), w.sin());
        let (mut pr, mut pi) = (1.0f64, 0.0f64);
        let (mut re, mut im) = (0.0, 0.0);
        for (j, v) in seg.iter().enumerate() {
            let d = v - mean;
            re += d * pr;
            im += d * pi;
            let t = pr * c - pi * s;
            pi = pr * s + pi * c;
            pr = t;
            if j % 256 == 255 {
                // renormalise the phasor against drift
                let r = (pr * pr + pi * pi).sqrt();
                pr /= r;
                pi /= r;
            }
        }
        let pw = re * re + im * im;
        den += pw;
        if f <= 15.0 {
            num += pw;
        }
    }
    num / (den + 1e-12)
}
