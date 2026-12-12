//! QRS R-peak detection and per-beat QRS width: the algorithms of `openecg.qrs`.
//!
//! Detector: Makowski's gradient-thresholded QRS detector (NeuroKit2
//! `_ecg_findpeaks_neurokit`, MIT licence, Copyright (c) 2020 Dominique Makowski),
//! re-implemented for openecg. See the Python module for the step-by-step description.

use crate::dsp::*;

/// Parameters of [`detect_qrs_with`]; `Default` gives the values of `openecg.detect_qrs`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QrsParams {
    pub smoothwindow_ms: f64,
    pub avgwindow_ms: f64,
    pub gradthreshweight: f64,
    pub minlenweight: f64,
    pub mindelay_ms: f64,
    pub highpass: bool,
    /// Use the O(n) running-sum boxcar ([`boxcar_smooth_fast`]) for the detector's 100 ms
    /// and 750 ms smoothing. About 10x faster; peaks can differ from the Python package
    /// where a sample sits within rounding error of the threshold.
    pub fast: bool,
}

impl Default for QrsParams {
    fn default() -> Self {
        QrsParams {
            smoothwindow_ms: 100.0,
            avgwindow_ms: 750.0,
            gradthreshweight: 1.5,
            minlenweight: 0.4,
            mindelay_ms: 300.0,
            highpass: true,
            fast: false,
        }
    }
}

/// Parameters of [`measure_qrs_widths_with`]; `Default` gives the values of
/// `openecg.measure_qrs_widths`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WidthParams {
    pub search_window_ms: f64,
    pub isoelectric_window_ms: f64,
    pub baseline_multiplier: f64,
    pub smooth_ms: f64,
    pub physiological_min_ms: f64,
    pub default_width_ms: f64,
}

impl Default for WidthParams {
    fn default() -> Self {
        WidthParams {
            search_window_ms: 100.0,
            isoelectric_window_ms: 250.0,
            baseline_multiplier: 3.0,
            smooth_ms: 8.0,
            physiological_min_ms: 40.0,
            default_width_ms: 80.0,
        }
    }
}

/// Per-beat QRS widths (ms) and the walk's onset/offset samples, parallel to the peaks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Widths {
    pub ms: Vec<f64>,
    pub on: Vec<usize>,
    pub off: Vec<usize>,
}

/// Zero-phase 0.5 Hz Butterworth high-pass.
pub(crate) fn highpass_05(sig: &[f64], fs: f64) -> Res<Vec<f64>> {
    let cutoff = 0.5 / (0.5 * fs);
    if cutoff >= 1.0 {
        return Ok(sig.to_vec());
    }
    let (b, a) = butter_high(2, cutoff)?;
    let padlen = (sig.len() as i64 - 1).min(3 * (a.len().max(b.len()) as i64 + 1));
    if padlen <= 0 {
        filtfilt(&b, &a, sig)
    } else {
        filtfilt_pad(&b, &a, sig, padlen as usize)
    }
}

/// `openecg.detect_qrs(signal, fs)`: sorted R-peak sample indices (empty when none).
pub fn detect_qrs(signal: &[f64], fs: f64) -> Res<Vec<usize>> {
    Ok(detect_qrs_opt(signal, fs)?.unwrap_or_default())
}

/// [`detect_qrs`], telling the early exits of the Python function (`None`: no usable signal
/// or no QRS region at all) apart from a completed search that found no beat.
pub fn detect_qrs_opt(signal: &[f64], fs: f64) -> Res<Option<Vec<usize>>> {
    detect_qrs_with(signal, fs, &QrsParams::default())
}

/// [`detect_qrs_opt`] with explicit parameters.
pub fn detect_qrs_with(signal: &[f64], fs: f64, p: &QrsParams) -> Res<Option<Vec<usize>>> {
    Ok(detect_core(signal, fs, p)?.peaks)
}

/// The detector's result together with its intermediate signals, so that the stream's
/// quality features reuse them instead of filtering the window again.
pub(crate) struct Detected {
    pub peaks: Option<Vec<usize>>,
    /// the input with NaN interpolated (empty on the earliest exits)
    pub sig: Vec<f64>,
    /// `sig` after the 0.5 Hz high-pass (empty on the earliest exits or with `highpass: false`)
    pub hp: Vec<f64>,
}

pub(crate) fn detect_core(signal: &[f64], fs: f64, p: &QrsParams) -> Res<Detected> {
    check_fs(fs)?;
    if signal.is_empty() || signal.iter().all(|v| v.is_nan()) {
        return Ok(Detected { peaks: None, sig: vec![], hp: vec![] });
    }
    let sig = interp_nan(signal);
    if (sig.len() as i64) < 8.max((0.05 * fs) as i64) {
        return Ok(Detected { peaks: None, sig, hp: vec![] });
    }
    let proc = if p.highpass { highpass_05(&sig, fs)? } else { sig.clone() };
    let peaks = find_beats(&sig, &proc, fs, p)?;
    let hp = if p.highpass { proc } else { vec![] };
    Ok(Detected { peaks, sig, hp })
}

fn find_beats(sig: &[f64], proc: &[f64], fs: f64, p: &QrsParams) -> Res<Option<Vec<usize>>> {

    let absgrad: Vec<f64> = gradient(proc).iter().map(|v| v.abs()).collect();
    let smooth: fn(&[f64], usize) -> Vec<f64> = if p.fast { boxcar_smooth_fast } else { boxcar_smooth };
    let smoothgrad = smooth(&absgrad, ms_to_samples(p.smoothwindow_ms, fs));
    let avggrad = smooth(&smoothgrad, ms_to_samples(p.avgwindow_ms, fs));
    if avggrad.len() != absgrad.len() {
        // numpy: the 'same' convolution grows to the kernel length -> broadcast error
        return Err("signal shorter than the averaging window (operands could not be broadcast together)".into());
    }
    let mindelay = ms_to_samples(p.mindelay_ms, fs) as i64;

    let mask: Vec<bool> = smoothgrad.iter().zip(&avggrad).map(|(s, a)| *s > p.gradthreshweight * a).collect();
    let mut beg: Vec<usize> = vec![];
    let mut end: Vec<usize> = vec![];
    for (i, w) in mask.windows(2).enumerate() {
        if !w[0] && w[1] {
            beg.push(i);
        } else if w[0] && !w[1] {
            end.push(i);
        }
    }
    let Some(&first_beg) = beg.first() else { return Ok(None) };
    if end.is_empty() {
        return Ok(None);
    }
    let end: Vec<usize> = end.into_iter().filter(|&e| e > first_beg).collect();
    let num = beg.len().min(end.len());
    if num == 0 {
        return Ok(None);
    }
    let lens: Vec<f64> = (0..num).map(|i| end[i] as f64 - beg[i] as f64).collect();
    let min_len = mean(&lens) * p.minlenweight;

    let absmax = |s: &[f64]| argmax(&s.iter().map(|v| v.abs()).collect::<Vec<f64>>());
    let mut accepted: Vec<usize> = vec![];
    let mut last_peak = -mindelay - 1;
    for i in 0..num {
        let (b, e) = (beg[i], end[i]);
        if (e as f64 - b as f64) < min_len {
            continue;
        }
        let seg: &[f64] = if e > b { &sig[b..e] } else { &[] };
        let peak = if seg.len() < 3 {
            b + absmax(seg)
        } else {
            let neg: Vec<f64> = seg.iter().map(|v| -v).collect();
            let mut best: Option<usize> = None;
            let mut best_prom = f64::NEG_INFINITY;
            for s in [seg, &neg[..]] {
                let (loc, proms) = find_peaks_prom(s);
                if loc.is_empty() {
                    continue;
                }
                let k = argmax(&proms);
                if proms[k] > best_prom {
                    best_prom = proms[k];
                    best = Some(b + loc[k]);
                }
            }
            best.unwrap_or_else(|| b + absmax(seg))
        };
        if peak as i64 - last_peak > mindelay {
            accepted.push(peak);
            last_peak = peak as i64;
        }
    }

    // Drop peaks whose deflection is far below the median peak deflection.
    if accepted.len() >= 3 {
        let sig_med = median(sig);
        let amp: Vec<f64> = accepted.iter().map(|&p| (sig[p] - sig_med).abs()).collect();
        let med = median(&amp);
        if med > 0.0 {
            accepted = accepted.iter().zip(&amp).filter(|(_, a)| **a >= 0.4 * med).map(|(p, _)| *p).collect();
        }
    }
    Ok(Some(accepted))
}

/// `openecg.measure_qrs_widths(signal, fs, peaks)` with default parameters: widths in ms.
/// A bad sampling rate gives the default width for every beat.
pub fn measure_qrs_widths(signal: &[f64], fs: f64, peaks: &[usize]) -> Vec<f64> {
    match measure_qrs_widths_with(signal, fs, peaks, &WidthParams::default()) {
        Ok(w) => w.ms,
        Err(_) => vec![WidthParams::default().default_width_ms; peaks.len()],
    }
}

/// `openecg.measure_qrs_widths(..., return_boundaries=True)` with explicit parameters.
pub fn measure_qrs_widths_with(signal: &[f64], fs: f64, peaks: &[usize], wp: &WidthParams) -> Res<Widths> {
    check_fs(fs)?;
    let np_ = peaks.len();
    if signal.is_empty() || peaks.is_empty() {
        return Ok(Widths { ms: vec![0.0; np_], on: peaks.to_vec(), off: peaks.to_vec() });
    }
    let sig = interp_nan(signal);
    let n = sig.len() as i64;
    let mut grad: Vec<f64> = gradient(&sig).iter().map(|v| v.abs()).collect();
    let smooth_n = ms_to_samples(wp.smooth_ms, fs);
    if smooth_n > 1 {
        grad = boxcar_smooth(&grad, smooth_n);
    }
    let ng = grad.len() as i64;
    let win_s = pyround(wp.search_window_ms * fs / 1000.0) as i64;
    let iso_s = pyround(wp.isoelectric_window_ms * fs / 1000.0) as i64;
    let min_samples = ms_to_samples(wp.physiological_min_ms, fs) as i64;
    let half_default = ms_to_samples(wp.default_width_ms / 2.0, fs) as i64;
    let ladder = [wp.baseline_multiplier, 2.0, 1.5, 1.2, 1.0];

    let mut out = Widths { ms: Vec::with_capacity(np_), on: Vec::with_capacity(np_), off: Vec::with_capacity(np_) };
    for &pk in peaks {
        let p = pk as i64;
        let impute = |out: &mut Widths| {
            out.ms.push(wp.default_width_ms);
            out.on.push((p - half_default).max(0) as usize);
            out.off.push((p + half_default).min(n).max(0) as usize);
        };
        let (lo_iso, hi_iso) = ((p - iso_s).max(0), (p + iso_s).min(ng));
        if hi_iso - lo_iso < 8 {
            impute(&mut out);
            continue;
        }
        let baseline = percentile(&grad[lo_iso as usize..hi_iso as usize], 25.0);
        if baseline <= 0.0 {
            impute(&mut out);
            continue;
        }
        let (lo, hi) = ((p - win_s).max(0), (p + win_s).min(ng));
        let rel = p - lo;
        if hi <= lo || rel < 0 || rel >= hi - lo {
            impute(&mut out);
            continue;
        }
        let local = &grad[lo as usize..hi as usize];
        let rel = rel as usize;
        let (mut measured, mut ml, mut mr) = (0i64, rel, rel);
        for mult in ladder {
            let thr = baseline * mult;
            #[allow(clippy::neg_cmp_op_on_partial_ord)] // NaN must skip, like numpy
            if !(local[rel] > thr) {
                continue;
            }
            let mut l = rel;
            while l > 0 && local[l - 1] > thr {
                l -= 1;
            }
            let mut r = rel;
            while r + 1 < local.len() && local[r + 1] > thr {
                r += 1;
            }
            let run = (r - l) as i64;
            if run >= min_samples {
                (measured, ml, mr) = (run, l, r);
                break;
            }
            if run > measured {
                (measured, ml, mr) = (run, l, r);
            }
        }
        if measured >= min_samples {
            out.ms.push(measured as f64 * 1000.0 / fs);
            out.on.push(lo as usize + ml);
            out.off.push(lo as usize + mr);
        } else {
            impute(&mut out);
        }
    }
    Ok(out)
}
