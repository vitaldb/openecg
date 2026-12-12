//! Rule-based AFib decision on short (about 10 s) windows: the algorithm of `openecg.afib`.
//! See the Python module for the rules, their thresholds and references.

use crate::dsp::*;
use crate::qrs::{detect_qrs_with, measure_qrs_widths, QrsParams};

fn cosen(rr: &[f64], deadband: f64) -> f64 {
    let n = rr.len();
    if n < 3 {
        return 0.0;
    }
    let mean_rr = mean(rr);
    if std(rr) < deadband {
        return 0.0;
    }
    let mut best: Option<f64> = None;
    for rf in [0.03, 0.05, 0.08, 0.12, 0.18, 0.25] {
        let r = deadband.max(rf * mean_rr);
        let (mut a, mut b) = (0u64, 0u64);
        for i in 0..n {
            for j in 0..n {
                if i == j {
                    continue;
                }
                let d = (rr[i] - rr[j]).abs();
                if d <= r {
                    b += 1;
                }
                if i < n - 1 && j < n - 1 && d.max((rr[i + 1] - rr[j + 1]).abs()) <= r {
                    a += 1;
                }
            }
        }
        if a == 0 || b == 0 {
            continue;
        }
        let se = -(a as f64 / b as f64).ln() - (mean_rr / 1000.0).ln();
        if best.is_none_or(|v| se > v) {
            best = Some(se);
        }
    }
    best.unwrap_or(0.0)
}

fn deadbanded_diff(rr: &[f64], deadband: f64) -> Vec<f64> {
    rr.windows(2)
        .map(|w| {
            let d = w[1] - w[0];
            if deadband > 0.0 && d.abs() < deadband {
                0.0
            } else {
                d
            }
        })
        .collect()
}

fn sarkar_fill(rr: &[f64], deadband: f64) -> f64 {
    let drr = deadbanded_diff(rr, deadband);
    if drr.len() < 3 {
        return 0.0;
    }
    const BIN: f64 = 80.0;
    const GRID: i64 = 13;
    let lo = -((GRID / 2) as f64) * BIN;
    let cell = |v: f64| (((v - lo) / BIN).floor() as i64).clamp(0, GRID - 1);
    let mut seen = [false; (GRID * GRID) as usize];
    for w in drr.windows(2) {
        seen[(cell(w[0]) * GRID + cell(w[1])) as usize] = true;
    }
    seen.iter().filter(|s| **s).count() as f64 / (GRID * GRID) as f64
}

fn dom_cluster_frac(rr: &[f64], deadband: f64) -> f64 {
    let n = rr.len();
    if n == 0 {
        return 0.0;
    }
    let tol = deadband.max(0.06 * mean(rr));
    let most = rr.iter().map(|a| rr.iter().filter(|&&v| (a - v).abs() <= tol).count()).max().unwrap_or(0);
    most as f64 / n as f64
}

fn rmssd_ms(rr: &[f64], deadband: f64) -> f64 {
    let drr = deadbanded_diff(rr, deadband);
    if drr.is_empty() {
        return 0.0;
    }
    mean(&drr.iter().map(|d| d * d).collect::<Vec<f64>>()).sqrt()
}

fn prr_rel8(rr: &[f64]) -> f64 {
    if rr.len() < 2 {
        return 0.0;
    }
    let thresh = 0.0f64.max(0.01 * 8.0 * mean(rr));
    let hits = rr.windows(2).filter(|w| (w[1] - w[0]).abs() >= thresh).count();
    hits as f64 / (rr.len() - 1) as f64
}

fn cv_rr(rr: &[f64]) -> f64 {
    if rr.len() < 2 {
        return 0.0;
    }
    let (s, m) = (std(rr), mean(rr));
    if s < 0.0 || m < 1e-6 {
        return 0.0;
    }
    s / m
}

fn mask_wide_related_rr(rr: &[f64], widths: &[f64]) -> Vec<f64> {
    if widths.is_empty() || rr.is_empty() {
        return rr.to_vec();
    }
    let thr = 120.0f64.max(1.25 * median(widths));
    let wide: Vec<bool> = widths.iter().map(|w| *w >= thr).collect();
    if !wide.iter().any(|w| *w) {
        return rr.to_vec();
    }
    let is_wide = |i: usize| wide.get(i).copied().unwrap_or(false);
    (0..rr.len()).filter(|&i| !is_wide(i) && !is_wide(i + 1)).map(|i| rr[i]).collect()
}

fn adaptive_veto(widths: &[f64]) -> bool {
    let n = widths.len();
    if n == 0 {
        return false;
    }
    let n_wide = widths.iter().filter(|w| **w >= 115.0).count();
    n_wide >= 2.max((0.30 * n as f64).ceil() as usize)
}

fn main_rules_fire(rr: &[f64]) -> bool {
    if rr.len() < 4 {
        return false;
    }
    cosen(rr, 0.0) >= 3.078
        || cosen(rr, 5.0) >= 2.351
        || dom_cluster_frac(rr, 70.0) <= 0.25
        || sarkar_fill(rr, 15.0) >= 0.05917
        || cosen(rr, 70.0) >= 2.465
        || dom_cluster_frac(rr, 50.0) <= 0.2727
        || sarkar_fill(rr, 40.0) >= 0.05917
        || rmssd_ms(rr, 0.0) >= 682.6
}

fn short_window_safety_net(rr: &[f64], widths: &[f64]) -> bool {
    if rr.is_empty() || rr.len() > 10 {
        return false;
    }
    if widths.iter().any(|w| *w >= 120.0) {
        return false;
    }
    let rr_min = rr.iter().copied().fold(f64::INFINITY, f64::min);
    let rr_max = rr.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if rr_min < 1.0 || rr_max / rr_min > 2.4 {
        return false;
    }
    prr_rel8(rr) >= 0.70 && cv_rr(rr) >= 0.15 && dom_cluster_frac(rr, 0.0) <= 0.40
}

/// Per-stage outcome of the AFib pipeline (`openecg.afib_score`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AfibScore {
    pub is_afib: bool,
    pub reason: &'static str,
    pub n_beats: usize,
    pub rr_ms: Vec<f64>,
    pub widths_ms: Vec<f64>,
    pub vetoed: bool,
    pub main_fire: bool,
    pub safety_fire: bool,
}

/// `openecg.afib_score(signal, fs)`. `Err` only for a bad sampling rate (or a signal shorter
/// than the detector's 750 ms averaging window); a signal without any QRS region (flat,
/// all-NaN) is "insufficient beats".
///
/// Up to openecg 0.12 the Python function raised on such signals (it could not unpack the
/// bare empty array `detect_qrs(..., return_widths=True)` returned on an early exit).
pub fn afib_score(signal: &[f64], fs: f64) -> Res<AfibScore> {
    afib_score_with(signal, fs, &QrsParams::default())
}

/// [`afib_score`] with explicit detector parameters (e.g. `fast: true`).
pub fn afib_score_with(signal: &[f64], fs: f64, qp: &QrsParams) -> Res<AfibScore> {
    let peaks = detect_qrs_with(signal, fs, qp)?.unwrap_or_default();
    afib_from_peaks(signal, fs, &peaks)
}

/// The AFib rules on R peaks found elsewhere (e.g. by [`crate::QrsStream`]); widths are
/// measured on `signal`, which the peak indices refer to.
pub fn afib_from_peaks(signal: &[f64], fs: f64, peaks: &[usize]) -> Res<AfibScore> {
    check_fs(fs)?;
    let widths = measure_qrs_widths(signal, fs, peaks);
    let idx: Vec<u64> = peaks.iter().map(|p| *p as u64).collect();
    afib_from_beats(&idx, &widths, fs)
}

/// The AFib rules on beats with known widths: `peaks` are sample indices (any origin, e.g.
/// the absolute indices [`crate::QrsStream`] returns), `widths_ms` the parallel QRS widths.
/// For 10 s of beats this is what `is_afib` decides on a 10 s window.
pub fn afib_from_beats(peaks: &[u64], widths_ms: &[f64], fs: f64) -> Res<AfibScore> {
    check_fs(fs)?;
    if widths_ms.len() != peaks.len() {
        return Err(format!("{} peaks but {} widths", peaks.len(), widths_ms.len()));
    }
    let widths = widths_ms.to_vec();
    let rr: Vec<f64> = peaks.windows(2).map(|w| (w[1] as f64 - w[0] as f64) * (1000.0 / fs)).collect();
    let mut out = AfibScore { n_beats: peaks.len(), rr_ms: rr.clone(), widths_ms: widths.clone(), ..Default::default() };
    if rr.len() < 4 {
        out.reason = "insufficient beats (need ≥ 5 peaks)";
        return Ok(out);
    }
    if adaptive_veto(&widths) {
        out.vetoed = true;
        out.reason = "wide-QRS adaptive veto";
        return Ok(out);
    }
    let mut rr_clean = mask_wide_related_rr(&rr, &widths);
    if rr_clean.len() < 4 {
        rr_clean = rr.clone();
    }
    out.main_fire = main_rules_fire(&rr_clean);
    if out.main_fire {
        out.is_afib = true;
        out.reason = "main composite (RR-mask, OR-union) fired";
        return Ok(out);
    }
    out.safety_fire = short_window_safety_net(&rr, &widths);
    if out.safety_fire {
        out.is_afib = true;
        out.reason = "short-window L1 safety net fired";
        return Ok(out);
    }
    out.reason = "no rule fired";
    Ok(out)
}

/// `openecg.is_afib(signal, fs)` for a short (about 10 s) window.
pub fn is_afib(signal: &[f64], fs: f64) -> Res<bool> {
    Ok(afib_score(signal, fs)?.is_afib)
}
