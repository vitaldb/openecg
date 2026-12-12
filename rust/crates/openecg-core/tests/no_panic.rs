//! Broken inputs must never panic (the crate runs inside panic=abort servers).
use openecg_core::*;

fn lcg(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
}

fn synth(n: usize, fs: f64) -> Vec<f64> {
    (0..n).map(|i| {
        let t = i as f64 / fs;
        let ph = (t * 1.2).fract();
        (-((ph - 0.3) / 0.012).powi(2)).exp() + 0.1 * (2.0 * std::f64::consts::PI * 0.3 * t).sin()
    }).collect()
}

fn all_calls(x: &[f64], fs: f64) {
    let _ = detect_qrs(x, fs);
    let _ = detect_qrs_opt(x, fs);
    let peaks = detect_qrs(x, fs).unwrap_or_default();
    let _ = measure_qrs_widths(x, fs, &peaks);
    let _ = measure_qrs_widths(x, fs, &[0, x.len(), x.len() + 10_000, usize::MAX]);
    let _ = measure_qrs_widths_with(x, fs, &peaks, &WidthParams::default());
    let _ = is_afib(x, fs);
    let _ = afib_score(x, fs);
    let odd = QrsParams { smoothwindow_ms: 0.0, avgwindow_ms: -5.0, mindelay_ms: f64::NAN, minlenweight: f64::INFINITY, ..Default::default() };
    let _ = detect_qrs_with(x, fs, &odd);
    #[cfg(feature = "codec")]
    for m in [0.0, 1.0, 4.0, 5.0, f64::NAN] {
        let _ = codec::classify_beats(x, fs, &[0, x.len() / 2, x.len(), usize::MAX], m);
        let _ = codec::classify_beats(x, fs, &peaks, m);
    }
}

#[test]
fn no_panic_on_broken_inputs() {
    let fss = [500.0, 360.0, 250.0, 128.0, 1.0, 0.5, 0.0, -500.0, f64::NAN, f64::INFINITY, 1e5, 1e9, 3.7];
    let mut seed = 1u64;
    let mut cases: Vec<Vec<f64>> = vec![
        vec![], vec![0.0], vec![f64::NAN; 5000], vec![1.0; 5000], vec![0.0; 5000],
        vec![f64::INFINITY; 5000], vec![f64::NEG_INFINITY, f64::INFINITY, 0.0, 1.0, 2.0],
        vec![1e308, -1e308, 1e308, -1e308, 1e308, -1e308, 1e308, -1e308, 1e308],
        vec![f64::MIN_POSITIVE; 4000],
    ];
    for &n in &[1usize, 2, 3, 7, 8, 9, 30, 100, 374, 375, 376, 999, 5000] {
        cases.push((0..n).map(|_| lcg(&mut seed)).collect());
        let mut s = synth(n, 500.0);
        for (i, v) in s.iter_mut().enumerate() {
            if i % 97 == 0 { *v = f64::NAN; }
            if i % 1013 == 5 { *v = f64::INFINITY; }
        }
        cases.push(s);
    }
    let mut s = synth(5000, 500.0);
    for v in s.iter_mut().skip(1000).take(3000) { *v = f64::NAN; }
    cases.push(s);
    cases.push(synth(5000, 500.0));
    for x in &cases {
        for &fs in &fss {
            all_calls(x, fs);
        }
    }
}

#[test]
fn synthetic_sinus_is_detected() {
    let x = synth(5000, 500.0);
    let p = detect_qrs(&x, 500.0).unwrap_or_default();
    assert!((11..=13).contains(&p.len()), "{p:?}");
    assert_eq!(is_afib(&x, 500.0), Ok(false));
    assert!(detect_qrs(&x, f64::NAN).is_err());
}
