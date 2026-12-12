//! Stage timings on a synthetic 10 s window at 500 Hz: cargo run --release --example bench
use openecg_core::dsp::*;
use openecg_core::*;
use std::time::Instant;

fn synth(n: usize, fs: f64) -> Vec<f64> {
    let mut s = 1u64;
    (0..n).map(|i| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let noise = ((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
        let t = i as f64 / fs;
        let ph = (t * 1.2).fract();
        (-((ph - 0.3) / 0.012).powi(2)).exp() + 0.1 * (2.0 * std::f64::consts::PI * 0.3 * t).sin() + 0.02 * noise
    }).collect()
}

fn time<T>(label: &str, reps: usize, mut f: impl FnMut() -> T) {
    let t0 = Instant::now();
    for _ in 0..reps { std::hint::black_box(f()); }
    println!("{label:<28} {:>9.1} us", t0.elapsed().as_secs_f64() * 1e6 / reps as f64);
}

fn main() {
    let fs = 500.0;
    let x = synth(5000, fs);
    let reps = 2000;
    let (b, a) = butter_high(2, 0.5 / (0.5 * fs)).unwrap_or_default();
    let hp = filtfilt_pad(&b, &a, &x, 9).unwrap_or_default();
    let g: Vec<f64> = gradient(&hp).iter().map(|v| v.abs()).collect();
    let sm = boxcar_smooth(&g, 50);
    time("highpass filtfilt", reps, || filtfilt_pad(&b, &a, &x, 9));
    time("boxcar k=50 (100 ms)", reps, || boxcar_smooth(&g, 50));
    time("boxcar k=375 (750 ms)", reps, || boxcar_smooth(&sm, 375));
    time("boxcar_fast k=375", reps, || boxcar_smooth_fast(&sm, 375));
    time("detect_qrs total", reps, || detect_qrs(&x, fs));
    let fp = QrsParams { fast: true, ..Default::default() };
    time("detect_qrs fast", reps, || detect_qrs_with(&x, fs, &fp));
    let pk = detect_qrs(&x, fs).unwrap_or_default();
    time("measure_qrs_widths", reps, || measure_qrs_widths(&x, fs, &pk));
    time("is_afib total", reps, || is_afib(&x, fs));
    println!("peaks: {}", pk.len());
}
