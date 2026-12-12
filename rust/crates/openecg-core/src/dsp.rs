//! Signal helpers used by the QRS and AFib code: ports of the `opendsp` functions openecg
//! calls (`butter`, `filtfilt`, `find_peaks`) and of the numpy primitives it relies on
//! (`gradient`, `convolve(mode='same')`, `percentile`, `median`, pairwise `sum`).
//!
//! The order of floating-point operations follows numpy/opendsp so that results agree with
//! the Python package to rounding error. Started from openvital-core's `dsp.rs`.

use std::f64::consts::PI;

pub type Res<T> = Result<T, String>;

/// Sampling rates outside this range are refused: below it no filter is defined, above it
/// the window lengths in samples would need absurd allocations.
pub const FS_MIN: f64 = 1.0;
pub const FS_MAX: f64 = 100_000.0;

pub fn check_fs(fs: f64) -> Res<()> {
    if fs.is_finite() && (FS_MIN..=FS_MAX).contains(&fs) {
        Ok(())
    } else {
        Err(format!("sampling rate must be in [{FS_MIN}, {FS_MAX}] Hz; got {fs}"))
    }
}

// ---------------------------------------------------------------- complex (no dependency)

#[derive(Clone, Copy, Debug, PartialEq)]
struct C {
    re: f64,
    im: f64,
}

impl C {
    const ONE: C = C { re: 1.0, im: 0.0 };
    const ZERO: C = C { re: 0.0, im: 0.0 };
    fn new(re: f64, im: f64) -> C {
        C { re, im }
    }
    fn real(re: f64) -> C {
        C { re, im: 0.0 }
    }
    /// exp(i·theta)
    fn cis(theta: f64) -> C {
        C::new(theta.cos(), theta.sin())
    }
    fn add(self, o: C) -> C {
        C::new(self.re + o.re, self.im + o.im)
    }
    fn sub(self, o: C) -> C {
        C::new(self.re - o.re, self.im - o.im)
    }
    fn mul(self, o: C) -> C {
        C::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
    fn neg(self) -> C {
        C::new(-self.re, -self.im)
    }
    /// (a+bi)/(c+di) by |c+di|², the same formula num-complex uses.
    fn div(self, o: C) -> C {
        let d = o.re * o.re + o.im * o.im;
        C::new((self.re * o.re + self.im * o.im) / d, (self.im * o.re - self.re * o.im) / d)
    }
}

/// np.poly: coefficients of the monic polynomial with the given roots.
fn poly(roots: &[C]) -> Vec<C> {
    let mut a = vec![C::ONE];
    for &r in roots {
        let mut next = vec![C::ZERO; a.len() + 1];
        for (i, &c) in a.iter().enumerate() {
            next[i] = next[i].add(c);
            next[i + 1] = next[i + 1].sub(c.mul(r));
        }
        a = next;
    }
    a
}

// ---------------------------------------------------------------- basics

/// Linear interpolation over NaN samples; ends take the nearest valid value (np.interp).
/// An all-NaN input is returned unchanged.
pub fn interp_nan(a: &[f64]) -> Vec<f64> {
    if !a.iter().any(|v| v.is_nan()) {
        return a.to_vec();
    }
    let valid: Vec<usize> = (0..a.len()).filter(|&i| !a[i].is_nan()).collect();
    let (Some(&first), Some(&last)) = (valid.first(), valid.last()) else {
        return a.to_vec();
    };
    let mut out = a.to_vec();
    for v in out.iter_mut().take(first) {
        *v = a[first];
    }
    for v in out.iter_mut().skip(last + 1) {
        *v = a[last];
    }
    for w in valid.windows(2) {
        let (i0, i1) = (w[0], w[1]);
        if i1 > i0 + 1 {
            let slope = (a[i1] - a[i0]) / (i1 - i0) as f64;
            for (k, v) in out.iter_mut().enumerate().take(i1).skip(i0 + 1) {
                *v = slope * (k - i0) as f64 + a[i0];
            }
        }
    }
    out
}

fn sorted(data: &[f64]) -> Vec<f64> {
    let mut s = data.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s
}

/// np.percentile (linear interpolation); NaN for an empty slice.
pub fn percentile(data: &[f64], q: f64) -> f64 {
    if data.is_empty() {
        return f64::NAN;
    }
    let s = sorted(data);
    let pos = q / 100.0 * (s.len() - 1) as f64;
    let lo = (pos.floor().max(0.0) as usize).min(s.len() - 1);
    let hi = (lo + 1).min(s.len() - 1);
    let g = pos - lo as f64;
    // numpy: lerp(a, b, t) = a + (b - a) * t, computed from the far end when t >= 0.5
    let d = s[hi] - s[lo];
    if g >= 0.5 {
        s[hi] - d * (1.0 - g)
    } else {
        s[lo] + d * g
    }
}

/// np.median; NaN for an empty slice.
pub fn median(data: &[f64]) -> f64 {
    if data.is_empty() {
        return f64::NAN;
    }
    // O(n) selection instead of a full sort; same value as np.median.
    let mut s = data.to_vec();
    let n = s.len();
    let (lo, hi, _) = s.select_nth_unstable_by(n / 2, |a, b| a.total_cmp(b));
    let _ = lo;
    let upper = *hi;
    if n % 2 == 1 {
        upper
    } else {
        let lower = s[..n / 2].iter().copied().fold(f64::NEG_INFINITY, |a, b| if b.total_cmp(&a).is_gt() { b } else { a });
        (lower + upper) / 2.0
    }
}

/// np.sum of a contiguous 1-D array: numpy's pairwise summation, same association order.
pub fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut r = 0.0;
        for v in a {
            r += v;
        }
        r
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i + 8 <= n {
            for (k, rk) in r.iter_mut().enumerate() {
                *rk += a[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_sum(&a[..n2]) + np_sum(&a[n2..])
    }
}

/// np.mean; NaN for an empty slice.
pub fn mean(data: &[f64]) -> f64 {
    np_sum(data) / data.len() as f64
}

/// Population standard deviation (np.std).
pub fn std(data: &[f64]) -> f64 {
    let m = mean(data);
    let sq: Vec<f64> = data.iter().map(|v| (v - m) * (v - m)).collect();
    (np_sum(&sq) / data.len() as f64).sqrt()
}

/// Index of the first maximum (np.argmax for NaN-free input); 0 for an empty slice.
pub fn argmax(x: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..x.len() {
        if x[i] > x[best] {
            best = i;
        }
    }
    best
}

/// Python's round(): half to even.
pub fn pyround(x: f64) -> f64 {
    x.round_ties_even()
}

/// `max(1, int(round(ms * fs / 1000)))`: a window length in samples.
pub fn ms_to_samples(ms: f64, fs: f64) -> usize {
    pyround(ms * fs / 1000.0).max(1.0) as usize
}

// ---------------------------------------------------------------- IIR (opendsp.iir)

/// Butterworth high-pass `butter(order, wn, btype='high')` in (b, a) form (low orders only).
pub fn butter_high(order: usize, wn: f64) -> Res<(Vec<f64>, Vec<f64>)> {
    if !(0.0 < wn && wn < 1.0) {
        return Err(format!("Wn must be in (0, 1); got {wn}"));
    }
    if order == 0 || order > 8 {
        return Err(format!("order must be in 1..=8; got {order}"));
    }
    let wo = 2.0 * (PI * wn / 2.0).tan();
    let n = order;
    let proto: Vec<C> = (1..=n).map(|k| C::cis(PI * (2 * k - 1 + n) as f64 / (2 * n) as f64)).collect();
    let k_hp = C::ONE.div(proto.iter().fold(C::ONE, |acc, p| acc.mul(p.neg()))).re;
    let p: Vec<C> = proto.iter().map(|p| C::real(wo).div(*p)).collect();
    let fs2 = C::real(2.0);
    let z_d = vec![C::ONE; n]; // (2 + 0) / (2 - 0)
    let p_d: Vec<C> = p.iter().map(|p| fs2.add(*p).div(fs2.sub(*p))).collect();
    let num = (0..n).fold(C::ONE, |acc, _| acc.mul(fs2));
    let den = p.iter().fold(C::ONE, |acc, p| acc.mul(fs2.sub(*p)));
    let k_d = k_hp * num.div(den).re;
    let b: Vec<f64> = poly(&z_d).iter().map(|c| k_d * c.re).collect();
    let a: Vec<f64> = poly(&p_d).iter().map(|c| c.re).collect();
    Ok((b, a))
}

/// Direct-form II transposed; returns (y, final state). `a[0]` is taken as 1.
pub fn lfilter(b: &[f64], a: &[f64], x: &[f64], zi: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut z = zi.to_vec();
    let m = z.len().min(b.len().saturating_sub(1)).min(a.len().saturating_sub(1));
    z.truncate(m);
    let b0 = b.first().copied().unwrap_or(0.0);
    let mut y = Vec::with_capacity(x.len());
    for &xi in x {
        let yi = b0 * xi + if m > 0 { z[0] } else { 0.0 };
        for k in 0..m.saturating_sub(1) {
            z[k] = b[k + 1] * xi - a[k + 1] * yi + z[k + 1];
        }
        if m > 0 {
            z[m - 1] = b[m] * xi - a[m] * yi;
        }
        y.push(yi);
    }
    (y, z)
}

/// Solve A x = b by Gaussian elimination with partial pivoting (small dense systems).
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Res<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let mut piv = c;
        for i in c + 1..n {
            if a[i][c].abs() > a[piv][c].abs() {
                piv = i;
            }
        }
        if a[piv][c] == 0.0 || a[piv][c].is_nan() {
            return Err("singular matrix".into());
        }
        a.swap(c, piv);
        b.swap(c, piv);
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            if f != 0.0 {
                for k in c..n {
                    a[r][k] -= f * a[c][k];
                }
                b[r] -= f * b[c];
            }
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let mut s = b[r];
        for k in r + 1..n {
            s -= a[r][k] * x[k];
        }
        x[r] = s / a[r][r];
    }
    Ok(x)
}

/// scipy `lfilter_zi(b, a)`: initial state for a step response at steady state.
pub fn lfilter_zi(b: &[f64], a: &[f64]) -> Res<Vec<f64>> {
    if a.is_empty() || b.len() != a.len() {
        return Err("lfilter_zi: b and a must have the same non-zero length".into());
    }
    let m = a.len() - 1;
    if m == 0 {
        return Ok(vec![]);
    }
    if m == 2 && a[0] == 1.0 {
        // Second order in closed form (gain k for a constant input). Where the numerator
        // sums to exactly 0 (high-pass) the response to a constant is exactly zero; a linear
        // solve would leave rounding noise there.
        let k = (b[0] + b[1] + b[2]) / (1.0 + a[1] + a[2]);
        return Ok(vec![b[1] + b[2] - (a[1] + a[2]) * k, b[2] - a[2] * k]);
    }
    let mut mat = vec![vec![0.0; m]; m];
    for i in 0..m {
        mat[i][i] += 1.0;
        mat[i][0] -= -a[i + 1];
        if i + 1 < m {
            mat[i][i + 1] -= 1.0;
        }
    }
    let rhs: Vec<f64> = (0..m).map(|i| b[i + 1] - a[i + 1] * b[0]).collect();
    solve(mat, rhs)
}

/// opendsp `filtfilt(b, a, x)` with the default odd padding of 3·max(len(a), len(b)).
pub fn filtfilt(b: &[f64], a: &[f64], x: &[f64]) -> Res<Vec<f64>> {
    filtfilt_pad(b, a, x, 3 * a.len().max(b.len()))
}

/// opendsp `filtfilt(b, a, x, padlen=...)` (odd extension, steady-state initial conditions).
pub fn filtfilt_pad(b: &[f64], a: &[f64], x: &[f64], padlen: usize) -> Res<Vec<f64>> {
    let n = x.len();
    if n == 0 {
        return Err("filtfilt: empty input".into());
    }
    let padlen = padlen.min(n - 1);
    let mut ext = Vec::with_capacity(n + 2 * padlen);
    for i in (1..=padlen).rev() {
        ext.push(2.0 * x[0] - x[i]);
    }
    ext.extend_from_slice(x);
    for i in 1..=padlen {
        ext.push(2.0 * x[n - 1] - x[n - 1 - i]);
    }
    let zi = lfilter_zi(b, a)?;
    let z0: Vec<f64> = zi.iter().map(|v| v * ext[0]).collect();
    let (mut y, _) = lfilter(b, a, &ext, &z0);
    y.reverse();
    let z1: Vec<f64> = zi.iter().map(|v| v * y[0]).collect();
    let (mut y2, _) = lfilter(b, a, &y, &z1);
    y2.reverse();
    Ok(y2[padlen..padlen + n].to_vec())
}

// ---------------------------------------------------------------- numpy

/// np.gradient of a 1-D array with unit spacing.
pub fn gradient(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n < 2 {
        return vec![0.0; n];
    }
    let mut g = Vec::with_capacity(n);
    g.push(x[1] - x[0]);
    for i in 1..n - 1 {
        g.push((x[i + 1] - x[i - 1]) / 2.0);
    }
    g.push(x[n - 1] - x[n - 2]);
    g
}

/// np.convolve(a, v, mode='same'): length max(len(a), len(v)).
pub fn convolve_same(a: &[f64], v: &[f64]) -> Vec<f64> {
    let (a, v) = if v.len() > a.len() { (v, a) } else { (a, v) };
    let (n1, n) = (a.len(), v.len());
    if n == 0 {
        return vec![];
    }
    let off = (n - 1) / 2;
    (0..n1)
        .map(|i| {
            let t = i + off; // index into the full convolution
            let jlo = (t + 1).saturating_sub(n1);
            let jhi = t.min(n - 1);
            // Ascending signal index (descending kernel index): numpy's order for short
            // kernels, so the 8 ms width smoothing is bit-exact. Long kernels go through
            // BLAS ddot in numpy, whose unrolled order differs in the last bit.
            let mut s = 0.0;
            for j in (jlo..=jhi).rev() {
                s += a[t - j] * v[j];
            }
            s
        })
        .collect()
}

/// Centered boxcar smoothing, `np.convolve(x, ones(k) / k, 'same')` (bit-exact with numpy).
pub fn boxcar_smooth(x: &[f64], k: usize) -> Vec<f64> {
    if k <= 1 {
        return x.to_vec();
    }
    convolve_same(x, &vec![1.0 / k as f64; k])
}

/// [`boxcar_smooth`] in O(n) with a compensated (Neumaier) running sum instead of the O(n·k)
/// convolution. Same window and edge handling; values differ from numpy in the last bits,
/// so a threshold comparison can flip where a sample sits exactly on the threshold.
pub fn boxcar_smooth_fast(x: &[f64], k: usize) -> Vec<f64> {
    let n = x.len();
    if k <= 1 || k > n {
        return boxcar_smooth(x, k); // the kernel-longer-than-signal case keeps numpy's shape
    }
    let off = (k - 1) / 2;
    let inv = 1.0 / k as f64;
    // output i covers x[i + off + 1 - k ..= i + off], clipped to [0, n)
    let (mut sum, mut comp) = (0.0f64, 0.0f64);
    let add = |sum: &mut f64, comp: &mut f64, v: f64| {
        let t = *sum + v;
        if sum.abs() >= v.abs() {
            *comp += (*sum - t) + v;
        } else {
            *comp += (v - t) + *sum;
        }
        *sum = t;
    };
    for &v in x.iter().take(off.min(n)) {
        add(&mut sum, &mut comp, v);
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let hi = i + off;
        if hi < n {
            add(&mut sum, &mut comp, x[hi]);
        }
        if hi >= k {
            add(&mut sum, &mut comp, -x[hi - k]);
        }
        out.push((sum + comp) * inv);
    }
    out
}

/// opendsp `find_peaks(x, prominence=(None, None))`: (local maxima, prominences).
/// A plateau counts once, at its left edge (opendsp's convention).
pub fn find_peaks_prom(x: &[f64]) -> (Vec<usize>, Vec<f64>) {
    let n = x.len();
    let mut peaks = vec![];
    if n >= 3 {
        let mut i = 1;
        while i < n - 1 {
            if x[i] > x[i - 1] {
                let mut j = i;
                while j < n - 1 && x[j] == x[j + 1] {
                    j += 1;
                }
                if j < n - 1 && x[j] > x[j + 1] {
                    peaks.push(i);
                }
                i = j + 1;
            } else {
                i += 1;
            }
        }
    }
    let proms = peaks
        .iter()
        .map(|&p| {
            let h = x[p];
            let (mut i, mut lmin) = (p, h);
            while i > 0 {
                i -= 1;
                if x[i] > h {
                    break;
                }
                if x[i] < lmin {
                    lmin = x[i];
                }
            }
            let (mut i, mut rmin) = (p, h);
            while i < n - 1 {
                i += 1;
                if x[i] > h {
                    break;
                }
                if x[i] < rmin {
                    rmin = x[i];
                }
            }
            h - lmin.max(rmin)
        })
        .collect();
    (peaks, proms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn butter_high_matches_scipy() {
        // scipy.signal.butter(2, 0.5 / 250, 'high')
        let (b, a) = butter_high(2, 0.002).unwrap_or_default();
        let bs = [0.99556697, -1.99113394, 0.99556697];
        let as_ = [1.0, -1.99111429, 0.99115360];
        for i in 0..3 {
            assert!((b[i] - bs[i]).abs() < 1e-7 && (a[i] - as_[i]).abs() < 1e-7, "{b:?} {a:?}");
        }
    }

    #[test]
    fn fast_boxcar_matches() {
        let x: Vec<f64> = (0..3000).map(|i| ((i * 7919) % 1000) as f64 / 37.0).collect();
        for k in [2, 3, 4, 50, 375, 2999, 3000] {
            let (a, b) = (boxcar_smooth(&x, k), boxcar_smooth_fast(&x, k));
            assert_eq!(a.len(), b.len());
            let e = a.iter().zip(&b).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
            assert!(e < 1e-12, "k={k} err={e}");
        }
    }

    #[test]
    fn percentile_and_median() {
        assert_eq!(median(&[3.0, 1.0, 2.0, 4.0]), 2.5);
        assert_eq!(percentile(&[1.0, 2.0, 3.0, 4.0, 5.0], 25.0), 2.0);
        assert!(median(&[]).is_nan());
    }
}
