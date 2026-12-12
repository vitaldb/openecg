//! codec_v7 inference: the layered ECG codec's network (frame / beat / rhythm heads at
//! sample resolution, 500 Hz, single lead). Feature `codec`. The shipped network runs its
//! token-level convolutions and linear layers in int8 and the rest in float32; feature
//! `codec-f32` adds the original float32 network (`Codec::v7_f32`).
//!
//! Network: rank normalisation → strided conv tokenizer (10 samples per token) + sinusoidal
//! position → 4 residual conv blocks (k = 7, GELU, LayerNorm) → 4 pre-norm transformer
//! layers (4 heads, d = 128, FF 256, GELU) → nearest upsample to samples → residual conv
//! refine (k = 5, GELU, k = 5) → linear heads. 1.2 M parameters, embedded in the binary.
//!
//! [`Codec::qrs_prob`] runs the token-level network once and the sample-level refine only
//! around the requested samples, which is how the stream uses it.

use crate::dsp::{interp_nan, Res};
use std::sync::OnceLock;

/// Sampling rate the network was trained at.
pub const CODEC_FS: f64 = 500.0;
/// Longest window, in samples at [`CODEC_FS`] (512 tokens).
pub const MAX_SAMPLES: usize = 5120;
/// Frame classes: other, P, QRS, T.
pub const FRAME_QRS: usize = 2;
/// Beat classes: none, sinus, PVC, paced, fusion, unknown.
pub const BEAT_NONE: usize = 0;
pub const BEAT_SINUS: usize = 1;
pub const BEAT_PVC: usize = 2;
pub const BEAT_PACED: usize = 3;
pub const BEAT_FUSION: usize = 4;
pub const BEAT_UNKNOWN: usize = 5;
/// Rhythm classes: sinus, AVB, paced, AF, BBB, ventricular.
pub const RHYTHM_SINUS: usize = 0;
pub const RHYTHM_AVB: usize = 1;
pub const RHYTHM_PACED: usize = 2;
pub const RHYTHM_AF: usize = 3;
pub const RHYTHM_BBB: usize = 4;
pub const RHYTHM_VENTRICULAR: usize = 5;

const D: usize = 128;
const HEADS: usize = 4;
const DH: usize = D / HEADS;
const FF: usize = 256;
const PS: usize = 10;
const TOK_K: usize = 20;
const TOK_PAD: usize = 5;
const N_FRAME: usize = 4;
/// Number of beat classes.
pub const N_BEAT: usize = 6;
/// Number of rhythm classes.
pub const N_RHYTHM: usize = 6;

/// The shipped network: int8 weights for the token-level convolutions and the transformer's
/// linear layers, float32 for the rest (`weights/codec_v7_int8.oecq`, 2 MB).
static V7_INT8_BYTES: &[u8] = include_bytes!("../weights/codec_v7_int8.oecq");
static V7: OnceLock<Result<Codec, String>> = OnceLock::new();
/// The original float32 weights, as exported from PyTorch (feature `codec-f32`, development
/// and parity tests only; not part of the published crate).
#[cfg(feature = "codec-f32")]
static V7_F32_BYTES: &[u8] = include_bytes!("../weights/codec_v7.oecw");
#[cfg(feature = "codec-f32")]
static V7_F32: OnceLock<Result<Codec, String>> = OnceLock::new();

/// A linear map stored transposed (in × out) so that the inner loop runs over outputs.
struct Lin {
    wt: Vec<f32>,
    b: Vec<f32>,
    nin: usize,
    nout: usize,
    q: Option<QW>,
}

impl Lin {
    /// y = x·W + b for `x` of shape (rows, nin).
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let rows = x.len() / self.nin;
        let mut y = Vec::with_capacity(rows * self.nout);
        for _ in 0..rows {
            y.extend_from_slice(&self.b);
        }
        match &self.q {
            None => gemm_acc(x, self.nin, &self.wt, self.nout, &mut y),
            Some(q) => {
                let (xq, sa) = quant_act(x, self.nin);
                let mut yi = vec![0i32; rows * self.nout];
                igemm_acc(&xq, self.nin, &q.taps[0], self.nout, &mut yi);
                q.dequant_add(&yi, &sa, &mut y);
            }
        }
        y
    }
}

/// A same-padded 1-D convolution over token-major rows: one (in × out) matrix per tap.
struct Conv {
    taps: Vec<Vec<f32>>,
    b: Vec<f32>,
    pad: usize,
    q: Option<QW>,
}

// ---------------------------------------------------------------------------------------------
// int8 (dynamic quantisation, like onnxruntime's): weights per output channel, activations per
// tensor, both symmetric to ±127; products summed exactly in i32, then scaled back to f32.

/// Quantised weights of one or more (in × out) matrices sharing per-output scales. Stored as
/// i16 pairs interleaved along the input: element (i, o) at ((i/2)·out + o)·2 + i%2, so that one
/// `madd` multiplies two inputs by eight outputs.
struct QW {
    taps: Vec<Vec<i16>>,
    scale: Vec<f32>,
}

impl QW {
    fn new(mats: &[&[f32]], nin: usize, nout: usize) -> QW {
        let mut scale = vec![0.0f32; nout];
        for m in mats {
            for i in 0..nin {
                for o in 0..nout {
                    scale[o] = scale[o].max(m[i * nout + o].abs());
                }
            }
        }
        for v in &mut scale {
            *v = if *v > 0.0 { *v / 127.0 } else { 1.0 };
        }
        let kp = nin.div_ceil(2);
        let taps = mats
            .iter()
            .map(|m| {
                let mut q = vec![0i16; kp * nout * 2];
                for i in 0..nin {
                    for o in 0..nout {
                        q[((i / 2) * nout + o) * 2 + i % 2] = (m[i * nout + o] / scale[o]).round().clamp(-127.0, 127.0) as i16;
                    }
                }
                q
            })
            .collect();
        QW { taps, scale }
    }

    /// y += yi · (row scale · channel scale); `sa` has one scale per row of `yi`.
    fn dequant_add(&self, yi: &[i32], sa: &[f32], y: &mut [f32]) {
        let n = self.scale.len();
        for ((yr, ir), &a) in y.chunks_exact_mut(n).zip(yi.chunks_exact(n)).zip(sa) {
            for ((v, &i), s) in yr.iter_mut().zip(ir).zip(&self.scale) {
                *v += i as f32 * (a * s);
            }
        }
    }
}

/// Symmetric int8 of each row (token) of `x` (rows of `width`), as i16, with one scale per row.
fn quant_act(x: &[f32], width: usize) -> (Vec<i16>, Vec<f32>) {
    let mut q = Vec::with_capacity(x.len());
    let mut sc = Vec::with_capacity(x.len() / width.max(1));
    for row in x.chunks_exact(width.max(1)) {
        let m = row.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let s = if m > 0.0 && m.is_finite() { m / 127.0 } else { 1.0 };
        let inv = 1.0 / s;
        q.extend(row.iter().map(|v| (v * inv).round().clamp(-127.0, 127.0) as i16));
        sc.push(s);
    }
    (q, sc)
}

/// y (rows × nout) += x (rows × nin) · W for interleaved int weights (see [`QW`]); `nin` even.
fn igemm_acc(x: &[i16], nin: usize, w: &[i16], nout: usize, y: &mut [i32]) {
    if nin == 0 || nout == 0 || nin % 2 != 0 {
        return;
    }
    let rows = (y.len() / nout).min(x.len() / nin);
    if x.len() < rows * nin || w.len() < nin * nout || y.len() < rows * nout {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if fma_available() {
            // SAFETY: AVX2 present (checked); all pointer reads stay within the lengths
            // checked above (row indices < rows, pair index < nin/2, columns < nout).
            unsafe { igemm_avx2(x, nin, w, nout, y, rows) };
            return;
        }
    }
    igemm_cols(x, nin, w, nout, y, rows, 0);
}

/// Portable kernel for columns [from, nout).
fn igemm_cols(x: &[i16], nin: usize, w: &[i16], nout: usize, y: &mut [i32], rows: usize, from: usize) {
    for r in 0..rows {
        let xr = &x[r * nin..(r + 1) * nin];
        let yr = &mut y[r * nout..(r + 1) * nout];
        for p in 0..nin / 2 {
            let (a0, a1) = (xr[2 * p] as i32, xr[2 * p + 1] as i32);
            let wp = &w[p * nout * 2..(p + 1) * nout * 2];
            for o in from..nout {
                yr[o] += a0 * wp[2 * o] as i32 + a1 * wp[2 * o + 1] as i32;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn igemm_avx2(x: &[i16], nin: usize, w: &[i16], nout: usize, y: &mut [i32], rows: usize) {
    use std::arch::x86_64::*;
    let kp = nin / 2;
    let full = nout / 16 * 16;
    let (xp, wp, yp) = (x.as_ptr(), w.as_ptr(), y.as_mut_ptr());
    let mut r = 0;
    while r < rows {
        let nr = 4.min(rows - r);
        // rows past the end repeat the last row and are not stored
        let ri = [r, r + 1.min(nr - 1), r + 2.min(nr - 1), r + 3.min(nr - 1)];
        let mut o = 0;
        while o < full {
            let mut acc = [_mm256_setzero_si256(); 8];
            for p in 0..kp {
                let wq = wp.add((p * nout + o) * 2);
                let w0 = _mm256_loadu_si256(wq as *const __m256i);
                let w1 = _mm256_loadu_si256(wq.add(16) as *const __m256i);
                for (j, &row) in ri.iter().enumerate() {
                    let a = _mm256_set1_epi32((xp.add(row * nin + 2 * p) as *const i32).read_unaligned());
                    acc[2 * j] = _mm256_add_epi32(acc[2 * j], _mm256_madd_epi16(a, w0));
                    acc[2 * j + 1] = _mm256_add_epi32(acc[2 * j + 1], _mm256_madd_epi16(a, w1));
                }
            }
            for j in 0..nr {
                for h in 0..2 {
                    let dst = yp.add((r + j) * nout + o + 8 * h) as *mut __m256i;
                    _mm256_storeu_si256(dst, _mm256_add_epi32(_mm256_loadu_si256(dst), acc[2 * j + h]));
                }
            }
            o += 16;
        }
        r += 4;
    }
    if full < nout {
        igemm_cols(x, nin, w, nout, y, rows, full);
    }
}

struct Norm {
    w: Vec<f32>,
    b: Vec<f32>,
}

struct Layer {
    n1: Norm,
    qkv: Lin,
    out: Lin,
    n2: Norm,
    l1: Lin,
    l2: Lin,
}

/// The codec_v7 network.
pub struct Codec {
    tok_w: Vec<f32>, // TOK_K × D (tap-major)
    tok_b: Vec<f32>,
    pos: Vec<f32>, // 512 × D
    lower: Vec<(Conv, Norm)>,
    layers: Vec<Layer>,
    refine1: Conv,
    refine2: Conv,
    frame: Lin,
    beat: Lin,
    rhythm: Lin,
}

/// Per-sample logits of the three heads, row-major (n × classes).
pub struct Logits {
    pub n: usize,
    pub frame: Vec<f32>,
    pub beat: Vec<f32>,
    pub rhythm: Vec<f32>,
}

impl Logits {
    fn argmax(v: &[f32], k: usize) -> Vec<u8> {
        v.chunks_exact(k).map(|r| crate::dsp::argmax(&r.iter().map(|&x| x as f64).collect::<Vec<_>>()) as u8).collect()
    }
    /// Frame label per sample: 0 other, 1 P, 2 QRS, 3 T.
    pub fn frame_labels(&self) -> Vec<u8> {
        Self::argmax(&self.frame, N_FRAME)
    }
    /// Beat label per sample: none, sinus, PVC, paced, fusion, unknown.
    pub fn beat_labels(&self) -> Vec<u8> {
        Self::argmax(&self.beat, N_BEAT)
    }
    /// Rhythm label per sample: sinus, AVB, paced, AF, BBB, ventricular.
    pub fn rhythm_labels(&self) -> Vec<u8> {
        Self::argmax(&self.rhythm, N_RHYTHM)
    }
}

// ---------------------------------------------------------------------------------------------
// kernels

/// y (rows × nout) += x (rows × nin) · wt (nin × nout).
///
/// Tiles of 4 rows × 16 outputs are accumulated in registers over the whole inner dimension,
/// so each weight is loaded once per 4 rows and `y` once per tile. On x86-64 with AVX2 and FMA
/// (checked at run time) the same kernel is compiled for those instructions; results then
/// differ from the portable build in the last bits (fused multiply-add rounds once).
fn gemm_acc(x: &[f32], nin: usize, wt: &[f32], nout: usize, y: &mut [f32]) {
    if nin == 0 || nout == 0 {
        return;
    }
    let rows = (y.len() / nout).min(x.len() / nin);
    if x.len() < rows * nin || wt.len() < nin * nout || y.len() < rows * nout {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if fma_available() {
            // SAFETY: the CPU supports AVX2 and FMA (checked above); the kernel only indexes
            // within the bounds checked at the top of this function.
            unsafe { gemm_fma(x, nin, wt, nout, y, rows) };
            return;
        }
    }
    gemm_portable(x, nin, wt, nout, y, rows);
}

#[cfg(target_arch = "x86_64")]
fn fma_available() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma"))
}

macro_rules! gemm_body {
    ($x:ident, $nin:ident, $wt:ident, $nout:ident, $y:ident, $rows:ident, $madd:expr) => {{
        const R: usize = 4;
        const C: usize = 16;
        let madd = $madd;
        let full_c = $nout / C * C;
        let mut r = 0;
        while r < $rows {
            let nr = R.min($rows - r);
            let mut o = 0;
            while o < full_c {
                let mut acc = [[0.0f32; C]; R];
                for i in 0..$nin {
                    let w = &$wt[i * $nout + o..i * $nout + o + C];
                    for rr in 0..R {
                        let a = if rr < nr { $x[(r + rr) * $nin + i] } else { 0.0 };
                        for c in 0..C {
                            acc[rr][c] = madd(a, w[c], acc[rr][c]);
                        }
                    }
                }
                for rr in 0..nr {
                    let yr = &mut $y[(r + rr) * $nout + o..(r + rr) * $nout + o + C];
                    for c in 0..C {
                        yr[c] += acc[rr][c];
                    }
                }
                o += C;
            }
            if full_c < $nout {
                for rr in 0..nr {
                    for i in 0..$nin {
                        let a = $x[(r + rr) * $nin + i];
                        for c in full_c..$nout {
                            $y[(r + rr) * $nout + c] = madd(a, $wt[i * $nout + c], $y[(r + rr) * $nout + c]);
                        }
                    }
                }
            }
            r += R;
        }
    }};
}

fn gemm_portable(x: &[f32], nin: usize, wt: &[f32], nout: usize, y: &mut [f32], rows: usize) {
    gemm_body!(x, nin, wt, nout, y, rows, |a: f32, b: f32, c: f32| a * b + c)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_fma(x: &[f32], nin: usize, wt: &[f32], nout: usize, y: &mut [f32], rows: usize) {
    gemm_body!(x, nin, wt, nout, y, rows, |a: f32, b: f32, c: f32| a.mul_add(b, c))
}

/// e^x in float32, within 2 ulp: range reduction by ln 2 and a degree-6 polynomial. Written
/// without branches or calls so that loops over it vectorise (the softmax runs a million of
/// these per layer).
#[inline(always)]
fn exp32(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    #[allow(clippy::excessive_precision)]
    const LN2_HI: f32 = 0.693_145_751_953_125; // exact in f32 (low mantissa bits zero)
    const LN2_LO: f32 = 1.428_606_8e-6; // ln 2 - LN2_HI
    const MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23: adding it rounds to an integer
    let x = x.clamp(-87.0, 88.0);
    let k = (x * LOG2E + MAGIC) - MAGIC;
    let r = x - k * LN2_HI - k * LN2_LO;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    p * f32::from_bits(((k as i32 + 127) as u32) << 23)
}

/// Run an element-wise kernel compiled for AVX2/FMA when the CPU has them.
macro_rules! dispatch {
    ($name:ident, $fast:ident, $body:ident, ($($a:ident: $t:ty),*)) => {
        fn $name($($a: $t),*) {
            #[cfg(target_arch = "x86_64")]
            {
                if fma_available() {
                    // SAFETY: AVX2 and FMA are present (checked at run time).
                    unsafe { $fast($($a),*) };
                    return;
                }
            }
            $body($($a),*)
        }
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn $fast($($a: $t),*) {
            $body($($a),*)
        }
    };
}

dispatch!(gelu, gelu_fma, gelu_body, (v: &mut [f32]));
dispatch!(softmax_rows, softmax_fma, softmax_body, (s: &mut [f32], n: usize));

#[inline(always)]
fn softmax_body(s: &mut [f32], n: usize) {
    for row in s.chunks_exact_mut(n) {
        let m = lanes(row, f32::NEG_INFINITY, |a, b| if b > a { b } else { a });
        for x in row.iter_mut() {
            *x = exp32(*x - m);
        }
        let inv = 1.0 / lanes(row, 0.0, |a, b| a + b);
        for x in row.iter_mut() {
            *x *= inv;
        }
    }
}

/// Exact (erf) GELU, as torch's default: 0.5·x·erfc(−x/√2), with erfc from Numerical
/// Recipes (fractional error below 1.2e-7) on [`exp32`].
#[inline(always)]
#[allow(clippy::excessive_precision)] // published coefficients, kept verbatim
fn gelu_body(v: &mut [f32]) {
    for x in v.iter_mut() {
        let u = -*x * std::f32::consts::FRAC_1_SQRT_2;
        let z = u.abs();
        let t = 1.0 / (1.0 + 0.5 * z);
        let poly = -1.265_512_2
            + t * (1.000_023_7
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07 + t * (-1.135_203_9 + t * (1.488_515_9 + t * (-0.822_152_2 + t * 0.170_872_77))))))));
        let r = t * exp32(-z * z + poly);
        let erfc = if u >= 0.0 { r } else { 2.0 - r };
        *x *= 0.5 * erfc;
    }
}

fn layer_norm(x: &mut [f32], n: &Norm) {
    for row in x.chunks_exact_mut(D) {
        let mean = row.iter().sum::<f32>() / D as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / D as f32;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for ((v, w), b) in row.iter_mut().zip(&n.w).zip(&n.b) {
            *v = (*v - mean) * inv * w + b;
        }
    }
}

impl Conv {
    /// Output rows [c, e) of a same-padded convolution of a signal of `total` rows of which
    /// rows [a, a + x.len()/D) are given in `x`; rows outside [0, total) are zero. The given
    /// rows must cover [c - pad, e + pad) ∩ [0, total).
    fn range(&self, x: &[f32], a: usize, total: usize, c: usize, e: usize) -> Vec<f32> {
        let mut y = Vec::with_capacity((e - c) * D);
        for _ in c..e {
            y.extend_from_slice(&self.b);
        }
        let b_end = a + x.len() / D;
        let span = |k: usize| -> Option<(usize, usize, usize)> {
            // output t reads input t + k - pad
            let lo = c.max((self.pad).saturating_sub(k)).max((a + self.pad).saturating_sub(k));
            let hi = e.min((total + self.pad).saturating_sub(k)).min((b_end + self.pad).saturating_sub(k));
            (lo < hi).then(|| (lo, hi, lo + k - self.pad - a))
        };
        match &self.q {
            None => {
                for (k, w) in self.taps.iter().enumerate() {
                    if let Some((lo, hi, src)) = span(k) {
                        gemm_acc(&x[src * D..(src + hi - lo) * D], D, w, D, &mut y[(lo - c) * D..(hi - c) * D]);
                    }
                }
            }
            Some(q) => {
                // each tap reads differently scaled rows: sum it in i32, then scale it back
                let (xq, sa) = quant_act(x, D);
                let mut yi = vec![0i32; (e - c) * D];
                for (k, w) in q.taps.iter().enumerate() {
                    if let Some((lo, hi, src)) = span(k) {
                        let part = &mut yi[..(hi - lo) * D];
                        part.fill(0);
                        igemm_acc(&xq[src * D..(src + hi - lo) * D], D, w, D, part);
                        q.dequant_add(part, &sa[src..src + hi - lo], &mut y[(lo - c) * D..(hi - c) * D]);
                    }
                }
            }
        }
        y
    }
}

// ---------------------------------------------------------------------------------------------
// weights

struct Reader<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Res<&'a [u8]> {
        let s = self.b.get(self.i..self.i + n).ok_or("codec weights: truncated")?;
        self.i += n;
        Ok(s)
    }
    fn u32(&mut self) -> Res<u32> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
}

type Tensors = std::collections::HashMap<String, (Vec<usize>, Vec<f32>)>;

fn parse(bytes: &[u8]) -> Res<Tensors> {
    let mut r = Reader { b: bytes, i: 0 };
    if r.take(4)? != b"OECW" || r.u32()? != 1 {
        return Err("codec weights: not an OECW v1 file".into());
    }
    let n = r.u32()? as usize;
    let mut m = std::collections::HashMap::new();
    for _ in 0..n {
        let l = r.take(2)?;
        let name = String::from_utf8_lossy(r.take(u16::from_le_bytes([l[0], l[1]]) as usize)?).into_owned();
        let nd = r.take(1)?[0] as usize;
        let mut dims = Vec::with_capacity(nd);
        for _ in 0..nd {
            dims.push(r.u32()? as usize);
        }
        let cnt: usize = dims.iter().product();
        let data = r.take(cnt * 4)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        m.insert(name, (dims, data));
    }
    Ok(m)
}

impl Codec {
    /// The embedded codec_v7 (int8 convolutions and linear layers), parsed once per process.
    pub fn v7() -> Res<&'static Codec> {
        V7.get_or_init(|| Codec::from_int8_bytes(V7_INT8_BYTES)).as_ref().map_err(|e| e.clone())
    }

    /// The original float32 codec_v7 (feature `codec-f32`), parsed once per process.
    #[cfg(feature = "codec-f32")]
    pub fn v7_f32() -> Res<&'static Codec> {
        V7_F32.get_or_init(|| Codec::from_bytes(V7_F32_BYTES)).as_ref().map_err(|e| e.clone())
    }

    /// Switch the token-level convolutions and the transformer's linear layers to int8
    /// (how `weights/codec_v7_int8.oecq` is made from the float32 weights).
    pub fn quantize(&mut self) {
        let qc = |c: &mut Conv| {
            let m: Vec<&[f32]> = c.taps.iter().map(|t| t.as_slice()).collect();
            c.q = Some(QW::new(&m, D, D));
        };
        let ql = |l: &mut Lin| l.q = Some(QW::new(&[&l.wt], l.nin, l.nout));
        for (c, _) in &mut self.lower {
            qc(c);
        }
        // the sample-level refine stays float32: the stream runs it on a few dozen samples only
        for l in &mut self.layers {
            ql(&mut l.qkv);
            ql(&mut l.out);
            ql(&mut l.l1);
            ql(&mut l.l2);
        }
    }

    /// The int8 network as an OECQ file: arrays in a fixed order (see [`Codec::from_int8_bytes`]),
    /// each `u8 kind` (0 f32, 1 i8) `u32 len` data. Needs [`Codec::quantize`] first.
    pub fn to_int8_bytes(&self) -> Res<Vec<u8>> {
        let mut o = b"OECQ".to_vec();
        o.extend(1u32.to_le_bytes());
        let f = |o: &mut Vec<u8>, v: &[f32]| {
            o.push(0);
            o.extend((v.len() as u32).to_le_bytes());
            for x in v {
                o.extend(x.to_le_bytes());
            }
        };
        let q = |o: &mut Vec<u8>, w: &Option<QW>| -> Res<()> {
            let w = w.as_ref().ok_or("codec: quantize() before to_int8_bytes()")?;
            o.extend((w.taps.len() as u32).to_le_bytes());
            for t in &w.taps {
                o.push(1);
                o.extend((t.len() as u32).to_le_bytes());
                o.extend(t.iter().map(|&v| v as i8 as u8));
            }
            f(o, &w.scale);
            Ok(())
        };
        f(&mut o, &self.tok_w);
        f(&mut o, &self.tok_b);
        f(&mut o, &self.pos);
        for (c, n) in &self.lower {
            q(&mut o, &c.q)?;
            f(&mut o, &c.b);
            f(&mut o, &n.w);
            f(&mut o, &n.b);
        }
        for l in &self.layers {
            f(&mut o, &l.n1.w);
            f(&mut o, &l.n1.b);
            for lin in [&l.qkv, &l.out] {
                q(&mut o, &lin.q)?;
                f(&mut o, &lin.b);
            }
            f(&mut o, &l.n2.w);
            f(&mut o, &l.n2.b);
            for lin in [&l.l1, &l.l2] {
                q(&mut o, &lin.q)?;
                f(&mut o, &lin.b);
            }
        }
        for c in [&self.refine1, &self.refine2] {
            o.extend((c.taps.len() as u32).to_le_bytes());
            for t in &c.taps {
                f(&mut o, t);
            }
            f(&mut o, &c.b);
        }
        for h in [&self.frame, &self.beat, &self.rhythm] {
            f(&mut o, &h.wt);
            f(&mut o, &h.b);
        }
        Ok(o)
    }

    /// A network from an OECQ file written by [`Codec::to_int8_bytes`].
    pub fn from_int8_bytes(bytes: &[u8]) -> Res<Codec> {
        let mut r = Reader { b: bytes, i: 0 };
        if r.take(4)? != b"OECQ" || r.u32()? != 1 {
            return Err("codec weights: not an OECQ v1 file".into());
        }
        fn arr<'a>(r: &mut Reader<'a>, kind: u8, len: usize) -> Res<&'a [u8]> {
            let k = r.take(1)?[0];
            let n = r.u32()? as usize;
            if k != kind || n != len {
                return Err(format!("codec weights: expected kind {kind} × {len}, found kind {k} × {n}"));
            }
            r.take(n * if kind == 0 { 4 } else { 1 })
        }
        let f = |r: &mut Reader, len: usize| -> Res<Vec<f32>> {
            Ok(arr(r, 0, len)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let q = |r: &mut Reader, ntaps: usize, nin: usize, nout: usize| -> Res<QW> {
            if r.u32()? as usize != ntaps {
                return Err("codec weights: tap count".into());
            }
            let mut taps = vec![];
            for _ in 0..ntaps {
                taps.push(arr(r, 1, nin.div_ceil(2) * nout * 2)?.iter().map(|&b| b as i8 as i16).collect());
            }
            Ok(QW { taps, scale: f(r, nout)? })
        };
        let qlin = |r: &mut Reader, nin: usize, nout: usize| -> Res<Lin> {
            let w = q(r, 1, nin, nout)?;
            Ok(Lin { wt: vec![], b: f(r, nout)?, nin, nout, q: Some(w) })
        };
        let tok_w = f(&mut r, TOK_K * D)?;
        let tok_b = f(&mut r, D)?;
        let pos = f(&mut r, MAX_SAMPLES / PS * D)?;
        let mut lower = vec![];
        for _ in 0..4 {
            let w = q(&mut r, 7, D, D)?;
            let c = Conv { taps: vec![], b: f(&mut r, D)?, pad: 3, q: Some(w) };
            lower.push((c, Norm { w: f(&mut r, D)?, b: f(&mut r, D)? }));
        }
        let mut layers = vec![];
        for _ in 0..4 {
            let n1 = Norm { w: f(&mut r, D)?, b: f(&mut r, D)? };
            let qkv = qlin(&mut r, D, 3 * D)?;
            let out = qlin(&mut r, D, D)?;
            let n2 = Norm { w: f(&mut r, D)?, b: f(&mut r, D)? };
            let l1 = qlin(&mut r, D, FF)?;
            let l2 = qlin(&mut r, FF, D)?;
            layers.push(Layer { n1, qkv, out, n2, l1, l2 });
        }
        let mut refine = vec![];
        for _ in 0..2 {
            if r.u32()? != 5 {
                return Err("codec weights: refine taps".into());
            }
            let taps = (0..5).map(|_| f(&mut r, D * D)).collect::<Res<Vec<_>>>()?;
            refine.push(Conv { taps, b: f(&mut r, D)?, pad: 2, q: None });
        }
        let head = |r: &mut Reader, k: usize| -> Res<Lin> { Ok(Lin { wt: f(r, D * k)?, b: f(r, k)?, nin: D, nout: k, q: None }) };
        let frame = head(&mut r, N_FRAME)?;
        let beat = head(&mut r, N_BEAT)?;
        let rhythm = head(&mut r, N_RHYTHM)?;
        if r.i != bytes.len() {
            return Err("codec weights: trailing bytes".into());
        }
        let refine2 = refine.pop().ok_or("codec weights: refine")?;
        let refine1 = refine.pop().ok_or("codec weights: refine")?;
        Ok(Codec { tok_w, tok_b, pos, lower, layers, refine1, refine2, frame, beat, rhythm })
    }

    /// A network of the codec_v7 architecture from an OECW file
    /// (`scripts/export_codec_weights.py`).
    pub fn from_bytes(bytes: &[u8]) -> Res<Codec> {
        let mut m = parse(bytes)?;
        let mut get = |name: &str, shape: &[usize]| -> Res<Vec<f32>> {
            match m.remove(name) {
                Some((d, v)) if d == shape => Ok(v),
                Some((d, _)) => Err(format!("codec weights: {name} has shape {d:?}, expected {shape:?}")),
                None => Err(format!("codec weights: {name} missing")),
            }
        };
        // torch Linear weight is (out, in): store transposed
        let lin = |w: Vec<f32>, b: Vec<f32>, nout: usize, nin: usize| -> Lin {
            let mut wt = vec![0.0; nin * nout];
            for o in 0..nout {
                for i in 0..nin {
                    wt[i * nout + o] = w[o * nin + i];
                }
            }
            Lin { wt, b, nin, nout, q: None }
        };
        // torch Conv1d weight is (out, in, k): one (in × out) matrix per tap
        let conv = |w: Vec<f32>, b: Vec<f32>, k: usize| -> Conv {
            let taps = (0..k)
                .map(|t| {
                    let mut m = vec![0.0; D * D];
                    for o in 0..D {
                        for i in 0..D {
                            m[i * D + o] = w[(o * D + i) * k + t];
                        }
                    }
                    m
                })
                .collect();
            Conv { taps, b, pad: k / 2, q: None }
        };
        let tw = get("conv_tok.weight", &[D, 1, TOK_K])?;
        let mut tok_w = vec![0.0; TOK_K * D];
        for o in 0..D {
            for j in 0..TOK_K {
                tok_w[j * D + o] = tw[o * TOK_K + j];
            }
        }
        let tok_b = get("conv_tok.bias", &[D])?;
        let pos = get("pos_enc", &[1, MAX_SAMPLES / PS, D])?;
        let mut lower = vec![];
        for l in 0..4 {
            let c = conv(get(&format!("lower_convs.{l}.weight"), &[D, D, 7])?, get(&format!("lower_convs.{l}.bias"), &[D])?, 7);
            let n = Norm { w: get(&format!("lower_norms.{l}.weight"), &[D])?, b: get(&format!("lower_norms.{l}.bias"), &[D])? };
            lower.push((c, n));
        }
        let mut layers = vec![];
        for l in 0..4 {
            let p = format!("upper_transformer.layers.{l}.");
            let mut g = |s: &str, shape: &[usize]| get(&format!("{p}{s}"), shape);
            layers.push(Layer {
                n1: Norm { w: g("norm1.weight", &[D])?, b: g("norm1.bias", &[D])? },
                qkv: lin(g("self_attn.in_proj_weight", &[3 * D, D])?, g("self_attn.in_proj_bias", &[3 * D])?, 3 * D, D),
                out: lin(g("self_attn.out_proj.weight", &[D, D])?, g("self_attn.out_proj.bias", &[D])?, D, D),
                n2: Norm { w: g("norm2.weight", &[D])?, b: g("norm2.bias", &[D])? },
                l1: lin(g("linear1.weight", &[FF, D])?, g("linear1.bias", &[FF])?, FF, D),
                l2: lin(g("linear2.weight", &[D, FF])?, g("linear2.bias", &[D])?, D, FF),
            });
        }
        let refine1 = conv(get("refine.0.weight", &[D, D, 5])?, get("refine.0.bias", &[D])?, 5);
        let refine2 = conv(get("refine.2.weight", &[D, D, 5])?, get("refine.2.bias", &[D])?, 5);
        let frame = lin(get("head_sample.weight", &[N_FRAME, D])?, get("head_sample.bias", &[N_FRAME])?, N_FRAME, D);
        let beat = lin(get("beat_sample.weight", &[N_BEAT, D])?, get("beat_sample.bias", &[N_BEAT])?, N_BEAT, D);
        let rhythm = lin(get("rhythm_sample.weight", &[N_RHYTHM, D])?, get("rhythm_sample.bias", &[N_RHYTHM])?, N_RHYTHM, D);
        Ok(Codec { tok_w, tok_b, pos, lower, layers, refine1, refine2, frame, beat, rhythm })
    }

    // -----------------------------------------------------------------------------------------
    // forward

    /// Token-level features (n_tokens × D) of a 500 Hz window. Returns the padded length.
    /// With `need`, the last transformer layer is computed only for those token rows (every
    /// other row of the result is then stale); the rows a sample-level output reads are given
    /// by [`Codec::rows_for`].
    fn tokens(&self, x500: &[f64], need: Option<&[usize]>) -> Res<(Vec<f32>, usize)> {
        if x500.is_empty() {
            return Err("codec: empty window".into());
        }
        if x500.len() > MAX_SAMPLES {
            return Err(format!("codec: window of {} samples is longer than {MAX_SAMPLES}", x500.len()));
        }
        if x500.iter().all(|v| v.is_nan()) {
            return Err("codec: window is all NaN".into());
        }
        let mut sig = rank_normalize(&interp_nan(x500));
        let t = sig.len().div_ceil(PS) * PS; // zero-pad to a token multiple, like openecg.encode
        sig.resize(t, 0.0);
        let n = t / PS;
        // conv tokenizer: token p reads samples 10p - 5 .. 10p + 15
        let mut h = Vec::with_capacity(n * D);
        for p in 0..n {
            let start = h.len();
            h.extend_from_slice(&self.tok_b);
            let row = &mut h[start..];
            for j in 0..TOK_K {
                let s = (p * PS + j) as isize - TOK_PAD as isize;
                if s < 0 || s as usize >= t {
                    continue;
                }
                let v = sig[s as usize];
                for (o, w) in row.iter_mut().zip(&self.tok_w[j * D..(j + 1) * D]) {
                    *o += v * w;
                }
            }
            for (o, q) in row.iter_mut().zip(&self.pos[p * D..(p + 1) * D]) {
                *o += q;
            }
        }
        for (c, nrm) in &self.lower {
            let mut y = c.range(&h, 0, n, 0, n);
            gelu(&mut y);
            for (a, r) in y.iter_mut().zip(&h) {
                *a += r;
            }
            layer_norm(&mut y, nrm);
            h = y;
        }
        let last = self.layers.len().saturating_sub(1);
        for (li, l) in self.layers.iter().enumerate() {
            let mut z = h.clone();
            layer_norm(&mut z, &l.n1);
            let qkv = l.qkv.apply(&z);
            match need.filter(|_| li == last) {
                None => {
                    let a = l.out.apply(&attention(&qkv, n, None));
                    for (v, d) in h.iter_mut().zip(&a) {
                        *v += d;
                    }
                    let mut z = h.clone();
                    layer_norm(&mut z, &l.n2);
                    let mut f = l.l1.apply(&z);
                    gelu(&mut f);
                    for (v, d) in h.iter_mut().zip(&l.l2.apply(&f)) {
                        *v += d;
                    }
                }
                Some(rows) => {
                    // keys and values from every token, queries and the FFN only where needed
                    let a = l.out.apply(&attention(&qkv, n, Some(rows)));
                    let mut g = Vec::with_capacity(rows.len() * D);
                    for (i, &r) in rows.iter().enumerate() {
                        for (v, d) in h[r * D..(r + 1) * D].iter_mut().zip(&a[i * D..(i + 1) * D]) {
                            *v += d;
                        }
                        g.extend_from_slice(&h[r * D..(r + 1) * D]);
                    }
                    layer_norm(&mut g, &l.n2);
                    let mut f = l.l1.apply(&g);
                    gelu(&mut f);
                    let f = l.l2.apply(&f);
                    for (i, &r) in rows.iter().enumerate() {
                        for (v, d) in h[r * D..(r + 1) * D].iter_mut().zip(&f[i * D..(i + 1) * D]) {
                            *v += d;
                        }
                    }
                }
            }
        }
        Ok((h, t))
    }

    /// Sample-level features for samples [lo, hi) of a padded window of `t` samples.
    fn samples(&self, tok: &[f32], t: usize, lo: usize, hi: usize) -> Vec<f32> {
        let up = |a: usize, b: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity((b - a) * D);
            for s in a..b {
                v.extend_from_slice(&tok[(s / PS) * D..(s / PS + 1) * D]);
            }
            v
        };
        let (a, b) = (lo.saturating_sub(4), (hi + 4).min(t));
        let x = up(a, b);
        let (c, e) = (lo.saturating_sub(2), (hi + 2).min(t));
        let mut y1 = self.refine1.range(&x, a, t, c, e);
        gelu(&mut y1);
        let mut y = self.refine2.range(&y1, c, t, lo, hi);
        for (v, r) in y.iter_mut().zip(&x[(lo - a) * D..(hi - a) * D]) {
            *v += r;
        }
        y
    }

    /// Token rows that the sample-level layers read for samples [lo, hi): the refine
    /// convolutions reach 4 samples to each side.
    fn rows_for(ranges: &[(usize, usize)], n_tok: usize) -> Vec<usize> {
        let mut need = vec![false; n_tok];
        for &(lo, hi) in ranges {
            if lo < hi {
                let (a, b) = (lo.saturating_sub(4) / PS, (hi + 4).div_ceil(PS).min(n_tok));
                if a < b {
                    need[a..b].fill(true);
                }
            }
        }
        (0..n_tok).filter(|&r| need[r]).collect()
    }

    /// Per-sample logits of all three heads for a window sampled at [`CODEC_FS`]
    /// (at most [`MAX_SAMPLES`] samples; NaN is interpolated).
    pub fn logits(&self, x500: &[f64]) -> Res<Logits> {
        let (tok, t) = self.tokens(x500, None)?;
        let n = x500.len();
        let h = self.samples(&tok, t, 0, n);
        Ok(Logits { n, frame: self.frame.apply(&h), beat: self.beat.apply(&h), rhythm: self.rhythm.apply(&h) })
    }

    /// For each sample index in `at`, the largest probability within ±`half` samples that the
    /// network sees a beat there: the QRS frame class, or (beat head) a PVC, paced or fusion
    /// beat. The frame head alone misses about half of the PVCs and paced beats of MIT-BIH,
    /// which the beat head recognises. The sample-level layers run only near those samples.
    pub fn qrs_prob(&self, x500: &[f64], at: &[usize], half: usize) -> Res<Vec<f64>> {
        Ok(self.beats(x500, at, half)?.into_iter().map(|b| b.qrs_prob).collect())
    }

    /// For each sample index in `at` of a window sampled at [`CODEC_FS`], the beat and rhythm
    /// heads' class probabilities averaged over ±`half` samples, and [`Codec::qrs_prob`]. The
    /// sample-level layers run only near those samples, so this costs about as much as
    /// `qrs_prob` (one 10 s window: 24 ms with 3 beats, 28 ms with 12, against 60 ms for
    /// [`Codec::logits`]). [`BeatClass::NAN`] for an index outside the window.
    pub fn beats(&self, x500: &[f64], at: &[usize], half: usize) -> Res<Vec<BeatClass>> {
        let n = x500.len();
        let range = |p: usize| (p.saturating_sub(half).min(n), p.saturating_add(half + 1).min(n));
        let ranges: Vec<(usize, usize)> = at.iter().map(|&p| range(p)).collect();
        let rows = Self::rows_for(&ranges, n.div_ceil(PS));
        let (tok, t) = self.tokens(x500, Some(&rows))?;
        Ok(at
            .iter()
            .map(|&p| {
                let (lo, hi) = range(p);
                if p >= n || lo >= hi {
                    return BeatClass::NAN;
                }
                let h = self.samples(&tok, t, lo, hi);
                let (f, b, r) = (self.frame.apply(&h), self.beat.apply(&h), self.rhythm.apply(&h));
                let mut out = BeatClass { beat: [0.0; N_BEAT], rhythm: [0.0; N_RHYTHM], qrs_prob: 0.0 };
                let k = (hi - lo) as f64;
                for ((fr, br), rr) in f.chunks_exact(N_FRAME).zip(b.chunks_exact(N_BEAT)).zip(r.chunks_exact(N_RHYTHM)) {
                    let (pb, pr) = (softmax::<N_BEAT>(br), softmax::<N_RHYTHM>(rr));
                    for (o, v) in out.beat.iter_mut().zip(&pb) {
                        *o += v / k;
                    }
                    for (o, v) in out.rhythm.iter_mut().zip(&pr) {
                        *o += v / k;
                    }
                    let ectopic = pb[BEAT_PVC] + pb[BEAT_PACED] + pb[BEAT_FUSION];
                    out.qrs_prob = out.qrs_prob.max(softmax_at(fr, FRAME_QRS).max(ectopic));
                }
                out
            })
            .collect())
    }
}

/// What the codec sees at one beat (see [`Codec::beats`] and [`classify_beats`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BeatClass {
    /// Beat head, mean probability over ±40 ms of the R peak: none, sinus, PVC, paced, fusion,
    /// unknown (indices `BEAT_*`). The training labels map supraventricular beats (A, a, J, S)
    /// to sinus, so the head does not tell them apart.
    pub beat: [f64; N_BEAT],
    /// Rhythm head, mean probability over the same samples: sinus, AVB, paced, AF, BBB,
    /// ventricular (indices `RHYTHM_*`).
    pub rhythm: [f64; N_RHYTHM],
    /// As [`Codec::qrs_prob`]: the largest probability that the network sees a beat there.
    pub qrs_prob: f64,
}

impl BeatClass {
    /// Not computed (index outside the signal, or input too short).
    pub const NAN: BeatClass = BeatClass { beat: [f64::NAN; N_BEAT], rhythm: [f64::NAN; N_RHYTHM], qrs_prob: f64::NAN };

    /// The most likely beat type, ignoring `none`: one of `BEAT_SINUS`, `BEAT_PVC`,
    /// `BEAT_PACED`, `BEAT_FUSION`, `BEAT_UNKNOWN`; `None` if not computed.
    pub fn kind(&self) -> Option<usize> {
        if self.beat.iter().any(|v| !v.is_finite()) {
            return None;
        }
        (BEAT_SINUS..N_BEAT).max_by(|&a, &b| self.beat[a].total_cmp(&self.beat[b]))
    }
}

/// Classify the beats at sample indices `at` of a signal of any length sampled at `fs`.
///
/// The signal is resampled linearly to 500 Hz and cut into windows of up to
/// [`MAX_SAMPLES`] samples (10.24 s), placed so that every beat has at least `margin_s` seconds
/// of signal on both sides inside its window (less only at the ends of the signal); only
/// windows that hold beats are computed. With `margin_s` = 1 a long recording costs about
/// 2.8 ms CPU per second of signal (one core, int8; 3.8 ms with 2 s). The margin hardly
/// matters: 1 s against 2 s gives the same beat type for 99.2 % of MIT-BIH beats and 99.3 % of
/// INCART beats, and the same per-class Se/PPV to ±0.006 (see the crate README). The beat and
/// rhythm heads are averaged over ±40 ms of each beat.
///
/// Returns one [`BeatClass`] per entry of `at`, in the same order ([`BeatClass::NAN`] for
/// an index outside the signal). Errors for an invalid `fs` or `margin_s` outside [0, 4].
pub fn classify_beats(x: &[f64], fs: f64, at: &[usize], margin_s: f64) -> Res<Vec<BeatClass>> {
    crate::dsp::check_fs(fs)?;
    if !(0.0..=4.0).contains(&margin_s) {
        return Err(format!("margin_s must be in [0, 4], got {margin_s}"));
    }
    let c = Codec::v7()?;
    let mut out = vec![BeatClass::NAN; at.len()];
    if x.len() < 2 {
        return Ok(out);
    }
    let r = fs / CODEC_FS; // input samples per output sample
    let n = ((x.len() - 1) as f64 / r).floor() as usize + 1;
    let y: Vec<f64> = (0..n)
        .map(|j| {
            let t = j as f64 * r;
            let i = (t.floor() as usize).min(x.len() - 2);
            let f = t - i as f64;
            x[i] * (1.0 - f) + x[i + 1] * f
        })
        .collect();
    // beats in time order, as 500 Hz indices
    let mut order: Vec<(usize, usize)> = at
        .iter()
        .enumerate()
        .filter(|&(_, &p)| p < x.len())
        .map(|(k, &p)| (((p as f64 / r).round() as usize).min(n - 1), k))
        .collect();
    order.sort_unstable();
    let w = MAX_SAMPLES.min(n);
    let m = ((margin_s * CODEC_FS).round() as usize).min((w - 1) / 2);
    let mut i = 0;
    while i < order.len() {
        let s = order[i].0.saturating_sub(m).min(n - w);
        let e = s + w;
        // beats with enough context on the right (or at the end of the signal)
        let last = if e == n { n } else { e - m };
        let mut j = i;
        while j < order.len() && order[j].0 < last {
            j += 1;
        }
        let j = j.max(i + 1);
        let local: Vec<usize> = order[i..j].iter().map(|&(p, _)| p - s).collect();
        let res = c.beats(&y[s..e], &local, 20)?;
        for (&(_, k), b) in order[i..j].iter().zip(res) {
            out[k] = b;
        }
        i = j;
    }
    Ok(out)
}

fn softmax<const K: usize>(r: &[f32]) -> [f64; K] {
    let m = r.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut p = [0.0; K];
    for (o, &v) in p.iter_mut().zip(r) {
        *o = (v as f64 - m).exp();
    }
    let s: f64 = p.iter().sum();
    p.map(|v| v / s)
}

fn softmax_at(r: &[f32], k: usize) -> f64 {
    let m = r.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let s: f64 = r.iter().map(|&v| (v as f64 - m).exp()).sum();
    r.get(k).map_or(f64::NAN, |&v| (v as f64 - m).exp() / s)
}

/// Reduce with 8 independent accumulators, so that the loop vectorises instead of waiting
/// on one long dependency chain.
#[inline(always)]
fn lanes(v: &[f32], init: f32, f: impl Fn(f32, f32) -> f32) -> f32 {
    let mut acc = [init; 8];
    let mut it = v.chunks_exact(8);
    for c in &mut it {
        for (a, &b) in acc.iter_mut().zip(c) {
            *a = f(*a, b);
        }
    }
    let mut r = it.remainder().iter().fold(init, |a, &b| f(a, b));
    for a in acc {
        r = f(r, a);
    }
    r
}

/// Multi-head self-attention core: softmax(QKᵀ/√dh)·V per head, from the packed (n × 3D)
/// projections, for the query rows `rows` (all when None); returns (rows × D) with heads side
/// by side.
fn attention(qkv: &[f32], n: usize, rows: Option<&[usize]>) -> Vec<f32> {
    let all: Vec<usize>;
    let rows = match rows {
        Some(r) => r,
        None => {
            all = (0..n).collect();
            &all
        }
    };
    let m = rows.len();
    let scale = 1.0 / (DH as f32).sqrt();
    let mut out = vec![0.0f32; m * D];
    let mut q = vec![0.0f32; m * DH];
    let mut kt = vec![0.0f32; DH * n];
    let mut v = vec![0.0f32; n * DH];
    let mut s = vec![0.0f32; m * n];
    let mut o = vec![0.0f32; m * DH];
    for h in 0..HEADS {
        for t in 0..n {
            let row = &qkv[t * 3 * D..(t + 1) * 3 * D];
            for d in 0..DH {
                kt[d * n + t] = row[D + h * DH + d];
                v[t * DH + d] = row[2 * D + h * DH + d];
            }
        }
        for (i, &t) in rows.iter().enumerate() {
            for d in 0..DH {
                q[i * DH + d] = qkv[t * 3 * D + h * DH + d] * scale;
            }
        }
        s.fill(0.0);
        gemm_acc(&q, DH, &kt, n, &mut s);
        softmax_rows(&mut s, n);
        o.fill(0.0);
        gemm_acc(&s, n, &v, DH, &mut o);
        for i in 0..m {
            out[i * D + h * DH..i * D + (h + 1) * DH].copy_from_slice(&o[i * DH..(i + 1) * DH]);
        }
    }
    out
}

/// openecg.dsp.rank_normalize: average ranks of ties, scaled to [-1, 1], as float32.
pub fn rank_normalize(x: &[f64]) -> Vec<f32> {
    let n = x.len();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| x[a].total_cmp(&x[b]).then(a.cmp(&b)));
    let mut out = vec![0.0f32; n];
    let denom = (n.max(2) - 1) as f64;
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && x[idx[j]] == x[idx[i]] {
            j += 1;
        }
        // ranks i..j (0-based) share their mean
        let r = (i + j - 1) as f64 / 2.0;
        for &k in &idx[i..j] {
            out[k] = ((r / denom) * 2.0 - 1.0) as f32;
        }
        i = j;
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn fixture() -> (Vec<f64>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let b = include_bytes!("../weights/codec_v7_fixture.bin");
        let n = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
        let mut i = 4;
        let x = b[i..i + 8 * n].chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
        i += 8 * n;
        let mut f32s = |k: usize| -> Vec<f32> {
            let v = b[i..i + 4 * n * k].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            i += 4 * n * k;
            v
        };
        let (f, be, r) = (f32s(N_FRAME), f32s(N_BEAT), f32s(N_RHYTHM));
        (x, f, be, r)
    }

    #[cfg(feature = "codec-f32")]
    #[test]
    fn matches_pytorch() {
        let (x, f, be, r) = fixture();
        let c = Codec::v7_f32().unwrap();
        let l = c.logits(&x).unwrap();
        for (name, a, b) in [("frame", &l.frame, &f), ("beat", &l.beat, &be), ("rhythm", &l.rhythm, &r)] {
            let err = a.iter().zip(b.iter()).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
            assert!(err < 2e-3, "{name}: max |rust - torch| = {err}");
        }
        let lab = l.frame_labels();
        let want: Vec<u8> = f.chunks_exact(N_FRAME).map(|r| crate::dsp::argmax(&r.iter().map(|&v| v as f64).collect::<Vec<_>>()) as u8).collect();
        let same = lab.iter().zip(&want).filter(|(a, b)| a == b).count();
        assert!(same + 2 >= want.len(), "frame labels differ at {} samples", want.len() - same);
        // the partial path gives the same logits as the full one
        let at = [100usize, 2500, 4999, 0];
        let p = c.qrs_prob(&x, &at, 20).unwrap();
        for (&s, &pv) in at.iter().zip(&p) {
            let (lo, hi) = (s.saturating_sub(20), (s + 21).min(x.len()));
            let full = l.frame[lo * N_FRAME..hi * N_FRAME]
                .chunks_exact(N_FRAME)
                .zip(l.beat[lo * N_BEAT..hi * N_BEAT].chunks_exact(N_BEAT))
                .map(|(f, b)| softmax_at(f, FRAME_QRS).max(softmax_at(b, BEAT_PVC) + softmax_at(b, BEAT_PACED) + softmax_at(b, BEAT_FUSION)))
                .fold(0.0, f64::max);
            assert!((full - pv).abs() < 1e-5, "{s}: {full} vs {pv}");
        }
    }

    #[test]
    fn int8_kernel_matches_portable_and_float() {
        let (nin, nout, rows) = (128, 40, 7); // a column tail and a row tail
        let x: Vec<f32> = (0..rows * nin).map(|i| ((i * 37 % 101) as f32 - 50.0) / 13.0).collect();
        let w: Vec<f32> = (0..nin * nout).map(|i| ((i * 53 % 97) as f32 - 48.0) / 31.0).collect();
        let q = QW::new(&[&w], nin, nout);
        let (xq, sa) = quant_act(&x, nin);
        let mut a = vec![0i32; rows * nout];
        igemm_acc(&xq, nin, &q.taps[0], nout, &mut a);
        let mut b = vec![0i32; rows * nout];
        igemm_cols(&xq, nin, &q.taps[0], nout, &mut b, rows, 0);
        assert_eq!(a, b);
        let mut yf = vec![0.0f32; rows * nout];
        gemm_acc(&x, nin, &w, nout, &mut yf);
        let mut yq = vec![0.0f32; rows * nout];
        q.dequant_add(&a, &sa, &mut yq);
        let scale = yf.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let err = yf.iter().zip(&yq).fold(0.0f32, |m, (p, q)| m.max((p - q).abs()));
        assert!(err < 0.02 * scale, "int8 error {err} vs scale {scale}");
    }

    /// The shipped int8 file is exactly `quantize()` of the float32 weights.
    #[cfg(feature = "codec-f32")]
    #[test]
    fn int8_file_is_the_quantised_float() {
        let mut c = Codec::from_bytes(V7_F32_BYTES).unwrap();
        c.quantize();
        assert!(c.to_int8_bytes().unwrap() == V7_INT8_BYTES, "weights/codec_v7_int8.oecq is stale: run write_int8_weights");
    }

    /// cargo test --release -p openecg-core --features codec-f32 --lib write_int8_weights -- --ignored
    #[cfg(feature = "codec-f32")]
    #[test]
    #[ignore]
    fn write_int8_weights() {
        let mut c = Codec::from_bytes(V7_F32_BYTES).unwrap();
        c.quantize();
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/weights/codec_v7_int8.oecq");
        std::fs::write(path, c.to_int8_bytes().unwrap()).unwrap();
    }

    /// `beats` gives the head probabilities of the full forward pass, averaged over ±half.
    #[test]
    fn beats_match_full_logits() {
        let (x, _, _, _) = fixture();
        let c = Codec::v7().unwrap();
        let l = c.logits(&x).unwrap();
        let at = [0usize, 100, 2500, x.len() - 1, x.len() + 5];
        let b = c.beats(&x, &at, 20).unwrap();
        let q = c.qrs_prob(&x, &at, 20).unwrap();
        for (&p, (bc, &qp)) in at.iter().zip(b.iter().zip(&q)) {
            if p >= x.len() {
                assert!(bc.kind().is_none() && bc.qrs_prob.is_nan() && qp.is_nan());
                continue;
            }
            let (lo, hi) = (p.saturating_sub(20), (p + 21).min(x.len()));
            let mean = |v: &[f32], k: usize, j: usize| v[lo * k..hi * k].chunks_exact(k).map(|r| softmax_at(r, j)).sum::<f64>() / (hi - lo) as f64;
            for (j, v) in bc.beat.iter().enumerate() {
                assert!((v - mean(&l.beat, N_BEAT, j)).abs() < 1e-5, "{p} beat {j}");
            }
            for (j, v) in bc.rhythm.iter().enumerate() {
                assert!((v - mean(&l.rhythm, N_RHYTHM, j)).abs() < 1e-5, "{p} rhythm {j}");
            }
            assert!((bc.beat.iter().sum::<f64>() - 1.0).abs() < 1e-9);
            assert_eq!(bc.qrs_prob, qp);
            assert!(matches!(bc.kind(), Some(k) if (BEAT_SINUS..N_BEAT).contains(&k)));
        }
    }

    #[test]
    fn classify_beats_windows() {
        let (x, _, _, _) = fixture();
        let c = Codec::v7().unwrap();
        // one window at 500 Hz: the same as `beats`
        let at = [30usize, 1200, 4000, 4990];
        let one = classify_beats(&x, CODEC_FS, &at, 1.0).unwrap();
        assert_eq!(one, c.beats(&x, &at, 20).unwrap());
        // a long signal: every beat computed, in the order given, whatever the margin
        let long: Vec<f64> = x.iter().chain(&x).chain(&x).chain(&x).copied().collect();
        let at: Vec<usize> = (0..long.len()).step_by(397).rev().chain([long.len()]).collect();
        for m in [0.0, 0.5, 1.0, 2.0, 4.0] {
            let r = classify_beats(&long, CODEC_FS, &at, m).unwrap();
            assert_eq!(r.len(), at.len());
            assert!(r[..at.len() - 1].iter().all(|b| b.kind().is_some() && b.qrs_prob.is_finite()), "margin {m}");
            assert!(r[at.len() - 1].kind().is_none());
        }
        // a beat with the full margin inside its window: the same as on that window alone
        let r = classify_beats(&long, CODEC_FS, &[7000], 1.0).unwrap();
        assert_eq!(r[0], c.beats(&long[6500..6500 + MAX_SAMPLES], &[500], 20).unwrap()[0]);
        // another rate, empty input, bad arguments
        let half: Vec<f64> = long.iter().step_by(2).copied().collect();
        assert!(classify_beats(&half, 250.0, &[100, 5000], 1.0).unwrap().iter().all(|b| b.kind().is_some()));
        assert!(classify_beats(&[], 250.0, &[0], 1.0).unwrap()[0].kind().is_none());
        assert!(classify_beats(&x, 250.0, &[0], -1.0).is_err());
        assert!(classify_beats(&x, 250.0, &[0], f64::NAN).is_err());
        assert!(classify_beats(&x, 0.0, &[0], 1.0).is_err());
    }

    #[test]
    fn int8_codec_close_to_float() {
        let (x, f, _, _) = fixture();
        let l = Codec::v7().unwrap().logits(&x).unwrap();
        let am = |v: &[f32]| v.chunks_exact(N_FRAME).map(|r| crate::dsp::argmax(&r.iter().map(|&v| v as f64).collect::<Vec<_>>())).collect::<Vec<_>>();
        let (a, b) = (am(&l.frame), am(&f));
        let same = a.iter().zip(&b).filter(|(p, q)| p == q).count();
        let err = l.frame.iter().zip(&f).fold(0.0f32, |m, (p, q)| m.max((p - q).abs()));
        println!("int8 vs torch: max frame logit error {err:.3}, labels same {:.4}", same as f64 / a.len() as f64);
        assert!(same * 100 >= a.len() * 99, "labels agree at only {same} of {}", a.len());
    }

    #[test]
    fn rank_normalize_matches_numpy() {
        let r = rank_normalize(&[3.0, 1.0, 2.0, 2.0, 5.0]);
        assert_eq!(r, vec![0.5, -1.0, -0.25, -0.25, 1.0]);
    }

    #[test]
    fn bad_windows_are_errors() {
        let c = Codec::v7().unwrap();
        assert!(c.logits(&[]).is_err());
        assert!(c.logits(&[f64::NAN; 100]).is_err());
        assert!(c.logits(&vec![0.0; MAX_SAMPLES + 1]).is_err());
        assert!(c.logits(&[1.0; 7]).is_ok()); // short and flat
        assert!(c.qrs_prob(&[1.0, 2.0, 3.0], &[10], 5).unwrap()[0].is_nan());
    }
}

#[cfg(all(test, feature = "codec-f32"))]
#[allow(clippy::unwrap_used)]
mod profile {
    use super::*;
    use std::time::Instant;

    /// cargo test --release -p openecg-core --features codec-f32 --lib codec::profile -- --ignored --nocapture
    #[test]
    #[ignore]
    fn codec_times() {
        let (x, f, _, _) = tests_fixture();
        let c = Codec::v7_f32().unwrap();
        let l = c.logits(&x).unwrap();
        let err = l.frame.iter().zip(&f).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
        println!("max |rust - torch| frame logit: {err:.2e}");
        let reps = 5;
        let t0 = Instant::now();
        for _ in 0..reps {
            std::hint::black_box(c.tokens(&x, None).unwrap());
        }
        println!("token network, 10 s window: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3 / reps as f64);
        let t0 = Instant::now();
        for _ in 0..reps {
            std::hint::black_box(c.logits(&x).unwrap());
        }
        println!("full logits, 10 s window: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3 / reps as f64);
        let n = 500;
        let z: Vec<f32> = (0..n * D).map(|i| ((i * 7919 % 1000) as f32 / 500.0) - 1.0).collect();
        let tm = |label: &str, f: &mut dyn FnMut()| {
            let mut best = f64::INFINITY;
            for _ in 0..30 {
                let t0 = Instant::now();
                f();
                best = best.min(t0.elapsed().as_secs_f64());
            }
            println!("  {label:<28} {:.3} ms (best of 30)", best * 1e3);
        };
        tm("token network (10 s)", &mut || { std::hint::black_box(c.tokens(&x, None).unwrap()); });
        let q: Vec<f32> = z[..n * DH].to_vec();
        let kt: Vec<f32> = z[..n * DH].to_vec();
        let mut sm = vec![0.0f32; n * n];
        tm("  S = QK^T (1 head)", &mut || { gemm_acc(&q, DH, &kt, n, &mut sm); });
        tm("  softmax rows (1 head)", &mut || { softmax_rows(&mut sm, n); });
        let mut o = vec![0.0f32; n * DH];
        tm("  O = SV (1 head)", &mut || { gemm_acc(&sm, n, &q, DH, &mut o); });
        tm("lower conv k7 (x1)", &mut || { std::hint::black_box(c.lower[0].0.range(&z, 0, n, 0, n)); });
        tm("qkv linear (x1)", &mut || { std::hint::black_box(c.layers[0].qkv.apply(&z)); });
        let qkv = c.layers[0].qkv.apply(&z);
        tm("attention core (x1)", &mut || { std::hint::black_box(attention(&qkv, n, None)); });
        let mut big: Vec<f32> = (0..n * FF).map(|i| (i % 13) as f32 * 0.1 - 0.6).collect();
        tm("gelu on n x 256 (x1)", &mut || { gelu(&mut big); });
        tm("ffn l1 (x1)", &mut || { std::hint::black_box(c.layers[0].l1.apply(&z)); });
        let n5 = 250;
        let z5: Vec<f32> = z[..n5 * D].to_vec();
        tm("n=250 rank_normalize 2500", &mut || { std::hint::black_box(rank_normalize(&x[2500..])); });
        tm("n=250 lower conv k7 (x4)", &mut || { std::hint::black_box(c.lower[0].0.range(&z5, 0, n5, 0, n5)); });
        tm("n=250 qkv (x4)", &mut || { std::hint::black_box(c.layers[0].qkv.apply(&z5)); });
        let qkv5 = c.layers[0].qkv.apply(&z5);
        tm("n=250 attention (x3 full)", &mut || { std::hint::black_box(attention(&qkv5, n5, None)); });
        tm("n=250 out proj (x3)", &mut || { std::hint::black_box(c.layers[0].out.apply(&z5)); });
        tm("n=250 ffn l1 (x3)", &mut || { std::hint::black_box(c.layers[0].l1.apply(&z5)); });
        let f5 = c.layers[0].l1.apply(&z5);
        tm("n=250 ffn l2 (x3)", &mut || { std::hint::black_box(c.layers[0].l2.apply(&f5)); });
        let mut g5 = f5.clone();
        tm("n=250 gelu 256 (x3) [+128 x4]", &mut || { gelu(&mut g5); });
        let mut ln5 = z5.clone();
        tm("n=250 layer_norm (x11)", &mut || { layer_norm(&mut ln5, &c.layers[0].n1); });
        let x5 = &x[2500..];
        let at5 = [1550usize, 1950, 2250];
        tm("STREAM CASE: qrs_prob 5 s, 3 beats", &mut || { std::hint::black_box(c.qrs_prob(x5, &at5, 20).unwrap()); });
        let c8 = Codec::v7().unwrap();
        tm("STREAM CASE int8: qrs_prob 5 s, 3 beats", &mut || { std::hint::black_box(c8.qrs_prob(x5, &at5, 20).unwrap()); });
        tm("int8 lower conv k7 n=250", &mut || { std::hint::black_box(c8.lower[0].0.range(&z5, 0, n5, 0, n5)); });
        tm("int8 qkv n=250", &mut || { std::hint::black_box(c8.layers[0].qkv.apply(&z5)); });
        tm("int8 full logits 10 s", &mut || { std::hint::black_box(c8.logits(&x).unwrap()); });
        tm("f32 full logits 10 s", &mut || { std::hint::black_box(c.logits(&x).unwrap()); });
        tm("STREAM CASE: token network 5 s", &mut || { std::hint::black_box(c.tokens(x5, None).unwrap()); });
        let at: Vec<usize> = (0..12).map(|i| 300 + i * 400).collect();
        let t0 = Instant::now();
        for _ in 0..reps {
            std::hint::black_box(c.qrs_prob(&x, &at, 20).unwrap());
        }
        println!("qrs_prob at 12 beats, 10 s window: {:.1} ms", t0.elapsed().as_secs_f64() * 1e3 / reps as f64);
    }

    fn tests_fixture() -> (Vec<f64>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let b = include_bytes!("../weights/codec_v7_fixture.bin");
        let n = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
        let x = b[4..4 + 8 * n].chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
        let f = b[4 + 8 * n..4 + 8 * n + 16 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        (x, f, vec![], vec![])
    }
}
