//! `openecg._core`: Python binding of openecg-core. The Python package wraps these in the
//! public functions (`openecg.detect_qrs`, `measure_qrs_widths`, `is_afib`, `afib_score`),
//! which keep their signatures; errors surface as `ValueError`, like the numpy errors the
//! pure-Python code raised.
use openecg_core as core;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn err(e: String) -> PyErr {
    PyValueError::new_err(e)
}

/// `bytes` holding little-endian float64 (numpy's `tobytes()`, the fast path: the buffer
/// protocol is not in the abi3-py38 API) or any sequence of floats.
fn f64s(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(b) = obj.cast::<pyo3::types::PyBytes>() {
        let raw = b.as_bytes();
        if raw.len() % 8 != 0 {
            return Err(err("float64 bytes must have a length divisible by 8".into()));
        }
        let (chunks, _) = raw.as_chunks::<8>();
        return Ok(chunks.iter().map(|c| f64::from_le_bytes(*c)).collect());
    }
    obj.extract()
}

/// detect_qrs(signal: list[float] | buffer, fs, smoothwindow_ms, avgwindow_ms,
/// gradthreshweight, minlenweight, mindelay_ms, highpass) -> list[int] | None
/// (None: the Python function's early exit).
#[pyfunction]
#[pyo3(signature = (signal, fs, smoothwindow_ms=100.0, avgwindow_ms=750.0, gradthreshweight=1.5,
                    minlenweight=0.4, mindelay_ms=300.0, highpass=true, fast=false))]
#[allow(clippy::too_many_arguments)]
fn detect_qrs(
    py: Python<'_>,
    signal: &Bound<'_, PyAny>,
    fs: f64,
    smoothwindow_ms: f64,
    avgwindow_ms: f64,
    gradthreshweight: f64,
    minlenweight: f64,
    mindelay_ms: f64,
    highpass: bool,
    fast: bool,
) -> PyResult<Option<Vec<usize>>> {
    let signal = f64s(signal)?;
    let p = core::QrsParams { smoothwindow_ms, avgwindow_ms, gradthreshweight, minlenweight, mindelay_ms, highpass, fast };
    py.detach(|| core::detect_qrs_with(&signal, fs, &p)).map_err(err)
}

/// measure_qrs_widths(signal, fs, peaks, ...) -> (widths_ms, qrs_on, qrs_off)
#[pyfunction]
#[pyo3(signature = (signal, fs, peaks, search_window_ms=100.0, isoelectric_window_ms=250.0,
                    baseline_multiplier=3.0, smooth_ms=8.0, physiological_min_ms=40.0,
                    default_width_ms=80.0))]
#[allow(clippy::too_many_arguments)]
fn measure_qrs_widths(
    py: Python<'_>,
    signal: &Bound<'_, PyAny>,
    fs: f64,
    peaks: Vec<i64>,
    search_window_ms: f64,
    isoelectric_window_ms: f64,
    baseline_multiplier: f64,
    smooth_ms: f64,
    physiological_min_ms: f64,
    default_width_ms: f64,
) -> PyResult<(Vec<f64>, Vec<usize>, Vec<usize>)> {
    let signal = f64s(signal)?;
    if peaks.iter().any(|p| *p < 0) {
        return Err(err("peaks must be non-negative sample indices".into()));
    }
    let peaks: Vec<usize> = peaks.iter().map(|p| *p as usize).collect();
    let wp = core::WidthParams {
        search_window_ms,
        isoelectric_window_ms,
        baseline_multiplier,
        smooth_ms,
        physiological_min_ms,
        default_width_ms,
    };
    let w = py.detach(|| core::measure_qrs_widths_with(&signal, fs, &peaks, &wp)).map_err(err)?;
    Ok((w.ms, w.on, w.off))
}

/// afib_score(signal, fs, fast=False) -> dict
#[pyfunction]
#[pyo3(signature = (signal, fs, fast=false))]
fn afib_score<'py>(py: Python<'py>, signal: &Bound<'_, PyAny>, fs: f64, fast: bool) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let signal = f64s(signal)?;
    let qp = core::QrsParams { fast, ..Default::default() };
    let s = py.detach(|| core::afib_score_with(&signal, fs, &qp)).map_err(err)?;
    let d = pyo3::types::PyDict::new(py);
    d.set_item("is_afib", s.is_afib)?;
    d.set_item("reason", s.reason)?;
    d.set_item("n_beats", s.n_beats)?;
    d.set_item("rr_ms", s.rr_ms)?;
    d.set_item("widths_ms", s.widths_ms)?;
    d.set_item("vetoed", s.vetoed)?;
    d.set_item("main_fire", s.main_fire)?;
    d.set_item("safety_fire", s.safety_fire)?;
    Ok(d)
}

/// QrsStream(fs, context_s=10, step_s=1, lookahead_s=1.5, fast=True, sqi=True,
/// memory_beats=256, codec_sqi=0, max_delay_s=4, codec_batch_s=0): push(bytes|seq) -> list of (r_index, width_ms, qrs_on,
/// qrs_off, sqi, consistency, step, is_artifact, qrs_prob, kind) for the beats that became final
/// (kind: codec beat type 1 sinus, 2 PVC, 3 paced, 4 fusion, 5 unknown with codec_batch_s > 0, else -1);
/// flush() -> the rest; reset() after a long break.
type PyBeat = (u64, f64, u64, u64, f64, f64, f64, bool, f64, i32);

fn beat(b: &core::Beat) -> PyBeat {
    (b.index, b.width_ms, b.on, b.off, b.sqi, b.consistency, b.step, b.is_artifact(), b.qrs_prob, b.kind.map_or(-1, i32::from))
}

#[pyclass(name = "QrsStream")]
struct PyQrsStream(core::QrsStream);

#[pymethods]
impl PyQrsStream {
    #[new]
    #[pyo3(signature = (fs, context_s=10.0, step_s=1.0, lookahead_s=1.5, fast=true, sqi=true, memory_beats=256, codec_sqi=0.0, max_delay_s=4.0, codec_batch_s=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(fs: f64, context_s: f64, step_s: f64, lookahead_s: f64, fast: bool, sqi: bool, memory_beats: usize, codec_sqi: f64, max_delay_s: f64, codec_batch_s: f64) -> PyResult<Self> {
        let qrs = core::QrsParams { fast, ..Default::default() };
        let p = core::StreamParams { context_s, step_s, lookahead_s, qrs, sqi, memory_beats, codec_sqi, max_delay_s, codec_batch_s };
        Ok(PyQrsStream(core::QrsStream::new(fs, p).map_err(err)?))
    }
    fn push(&mut self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Vec<PyBeat>> {
        let x = f64s(x)?;
        let s = &mut self.0;
        Ok(py.detach(|| s.push(&x)).iter().map(beat).collect())
    }
    fn flush(&mut self, py: Python<'_>) -> Vec<PyBeat> {
        let s = &mut self.0;
        py.detach(|| s.flush()).iter().map(beat).collect()
    }
    fn reset(&mut self) {
        self.0.reset()
    }
}

/// codec_v7 (int8) per-sample logits of a window sampled at 500 Hz (at most 5120 samples):
/// (frame, beat, rhythm) as little-endian float32 bytes of shape (n, 4), (n, 6), (n, 6).
#[pyfunction]
fn codec_logits(py: Python<'_>, signal: &Bound<'_, PyAny>) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    let x = f64s(signal)?;
    let c = core::codec::Codec::v7().map_err(PyValueError::new_err)?;
    let l = py.detach(|| c.logits(&x)).map_err(PyValueError::new_err)?;
    let b = |v: &[f32]| -> Py<PyAny> {
        let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        pyo3::types::PyBytes::new(py, &bytes).into_any().unbind()
    };
    Ok((b(&l.frame), b(&l.beat), b(&l.rhythm)))
}

/// codec_v7 (int8) beat classes at the R peaks `at` (sample indices) of a signal of any length
/// sampled at `fs`: windows of up to 10.24 s at 500 Hz, each beat with at least `margin_s` of
/// context on both sides. Returns (beat, rhythm, qrs_prob) as little-endian float64 bytes of
/// shape (n, 6), (n, 6), (n,): mean beat-head probabilities (none, sinus, PVC, paced, fusion,
/// unknown) and rhythm-head probabilities (sinus, AVB, paced, AF, BBB, ventricular) over ±40 ms,
/// and the codec QRS probability; NaN for an index outside the signal.
#[pyfunction]
#[pyo3(signature = (signal, fs, at, margin_s=1.0))]
fn codec_classify_beats(py: Python<'_>, signal: &Bound<'_, PyAny>, fs: f64, at: Vec<usize>, margin_s: f64) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    let x = f64s(signal)?;
    let r = py.detach(|| core::codec::classify_beats(&x, fs, &at, margin_s)).map_err(PyValueError::new_err)?;
    let bytes = |it: &mut dyn Iterator<Item = f64>| -> Py<PyAny> {
        let v: Vec<u8> = it.flat_map(|f| f.to_le_bytes()).collect();
        pyo3::types::PyBytes::new(py, &v).into_any().unbind()
    };
    Ok((
        bytes(&mut r.iter().flat_map(|b| b.beat)),
        bytes(&mut r.iter().flat_map(|b| b.rhythm)),
        bytes(&mut r.iter().map(|b| b.qrs_prob)),
    ))
}

/// For each sample index in `at`, the largest codec_v7 QRS probability within ±`half`
/// samples, on a 500 Hz window.
#[pyfunction]
#[pyo3(signature = (signal, at, half=20))]
fn codec_qrs_prob(py: Python<'_>, signal: &Bound<'_, PyAny>, at: Vec<usize>, half: usize) -> PyResult<Vec<f64>> {
    let x = f64s(signal)?;
    let c = core::codec::Codec::v7().map_err(PyValueError::new_err)?;
    py.detach(|| c.qrs_prob(&x, &at, half)).map_err(PyValueError::new_err)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(detect_qrs, m)?)?;
    m.add_function(wrap_pyfunction!(measure_qrs_widths, m)?)?;
    m.add_function(wrap_pyfunction!(afib_score, m)?)?;
    m.add_class::<PyQrsStream>()?;
    m.add_function(wrap_pyfunction!(codec_logits, m)?)?;
    m.add_function(wrap_pyfunction!(codec_qrs_prob, m)?)?;
    m.add_function(wrap_pyfunction!(codec_classify_beats, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("SQI_THRESHOLD", core::sqi::SQI_THRESHOLD)?;
    m.add("CONSISTENCY_MIN", core::sqi::CONSISTENCY_MIN)?;
    m.add("STEP_MAX", core::sqi::STEP_MAX)?;
    m.add("QRS_PROB_MIN", core::sqi::QRS_PROB_MIN)?;
    m.add("CODEC_SQI", core::sqi::CODEC_SQI)?;
    m.add("CODEC_BATCH_S", core::CODEC_BATCH_S)?;
    Ok(())
}
