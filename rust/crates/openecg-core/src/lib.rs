//! openecg core: ECG beat detection, signal quality, rule-based AFib and the codec_v7 network
//! (beat types, feature `codec`), in Rust with no dependencies.
//!
//! Inputs are `f64` slices (NaN allowed) and a sampling rate in Hz. Nothing here panics on bad
//! input (NaN, ±inf, empty or flat signals, odd sampling rates): invalid arguments return
//! `Err`, and everything else returns a (possibly empty) result. The
//! crate is linked into servers built with `panic = "abort"`.
pub mod afib;
#[cfg(feature = "codec")]
pub mod codec;
pub mod dsp;
pub mod qrs;
pub mod sqi;
pub mod stream;

pub use afib::{afib_from_beats, afib_from_peaks, afib_score, afib_score_with, is_afib, AfibScore};
pub use dsp::Res;
pub use qrs::{detect_qrs, detect_qrs_opt, detect_qrs_with, measure_qrs_widths, measure_qrs_widths_with, QrsParams, WidthParams, Widths};
pub use sqi::{CODEC_SQI, CONSISTENCY_MIN, QRS_PROB_MIN, SQI_THRESHOLD, STEP_MAX};
pub use stream::{Beat, QrsStream, StreamParams, CODEC_BATCH_S};
