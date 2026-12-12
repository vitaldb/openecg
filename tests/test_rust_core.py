"""The Rust core (openecg._core) against the NumPy reference implementation."""
from __future__ import annotations

import numpy as np
import pytest

from openecg import afib, qrs

pytestmark = pytest.mark.skipif(qrs._core is None, reason="openecg._core not built")


def _ref(monkeypatch, fn, *a, **k):
    core = qrs._core
    monkeypatch.setattr(qrs, "_core", None)
    try:
        return fn(*a, **k)
    except Exception as e:  # noqa: BLE001
        return type(e)
    finally:
        monkeypatch.setattr(qrs, "_core", core)


def _rs(fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception as e:  # noqa: BLE001
        return type(e)


def _synth(n=5000, fs=500.0, irregular=False, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    beats = np.cumsum(rng.uniform(0.35, 1.1, 40) if irregular else np.full(40, 0.8))
    x = sum(np.exp(-((t - b) / 0.012) ** 2) for b in beats)
    return x + 0.1 * np.sin(2 * np.pi * 0.3 * t) + 0.02 * rng.standard_normal(n)


def _same(a, b):
    if isinstance(a, type) or isinstance(b, type):
        return a is b or (isinstance(a, type) and isinstance(b, type))
    if isinstance(a, tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return all(_same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


CASES = {
    "sinus": _synth(),
    "irregular": _synth(irregular=True, seed=3),
    "nan_gaps": np.where(np.arange(5000) % 97 == 0, np.nan, _synth(seed=1)),
    "flat": np.ones(5000),
    "zeros": np.zeros(5000),
    "short": _synth()[:300],
    "tiny": np.array([0.0, 1.0, 0.0]),
    "empty": np.array([]),
    "all_nan": np.full(1000, np.nan),
    "int_input": (_synth(seed=2) * 1000).astype(np.int32),
}


# Inputs where the Rust core deliberately differs from the NumPy reference (tested below):
# a flat line, where the reference's high-pass leaves rounding noise that it reads as 3 beats,
# and an all-NaN signal, where the reference's measure_qrs_widths raises inside np.interp.
DIVERGENT = {"flat", "all_nan"}


@pytest.mark.parametrize("name", [n for n in CASES if n not in DIVERGENT])
@pytest.mark.parametrize("fs", [500, 360, 250.0])
def test_detect_and_widths_match_reference(monkeypatch, name, fs):
    x = CASES[name]
    kw = dict(return_widths=True, return_boundaries=True)
    assert _same(_ref(monkeypatch, qrs.detect_qrs, x, fs), _rs(qrs.detect_qrs, x, fs))
    assert _same(_ref(monkeypatch, qrs.detect_qrs, x, fs, **kw), _rs(qrs.detect_qrs, x, fs, **kw))
    peaks = np.array([0, 10, 400, 2500, max(0, x.size - 1)])
    a = _ref(monkeypatch, qrs.measure_qrs_widths, x, fs, peaks, return_boundaries=True)
    b = _rs(qrs.measure_qrs_widths, x, fs, peaks, return_boundaries=True)
    assert _same(a, b)


@pytest.mark.parametrize("name", [n for n in CASES if n not in DIVERGENT])
def test_afib_score_matches_reference(monkeypatch, name):
    x = CASES[name]
    assert _same(_ref(monkeypatch, afib.afib_score, x, 500), _rs(afib.afib_score, x, 500))


def test_bad_sampling_rate_raises_value_error():
    with pytest.raises(ValueError):
        qrs.detect_qrs(_synth(), float("nan"))
    with pytest.raises(ValueError):
        afib.is_afib(_synth(), 0)


@pytest.mark.parametrize("fs", [500, 360, 250.0])
def test_divergent_inputs_give_no_beats(fs):
    for x in (CASES["flat"], CASES["zeros"], CASES["all_nan"]):
        assert qrs.detect_qrs(x, fs).size == 0
    w, on, off = qrs.measure_qrs_widths(CASES["all_nan"], fs, [10, 500], return_boundaries=True)
    assert np.all(w == 80.0)
