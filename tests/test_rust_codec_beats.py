"""openecg._core.codec_classify_beats: codec_v7 beat types at given R peaks (Rust core)."""
import numpy as np
import pytest

from openecg import qrs

core = qrs._core
pytestmark = pytest.mark.skipif(core is None or not hasattr(core, "codec_classify_beats"),
                                reason="Rust core with the codec not built")


def _ecg(seconds, fs):
    t = np.arange(int(seconds * fs)) / fs
    ph = (t * 1.2) % 1.0
    return np.exp(-((ph - 0.3) / 0.012) ** 2) + 0.1 * np.sin(2 * np.pi * 0.3 * t)


def _call(x, fs, at, margin_s=1.0):
    b, r, q = core.codec_classify_beats(np.ascontiguousarray(x, "<f8").tobytes(), float(fs), list(at), margin_s)
    return (np.frombuffer(b, "<f8").reshape(-1, 6), np.frombuffer(r, "<f8").reshape(-1, 6), np.frombuffer(q, "<f8"))


def test_shapes_probabilities_and_out_of_range():
    fs = 250
    x = _ecg(60, fs)
    at = [int((k / 1.2 + 0.3 / 1.2) * fs) for k in range(60)] + [x.size + 10]
    b, r, q = _call(x, fs, at)
    assert b.shape == (61, 6) and r.shape == (61, 6) and q.shape == (61,)
    assert np.allclose(b[:-1].sum(1), 1.0) and np.allclose(r[:-1].sum(1), 1.0)
    assert np.isnan(b[-1]).all() and np.isnan(q[-1])


def test_order_and_margin():
    fs = 500
    x = _ecg(30, fs)
    at = list(range(400, x.size, 3001))
    b1, _, _ = _call(x, fs, at)
    b2, _, _ = _call(x, fs, at[::-1])
    assert np.array_equal(b1, b2[::-1])
    with pytest.raises(ValueError):
        _call(x, fs, at, margin_s=-1.0)


def test_stream_batch_types_every_beat():
    fs = 360
    x = _ecg(40, fs)
    rows = []
    for p in (dict(), dict(codec_batch_s=core.CODEC_BATCH_S)):
        s = core.QrsStream(float(fs), **p)
        out = []
        for i in range(0, x.size, fs):
            out += s.push(np.ascontiguousarray(x[i:i + fs], "<f8").tobytes())
        out += s.flush()
        rows.append(out)
    plain, typed = rows
    assert [r[0] for r in plain] == [r[0] for r in typed]
    assert all(r[9] == -1 for r in plain)
    assert all(r[9] in (1, 2, 3, 4, 5) and np.isfinite(r[8]) for r in typed)
    with pytest.raises(ValueError):
        core.QrsStream(float(fs), codec_batch_s=11.0)
