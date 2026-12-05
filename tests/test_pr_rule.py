"""PR-interval rule in report() and ragged-length encode() on the torch codec."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from openecg.report import report

from tests.test_report import FS, _synth_sinus

V7 = Path(__file__).resolve().parents[1] / "openecg/models/codec_v7.pt"


def test_avb_pr_rule_is_opt_in():
    sig, _ = _synth_sinus()                          # PR ~130 ms
    rep = report(sig, fs=FS, model="onnx")
    assert rep.rhythm["label"] == "sinus"
    assert "avb_by_pr" not in rep.flags and "prolonged_pr" not in rep.flags
    rep = report(sig, fs=FS, model="onnx", avb_pr_ms=210)
    assert rep.rhythm["label"] == "sinus"            # 130 ms < 210 ms
    rep = report(sig, fs=FS, model="onnx", avb_pr_ms=100)
    assert rep.rhythm["label"] == "avb" and rep.rhythm["source"] == "pr_rule"
    assert "avb_by_pr" in rep.flags


@pytest.mark.skipif(not V7.exists(), reason="codec_v7.pt not present")
def test_torch_encode_ragged_length_matches_padded():
    torch = pytest.importorskip("torch")
    import openecg
    m = openecg.load_codec(str(V7), device="cpu").eval()
    sig, n = _synth_sinus()
    sig = sig[:n - n % 10 + 5].astype(np.float32)    # not a multiple of the 10-sample patch
    c = openecg.encode(sig, fs=FS, model=m)
    assert c.n_samples == sig.size
    x = np.concatenate([openecg.rank_normalize(sig), np.zeros(5, np.float32)])
    with torch.no_grad():
        ref = m(torch.from_numpy(x)[None], torch.zeros(1, dtype=torch.long))[0]
    ref = ref[0].argmax(-1).numpy()[:sig.size]
    assert np.array_equal(c.frame, ref)
    assert (c.frame == 2).sum() > 0                  # QRS delineated, not all "other"
