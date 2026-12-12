"""Write codec_v7's weights in the plain format the Rust core embeds (`openecg-core`, feature
`codec`), plus a parity fixture that the Rust tests compare against.

Format (little-endian): b"OECW" u32 version=1, u32 n_tensors, then per tensor
u16 name_len, name (utf-8), u8 ndim, u32 dims[ndim], f32 data (row-major).

    python scripts/export_codec_weights.py            # writes rust/crates/openecg-core/weights/
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))
OUT = ROOT / "rust" / "crates" / "openecg-core" / "weights"


def export(ckpt: str | None, out: Path) -> None:
    import openecg

    model = openecg.load_codec(ckpt)
    sd = {k: v.detach().cpu().numpy().astype("<f4") for k, v in model.state_dict().items()}
    sd.pop("head.weight", None)          # the per-patch head is unused by forward()
    sd.pop("head.bias", None)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "codec_v7.oecw", "wb") as f:
        f.write(b"OECW" + struct.pack("<II", 1, len(sd)))
        for name, a in sd.items():
            nb = name.encode()
            f.write(struct.pack("<H", len(nb)) + nb + struct.pack("<B", a.ndim))
            f.write(struct.pack(f"<{a.ndim}I", *a.shape))
            f.write(np.ascontiguousarray(a).tobytes())

    # Parity fixture: a synthetic 500 Hz ECG window and the model's frame/beat/rhythm logits.
    import torch
    from openecg.dsp import rank_normalize

    rng = np.random.default_rng(7)
    t = np.arange(5000) / 500
    ph = (t * 1.15) % 1
    x = (np.exp(-((ph - 0.30) / 0.012) ** 2) - 0.25 * np.exp(-((ph - 0.33) / 0.01) ** 2)
         + 0.15 * np.exp(-((ph - 0.12) / 0.03) ** 2) + 0.3 * np.exp(-((ph - 0.58) / 0.05) ** 2)
         + 0.02 * rng.standard_normal(t.size) + 0.1 * np.sin(2 * np.pi * 0.3 * t))
    xin = torch.from_numpy(rank_normalize(x)[None].astype(np.float32))
    with torch.no_grad():
        fr, be, rh = model(xin, torch.zeros(1, dtype=torch.long))
    with open(out / "codec_v7_fixture.bin", "wb") as f:   # Rust test: u32 n, x f64, frame/beat/rhythm f32 logits
        f.write(struct.pack("<I", x.size) + x.astype("<f8").tobytes())
        for a in (fr, be, rh):
            f.write(a[0].numpy().astype("<f4").tobytes())
    print(f"wrote {out / 'codec_v7.oecw'} ({(out / 'codec_v7.oecw').stat().st_size / 1e6:.1f} MB), {len(sd)} tensors")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    export(a.ckpt, a.out)
