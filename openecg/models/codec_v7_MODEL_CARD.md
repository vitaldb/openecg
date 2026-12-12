# openecg-codec v7: layered ECG codec (frame / beat / rhythm), teacher-distilled rhythm

codec_v7 is a small single-lead ECG **layered codec**. It takes a 500 Hz signal and returns
**three per-sample label channels** at the input's own resolution. Architecture and I/O are
identical to codec_v6 (1,159,572 params).

```
openecg.load_codec()  ->  frame[T], beat[T], rhythm[T]
```

| layer | classes (canonical index order) |
|-------|----------|
| **frame** | other, P, QRS, T |
| **beat**  | none, sinus, vpc, paced, fusion, unknown |
| **rhythm**| sinus, avb, paced, afib, bbb, ventricular |

> **v7 over v6: a cross-cohort RHYTHM upgrade by foundation-model distillation.**
> Two ECG foundation models were distilled into the 1.16M-param codec: CARMEN-Base (174M,
> our lab) and ECGFounder.
> - **External cohorts improve substantially.** Rhythm macro-F1 on PTB-XL rises
>   0.57 → 0.72 (id9) and 0.63 → 0.80 (fold10). CODE-test rises 0.767 → 0.786, with
>   bbb F1 0.51 → 0.83.
> - **Frame, beat and hospital rhythm hold.** Frame boundary-F1 is 0.855 → 0.854.
>   Beat VPC F1 is 0.929 → 0.948. lydus hospital rhythm macro-F1 is 0.797 → 0.796.
> - **AF on ambulatory patch ECG holds.** Hannun AUROC is 0.917 → 0.925.
> - **Default since openecg 0.12.0.** `openecg.load_codec()` (float32, torch) and
>   `openecg.load_codec_rust()` (int8, Rust core) load codec_v7. codec_v6 stays bundled.

## What changed
1. **Teachers.** We fit a linear probe on the frozen pooled features of each teacher, then
   ensemble them. The probe uses standardised multinomial logistic regression over
   sinus/avb/paced/afib/bbb, with C = 0.003 chosen by patient-grouped 5-fold CV.
   Soft labels are **out-of-fold**, so no window is taught by a probe that saw its own label.
   - CARMEN-Base: arXiv 2611.15004.
   - ECGFounder: NEJM AI 2025.
2. **Distillation fine-tune** of the full backbone (lr 1e-4 body / 1e-3 heads, 12 × 600
   steps, batch 48). The loss has four parts:
   - rhythm hard CE on window labels;
   - soft CE to the teacher probe (λ = 1);
   - self-distillation KL to frozen codec_v6 on the frame and beat heads (λ = 1) and on the
     rhythm head (λ = 0.3), so delineation, beat and ventricular behaviour are kept;
   - MIT-BIH AFDB/NSRDB **train-record** Holter windows (sinus/afib, 9.3K), mixed in at
     mass 0.5.

   Checkpoint selection used three gates:
   - LUDB boundary-F1 ≥ v6 − 0.005;
   - AFDB/NSRDB **val-record** macro-F1 ≥ v6 − 0.02;
   - best patient-held-out pool-val macro-F1 among epochs that pass both.
3. **No ventricular hard labels.** In the first attempt, Chapman VT windows were mixed in
   as hard labels. That taught the codec to call noisy ambulatory AF "ventricular":
   - Hannun AF AUROC fell 0.917 → 0.86;
   - 19 of 131 AF windows were called ventricular.

   Removing the VT hard labels and keeping v6's rhythm output via self-distillation fixed
   it (0 AF → ventricular). A ventricular logit bias (+3.75) was then chosen on
   VFDB/NSRDB/AFDB **val** records to restore ventricular sensitivity.

Training pool (labelled, 85K windows, lead II, 10 s; **no bench test record is in it**):
- PTB-XL train: `ecg_id % 10 ≤ 7` and `strat_fold ≠ 10`, 15.7K;
- lydus train: patient-disjoint from the lydus test set, 49.5K;
- CODE-15% part 0: 20.0K;
- AFDB/NSRDB train records for the Holter windows.

Build scripts are in `scripts/teacher_bench/`: `build_pool.py`, `fit_probes.py`,
`kd_finetune.py`, `build_holter.py`, `vent_bias.py`, `vent_eval.py`.

## Evaluation (held-out)
| metric | **codec_v7** | codec_v6 |
|---|---|---|
| frame boundary macro-F1 (LUDB val) | 0.854 | 0.855 |
| frame boundary macro-F1 (LUDB val, clean) | 0.867 | 0.867 |
| frame median timing | 11.0 ms | 11.1 ms |
| beat VPC F1 (MIT-BIH DS2) | **0.948** | 0.929 |
| rhythm macro-F1 (lydus hospital test) | 0.796 | 0.797 |
| ventricular AUROC / sensitivity (VFDB+NSRDB+AFDB **test** records) | 0.977 / 0.46 | 0.972 / 0.52 |
| sinus/afib windows called ventricular (same set, n = 1,702) | **0** | 3 |

### Single-lead rhythm bench (lead II, 10 s; 95% bootstrap CI, 500 resamples)
| cohort | metric | **codec_v7** | codec_v6 |
|---|---|---|---|
| CODE-test (Brazil, n = 818) | macro-F1 (sinus/avb/afib/bbb) | 0.786 [0.70–0.85] | 0.767 [0.70–0.82] |
| | bbb F1 / AUROC | **0.832 / 0.985** | 0.513 / 0.947 |
| | avb F1 / AUROC | 0.429 / 0.990 | **0.778** / 0.994 |
| PTB-XL `ecg_id % 10 == 9` | macro-F1 | **0.720** [0.68–0.76] | 0.571 [0.54–0.61] |
| | avb / bbb AUROC | **0.966 / 0.835** | 0.841 / 0.790 |
| PTB-XL strat_fold 10 | macro-F1 | **0.800** [0.76–0.83] | 0.630 [0.60–0.66] |
| | AF-vs-rest AUROC | **0.993** | 0.960 |
| lydus test (Korea, n = 22,229) | macro-F1 | 0.817 [0.80–0.83] | 0.819 [0.81–0.83] |
| Hannun 2019 test (Zio patch) | AF-vs-rest AUROC | 0.925 [0.90–0.95] | 0.917 [0.89–0.94] |
| VitalDB (intra-op) | AF-vs-rest AUROC | 0.993 | 0.988 |

The bench window scores use the mean per-sample softmax over the active region. The window
label is the mode of the per-sample argmax. The lydus bench uses the bench's own pipeline,
so it differs slightly from `scripts/eval_lydus_rhythm.py` in the table above.

## Limitations (read before use)
- **CODE-test 1st-degree AVB recall dropped** from 14/21 to 6/21; most misses are called
  sinus.
  - Ranking is intact (AUROC 0.990). The teacher probe has the same boundary (8/21).
  - The same change removed 77 of v6's 81 sinus → bbb false positives on CODE-test.
  - On PTB-XL and lydus, avb recall *rose*: PTB-XL avb F1 0.14 → 0.62, lydus avb recall
    0.78 → 0.87.
  - Per-class bias re-calibration on the (rare-class-enriched) training pool was tried and
    rejected: it cost lydus test macro-F1 0.796 → 0.766.
  - The CODE-test 1°AVB labels are correct but borderline. Their frame-head PR has a median
    of 206 ms (IQR about 190–230), against 145 ms for the sinus labels. v7 calls most of the
    200–230 ms cases sinus.
  - **Opt-in PR rule.** `openecg.report(sig, avb_pr_ms=200)` relabels a `sinus` call as
    `avb` when the frame-head PR exceeds 200 ms. That threshold is the guideline definition
    of 1°AVB (PR > 200 ms; AHA/ACCF/HRS 2009). PR is measured on the single input lead, not
    as the 12-lead global interval the standard assumes. Effect on rhythm macro-F1 with
    codec_v7:

    | cohort | v7 | + PR > 200 ms | + PR > 210 ms |
    |---|---|---|---|
    | CODE-test | 0.786 | **0.881** (avb 6 → 18/21; sinus → avb 1 → 4) | 0.883 (avb 15/21; sinus → avb 1) |
    | PTB-XL fold10 | **0.801** | 0.745 (sinus → avb 21 → 85) | 0.783 (sinus → avb 39) |
    | PTB-XL id9 | **0.720** | 0.697 | 0.719 |
    | lydus test | **0.817** | 0.806 | 0.818 |

    The gain depends on how a cohort codes 1°AVB. CODE-test's cardiologist labels follow the
    PR > 200 ms definition. PTB-XL and lydus leave many records with PR > 200 ms labelled
    sinus, so the rule is off by default. On the training pool, 2–5% of sinus windows have a
    measured PR > 200 ms, and 1–2.5% exceed 210 ms. `report()` always flags a measured
    PR > 200 ms as `prolonged_pr`.
- **lydus avb/bbb precision fell** (avb 0.74 → 0.66, bbb 0.64 → 0.57) while recall rose,
  so F1 is unchanged.
- **bbb is still the weakest class on hospital data.** v6's card called lead-II bbb a hard
  ceiling. The CODE-test (AUROC 0.947 → 0.985) and PTB-XL gains show the teacher moved part
  of it, but lydus bbb F1 is still 0.63.
- **`ventricular` sensitivity is 0.46 vs v6's 0.52** on held-out MIT-BIH VFDB records,
  with fewer false alarms. It is still untested on hospital data.
- **`paced`: use the rule-based spike detector** (`openecg.detect_pacings`), as with v6.
- The CODE-15% training part and CODE-test both come from the CODE/TNMG programme. We rely
  on the dataset authors' separation and did not re-verify patient overlap.
- CARMEN's pretraining used SNUH perioperative/ICU waveforms, which may overlap VitalDB.
  Treat the VitalDB number as possibly optimistic.
- The rhythm labels now include model-generated soft targets (teacher probes). The
  hard labels remain human-expert only.
- Single-lead, 500 Hz, 10 s windows.
- **Research/educational only. Not a medical device; not for diagnosis.**

## Provenance and licences of the teachers
- **CARMEN** (CArdio-Respiratory Multi-modal ENcoder): Lee C-H, …, Lee H-C, arXiv
  2611.15004. Code and weights are released under the PolyForm Noncommercial 1.0.0 licence.
  It was used here by its authors' lab as a distillation teacher.
- **ECGFounder**: Li J et al., NEJM AI 2025.
- No teacher weights or features are included in this package.

## Evaluation datasets
- **Hannun 2019 test set:** Hannun AY et al., *Nat Med* 2019;25:65–69, doi:10.1038/s41591-018-0268-3.
  This is the cardiologist-committee-annotated Zio test set (328 records). It was released
  publicly by the authors; only the training data is restricted. We report aggregate metrics
  only, and no Hannun signals or labels are redistributed here.

## Artifacts
| file | size | notes |
|------|------|-------|
| `codec_v7.pt` | 4.9 MB | torch checkpoint (`openecg.load_codec("…/codec_v7.pt")`) |
| `rust/crates/openecg-core/weights/codec_v7_int8.oecq` | 2.0 MB | int8, inside the Rust core; `openecg.load_codec_rust()` |

The original is the float32 checkpoint; the int8 file is made from it by the Rust core's
`Codec::quantize()` (a test checks that the shipped file matches). Weights are scaled per
output channel and activations per token. The tokenizer, attention, refine and heads stay
float32. Against the float32 checkpoint:

| | int8 (Rust core) | old int8 ONNX (removed) |
|---|---|---|
| fixture window: sample labels same / max frame-logit error | 0.9994 / 0.17 | 0.998 / 0.32 |
| MIT-BIH, 6 records × 2 min, `encode_stream` labels same (frame / beat / rhythm) | 0.997 / 0.999 / 0.996 | 0.965 / 0.990 / 0.994 |

The int8 ONNX graph (`codec_v7_int8.onnx`, onnxruntime) shipped up to openecg 0.12 and is
removed.

SHA-256:
- `codec_v7.pt`: `762de655366e6d5a58e03257a8874532b21734611a828e14581ae691a7d9366c`
- `codec_v7_int8.oecq`: `731688d57333b845c1cc8d59b257c29895eb5ef65916feb6221f262048583db7`

Rust core I/O (`openecg._core.codec_logits`): input a window of at most 5120 samples at
500 Hz (raw; rank-normalised inside). Outputs are frame `(n,4)`, beat `(n,6)` and rhythm
`(n,6)` float32 logits.
