"""Compact AUROC / F1 table from one or more bench metrics.json files (aggregates only)."""
import json, sys
rows = [r for p in sys.argv[1:] for r in json.load(open(p))]
seen, out = set(), {}
for r in rows:
    k = (r["model"], r["dataset"], r["task"], r.get("class"))
    if k in seen: continue
    seen.add(k); out[k] = r
ds = ["code_test", "ptbxl_id9", "ptbxl_fold10", "hannun2019_test", "lydus", "vitaldb"]
models = sorted({k[0] for k in out if not (k[0].startswith("cardiologist_rev") or k[0] == "is_afib")}, key=lambda m: (not m.startswith("codec"), m))
def g(m, d, t, c, f):
    r = out.get((m, d, t, c)); v = r and r.get(f)
    return "  -  " if v is None else f"{(v[0] if isinstance(v, list) else v):.3f}"
for title, t, c, f in [("Task A macro-F1", "A_4class_rhythm", "macro", "f1"),
                       ("AUROC afib (Task A)", "A_4class_rhythm", "afib", "auroc"),
                       ("AUROC avb", "A_4class_rhythm", "avb", "auroc"),
                       ("AUROC bbb", "A_4class_rhythm", "bbb", "auroc"),
                       ("AUROC sinus", "A_4class_rhythm", "sinus", "auroc"), ("Task B AF AUROC", "B_af_detection", "afib", "auroc")]:
    print(f"\n{title}\n{'model':14s}" + "".join(f"{d[:12]:>13s}" for d in ds))
    for m in models:
        print(f"{m:14s}" + "".join(f"{g(m, d, t, c, f):>13s}" for d in ds))
