#!/bin/bash
# Stage 3 fine-tune jobs (kd_finetune.py). Needs KGPU_API_TOKEN. ~/files/openecg_teacher/{ft.tgz,pool/*.npz}
#   bash submit_ft.sh RUN_NAME "extra args"
set -euo pipefail
B=${KGPU_API_BASE:-https://api.kgpu.net/v1}
R=/root/files/openecg_teacher
run=$1; extra=${2:-}
cmd="set -e; mkdir -p /tmp/w/pool && cd /tmp/w && tar -oxzf $R/ft.tgz && cp $R/pool/*.npz pool/ \
&& mkdir -p $R/ft/$run && cp -n $R/ft/$run/last.pt /tmp/w/out_last.pt 2>/dev/null || true; mkdir -p out \
&& { [ -f out_last.pt ] && cp out_last.pt out/last.pt || true; } \
&& PYTHONPATH=/tmp/w:/tmp/w/opendsp python kd_finetune.py --ckpt openecg/models/codec_v6.pt --pool pool \
--vent rdb_vent.npz --ludb ludb_val.npz --out out $extra 2>&1 | grep -vi warn | tee out/train.log; cp out/* $R/ft/$run/"
python3 -c 'import json,sys; print(json.dumps({"name": sys.argv[1], "min_vram_gb": 24, "cpu": "8", "memory": "48Gi",
  "max_runtime_hours": 2, "requeue_on_timeout": True, "cmd": ["bash", "-c", sys.argv[2]]}))' "ft-$run" "$cmd" > /tmp/kgpu_ft.$$.json
curl -sS -X POST "$B/jobs" -H "Authorization: Bearer $KGPU_API_TOKEN" -H "Content-Type: application/json" -d @/tmp/kgpu_ft.$$.json \
  | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get("job_id"), d.get("name"), d.get("status"), d.get("error"), d.get("details"))'
rm -f /tmp/kgpu_ft.$$.json
