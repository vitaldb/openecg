#!/bin/bash
# Score the teachers on the training pool: one kgpu job per (teacher, pool source), run in parallel.
# Needs KGPU_API_TOKEN. Files under ~/files/openecg_teacher/: code.tgz, carmen-base.pt, pool/<src>.npz
#   bash submit_pool.sh ptbxl_train lydus_train code15_p0
set -euo pipefail
B=${KGPU_API_BASE:-https://api.kgpu.net/v1}
R=/root/files/openecg_teacher
SCALE="--carmen-scale lydus_train=0.141"        # lydus is per-record z-scored (same factor as the bench)

submit() {  # name src teacher-args models-json
  local cmd="set -e; mkdir -p /tmp/w/win && cd /tmp/w && tar -oxzf $R/code.tgz && cp $R/pool/$2.npz win/ \
&& pip install -q einops && python score_teacher.py $3 --win-dir win --out-dir raw \
&& mkdir -p $R/pool_raw && cp raw/*.npz $R/pool_raw/"
  python3 -c 'import json,sys; print(json.dumps({"name": sys.argv[1], "min_vram_gb": 24, "cpu": "8", "memory": "48Gi",
    "models": json.loads(sys.argv[3]), "max_runtime_hours": 2, "cmd": ["bash", "-c", sys.argv[2]]}))' \
    "$1" "$cmd" "$4" > /tmp/kgpu_body.$$.json
  curl -sS -X POST "$B/jobs" -H "Authorization: Bearer $KGPU_API_TOKEN" -H "Content-Type: application/json" \
    -d @/tmp/kgpu_body.$$.json; echo; rm -f /tmp/kgpu_body.$$.json
}

for s in "$@"; do
  [ "${ONLY:-ef}" = cb ] || submit "tp-ef-${s//_/-}" "$s" "--teacher ecgfounder1" '["PKUDigitalHealth/ECGFounder"]'
  [ "${ONLY:-cb}" = ef ] || submit "tp-cb-${s//_/-}" "$s" "--teacher carmen-base --carmen-ckpt $R/carmen-base.pt --carmen-head carmen_base_mimic17_head.npz $SCALE" 'null'
done
