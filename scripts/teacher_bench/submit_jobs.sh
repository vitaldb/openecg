#!/bin/bash
# Submit one kgpu batch job per teacher. Needs KGPU_API_TOKEN (set -a; . ~/config/secrets.env; set +a).
# Files expected under ~/files/openecg_teacher/: code.tgz, win/<dataset>.npz, carmen-base.pt
set -euo pipefail
B=${KGPU_API_BASE:-https://api.kgpu.net/v1}
R=/root/files/openecg_teacher
PRE="set -e; mkdir -p /tmp/w/win && cd /tmp/w && tar -oxzf $R/code.tgz && cp $R/win/*.npz win/ && pip install -q einops"
POST="mkdir -p $R/raw && cp raw/*.npz $R/raw/"

submit() {  # name teacher-args models-json
  local body
  body=$(python3 -c 'import json,sys; print(json.dumps({"name": sys.argv[1], "min_vram_gb": 24, "cpu": "8", "memory": "32Gi",
    "models": json.loads(sys.argv[3]), "max_runtime_hours": 2,
    "cmd": ["bash", "-c", sys.argv[2]]}))' "$1" "$PRE && python score_teacher.py $2 --win-dir win --out-dir raw && $POST" "$3")
  curl -sS -X POST "$B/jobs" -H "Authorization: Bearer $KGPU_API_TOKEN" -H "Content-Type: application/json" -d "$body"
  echo
}

for t in "$@"; do
  case $t in
    ecgfounder1) submit tb-ecgfounder1 "--teacher ecgfounder1" '["PKUDigitalHealth/ECGFounder"]' ;;
    carmen-base) submit tb-carmen-base "--teacher carmen-base --carmen-ckpt $R/carmen-base.pt --carmen-head carmen_base_mimic17_head.npz" 'null' ;;
  esac
done
