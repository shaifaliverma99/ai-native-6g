#!/usr/bin/env bash
# Start the AI-Native 6G Network Control Center.
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8501}"
ADDRESS="${ADDRESS:-0.0.0.0}"   # 0.0.0.0 = reachable from other machines; set to 127.0.0.1 to restrict
PY="${PYTHON:-python3}"

echo "== checking dependencies =="
$PY - <<'EOF'
import importlib, sys
missing=[m for m in ['streamlit','plotly','pandas','numpy','torch'] if not importlib.util.find_spec(m)]
if missing:
    print('MISSING:', ', '.join(missing))
    print('Install with: pip install -r requirements-b200.txt -r requirements-dashboard.txt')
    sys.exit(1)
import torch
print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(),
      '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')
EOF

echo "== checking dataset =="
if ! ls data/raw/augmented_dataset_ready.csv >/dev/null 2>&1; then
  echo "Dataset missing. Fetching it now..."
  $PY scripts/download_datasets.py --dataset zenodo
fi

if [ ! -f results/table3_baselines.csv ]; then
  echo "NOTE: experiment tables not found. Pages 9-12 will show 'not executed yet'."
  echo "      Run: $PY experiments/run_all.py --stage all"
fi

echo "== starting dashboard on ${ADDRESS}:${PORT} =="
echo "   local:   http://localhost:${PORT}"
for ip in $(hostname -I 2>/dev/null); do case "$ip" in *:*) ;; *) echo "   network: http://${ip}:${PORT}";; esac; done
exec $PY -m streamlit run dashboard/app.py \
  --server.port "$PORT" --server.address "$ADDRESS" \
  --server.headless true --browser.gatherUsageStats false
