#!/usr/bin/env bash
# run_shard.sh -- run one optimizer's strict NLP + ViT pilot shards on a rented GPU.
#
# Usage (from the repo root on the instance):
#   scripts/pilot/run_shard.sh OPTIMIZER [MAX_HOURS]
#
# Writes everything under $WORK (default /workspace/pilot):
#   shards/{nlp,vit}_OPTIMIZER/   strict run directories (merge with merge_shards.py)
#   logs/, *.exit, results_OPTIMIZER.tgz, and a DONE marker when finished.
#
# Cost guards (independent of whoever launched this):
#   - a watchdog stops the instance after MAX_HOURS (default 6);
#   - after DONE, the instance stops itself once GRACE_S (default 2700 s) has
#     passed, so a collector has time to copy results first.
# Stopping (not destroying) keeps the disk, so results are never lost.
# Self-stop uses Vast's per-instance CONTAINER_ID / CONTAINER_API_KEY.

set -uo pipefail

OPT="${1:?usage: run_shard.sh OPTIMIZER [MAX_HOURS]}"
MAX_HOURS="${2:-6}"
WORK="${WORK:-/workspace/pilot}"
GRACE_S="${GRACE_S:-2700}"
VIT_WORKERS="${VIT_WORKERS:-8}"
NLP_TEMPLATE="${NLP_TEMPLATE:-benchmark/configs/strict_nlp_pilot.json}"
SKIP_VIT="${SKIP_VIT:-0}"   # 1 = NLP only (e.g. the frozen NLP confirmation)
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO}" || exit 1
mkdir -p "${WORK}/logs" "${WORK}/cfg" "${WORK}/shards"
exec > >(tee -a "${WORK}/logs/shard.log") 2>&1

# SSH sessions do not inherit the container's Vast variables; read them from PID 1.
for var in CONTAINER_ID CONTAINER_API_KEY; do
    if [ -z "${!var:-}" ] && [ -r /proc/1/environ ]; then
        value="$(tr '\0' '\n' < /proc/1/environ | sed -n "s/^${var}=//p" | head -1)"
        [ -n "${value}" ] && export "${var}=${value}"
    fi
done

stop_self() {
    echo "[$(date -u +%FT%TZ)] stopping instance ${CONTAINER_ID:-?}: $1"
    if [ -n "${CONTAINER_ID:-}" ] && command -v vastai >/dev/null; then
        vastai stop instance "${CONTAINER_ID}" --api-key "${CONTAINER_API_KEY:-}"
    fi
}

( sleep $((MAX_HOURS * 3600)); touch "${WORK}/WATCHDOG"; stop_self "watchdog ${MAX_HOURS}h" ) &

echo "[$(date -u +%FT%TZ)] shard ${OPT} starting; max ${MAX_HOURS}h"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nproc

python -m pip install -q -e ".[benchmark]" timm scipy matplotlib vastai \
    || { echo "pip failed"; touch "${WORK}/FAILED"; stop_self "pip failed"; exit 1; }
python -c "import torch, torchvision, timm; print(torch.__version__, torchvision.__version__, timm.__version__)"

if [ ! -f "${WORK}/tinystories/export_manifest.json" ]; then
    python scripts/export_tinystories_jsonl.py --out-dir "${WORK}/tinystories" \
        > "${WORK}/logs/export.log" 2>&1 \
        || { echo "export failed"; touch "${WORK}/FAILED"; stop_self "export failed"; exit 1; }
fi
python scripts/pilot/prepare_config.py --template "${NLP_TEMPLATE}" \
    --optimizer "${OPT}" --output-dir "${WORK}/shards/nlp_${OPT}" --data-root "${WORK}/data" \
    --tinystories-dir "${WORK}/tinystories" --out "${WORK}/cfg/nlp.json"
python scripts/pilot/prepare_config.py --template benchmark/configs/strict_vit_pilot.json \
    --optimizer "${OPT}" --output-dir "${WORK}/shards/vit_${OPT}" --data-root "${WORK}/data" \
    --num-workers "${VIT_WORKERS}" --out "${WORK}/cfg/vit.json"

# NLP is GPU-bound, ViT mostly CPU-bound (224 px upscaling): run them together.
# NLP starts first; the CIFAR mirror is slow, so ViT waits for the download.
python -m benchmark.fairbench --config "${WORK}/cfg/nlp.json" > "${WORK}/logs/nlp.log" 2>&1 &
NLP_PID=$!
if [ "${SKIP_VIT}" = 1 ]; then
    wait "${NLP_PID}"; echo $? > "${WORK}/nlp.exit"; echo skipped > "${WORK}/vit.exit"
else
for attempt in 1 2 3; do
    python -c "from torchvision.datasets import CIFAR100 as C; C('${WORK}/data', train=True, download=True); C('${WORK}/data', train=False, download=True)" \
        > "${WORK}/logs/cifar.log" 2>&1 && break
    echo "CIFAR download attempt ${attempt} failed"; sleep 30
done
python -m benchmark.fairbench --config "${WORK}/cfg/vit.json" > "${WORK}/logs/vit.log" 2>&1 &
VIT_PID=$!
wait "${NLP_PID}"; echo $? > "${WORK}/nlp.exit"
wait "${VIT_PID}"; echo $? > "${WORK}/vit.exit"
fi
echo "[$(date -u +%FT%TZ)] nlp exit $(cat "${WORK}/nlp.exit"), vit exit $(cat "${WORK}/vit.exit")"

tar czf "${WORK}/results_${OPT}.tgz" -C "${WORK}" shards logs cfg nlp.exit vit.exit \
    tinystories/export_manifest.json
touch "${WORK}/DONE"
sleep "${GRACE_S}"
stop_self "finished; grace period over"
