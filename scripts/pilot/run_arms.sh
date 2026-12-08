#!/usr/bin/env bash
# run_arms.sh -- run several fixed-LR NLP arms on one rented GPU.
#
# Usage (from the repo root on the instance):
#   TEMPLATE=benchmark/configs/strict_nlp_screen2.json \
#       scripts/pilot/run_arms.sh MAX_HOURS OPTIMIZER:LR [OPTIMIZER:LR ...]
#
# Arms are split over LANES (default 2) concurrent processes on the GPU.
# Writes shards/nlp_OPTIMIZER_lrLR/ under $WORK, results_arms.tgz and DONE.
# Same cost guards as run_shard.sh: a MAX_HOURS watchdog and a self-stop
# GRACE_S seconds after DONE.

set -uo pipefail

MAX_HOURS="${1:?usage: run_arms.sh MAX_HOURS OPTIMIZER:LR ...}"
shift
WORK="${WORK:-/workspace/pilot}"
GRACE_S="${GRACE_S:-2700}"
LANES="${LANES:-2}"
TEMPLATE="${TEMPLATE:-benchmark/configs/strict_nlp_screen2.json}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO}" || exit 1
mkdir -p "${WORK}/logs" "${WORK}/cfg" "${WORK}/shards"
exec > >(tee -a "${WORK}/logs/arms.log") 2>&1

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

echo "[$(date -u +%FT%TZ)] arms: $*; max ${MAX_HOURS}h; lanes ${LANES}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

python -m pip install -q -e ".[benchmark]" scipy matplotlib vastai \
    || { echo "pip failed"; touch "${WORK}/FAILED"; stop_self "pip failed"; exit 1; }
if [ ! -f "${WORK}/tinystories/export_manifest.json" ]; then
    python scripts/export_tinystories_jsonl.py --out-dir "${WORK}/tinystories" \
        > "${WORK}/logs/export.log" 2>&1 \
        || { echo "export failed"; touch "${WORK}/FAILED"; stop_self "export failed"; exit 1; }
fi

run_arm() {
    local opt="${1%%:*}" lr="${1##*:}" name="nlp_${1%%:*}_lr${1##*:}"
    python scripts/pilot/prepare_config.py --template "${TEMPLATE}" --optimizer "${opt}" \
        --fixed-lr "${lr}" --output-dir "${WORK}/shards/${name}" --data-root "${WORK}/data" \
        --tinystories-dir "${WORK}/tinystories" --out "${WORK}/cfg/${name}.json" || return 1
    python -m benchmark.fairbench --config "${WORK}/cfg/${name}.json" > "${WORK}/logs/${name}.log" 2>&1
    echo $? > "${WORK}/${name}.exit"
    echo "[$(date -u +%FT%TZ)] ${name} exit $(cat "${WORK}/${name}.exit")"
}

# Round-robin the arms over the lanes; each lane runs its arms in order.
ARMS=("$@")
for ((lane = 0; lane < LANES; lane++)); do
    (
        for ((i = lane; i < ${#ARMS[@]}; i += LANES)); do run_arm "${ARMS[i]}"; done
    ) &
done
wait_pids=$(jobs -p | tail -n "${LANES}")
for pid in ${wait_pids}; do wait "${pid}"; done

tar czf "${WORK}/results_arms.tgz" -C "${WORK}" shards logs cfg tinystories/export_manifest.json \
    $(cd "${WORK}" && ls ./*.exit)
touch "${WORK}/DONE"
echo "[$(date -u +%FT%TZ)] DONE"
sleep "${GRACE_S}"
stop_self "finished; grace period over"
