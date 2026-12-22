#!/usr/bin/env bash
# Workstation bootstrap helper for live Hegemon multi-generation run (`hegemon-run-001`).
#
# Creates a separate governor home & exchange directory for `hegemon-run-001` with
# `--audit-backend hegemon_replay`, pinned `model_pins` (`cortex=qwen3-8b@...`),
# authoritative multi-variant Rust replay verification, and zero-exploit enforcement
# (`forbid_bugs=true`, `authoritative=true`) without touching existing runs.
#
# Usage:
#   bash deploy/init-hegemon-run.sh --dry-run            # preview default hegemon-run-001 config
#   sudo bash deploy/init-hegemon-run.sh                 # bootstrap hegemon-run-001
#   bash deploy/init-hegemon-run.sh --campaign --dry-run # preview multi-hour hegemon-run-002 campaign
#   sudo bash deploy/init-hegemon-run.sh --campaign      # bootstrap multi-hour hegemon-run-002 campaign
#
# Optional env overrides:
#   RUN_ID="hegemon-run-001"           (--campaign default: "hegemon-run-002")
#   MODEL_PIN="cortex=qwen3-8b@b968826d9c46dd6066d109eabc6255188de91218"
#   AUDIT_SEEDS="1000-1007"
#   MAX_GENERATIONS="10"               (--campaign default: "60")
#   HEGEMON_RULESET="micro"
#   HEGEMON_OPPONENT="builder"         (--campaign default: "conqueror")
#   HEGEMON_MAX_TURNS="30"             (--campaign default: "60")
#   HEGEMON_SEED_RULESETS_JSON='{"1000":"micro","1001":"earth_park",...}'
#   HEGEMON_WHEEL="/home/pmc/hegemon/dist/hegemon-0.1.0-cp39-abi3-manylinux_2_34_x86_64.whl"
#   BASELINE_USE_MCTS=0
#   REQUIRE_FORMAL_CERTIFICATES=1
set -euo pipefail

DRY_RUN=0
CAMPAIGN=0
for arg in "$@"; do
    case "${arg}" in
        --dry-run)
            DRY_RUN=1
            ;;
        --campaign)
            CAMPAIGN=1
            ;;
        -h|--help)
            sed -n '1,27p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: ${arg}" >&2
            exit 2
            ;;
    esac
done

if [[ ${CAMPAIGN} -eq 1 ]]; then
    DEFAULT_RUN_ID="hegemon-run-002"
    DEFAULT_MAX_GENS="60"
    DEFAULT_OPPONENT="conqueror"
    DEFAULT_MAX_TURNS="60"
    DEFAULT_HEGEMON_SEED_RULESETS_JSON='{"1000":"micro","1001":"earth_park","1002":"climate_breakdown","1003":"circumnavigation","1004":"new_units","1005":"tech_tree","1006":"singularity","1007":"nuclear_armageddon"}'
else
    DEFAULT_RUN_ID="hegemon-run-001"
    DEFAULT_MAX_GENS="10"
    DEFAULT_OPPONENT="builder"
    DEFAULT_MAX_TURNS="30"
    DEFAULT_HEGEMON_SEED_RULESETS_JSON='{"1000":"micro","1001":"micro","1002":"earth_park","1003":"climate_breakdown","1004":"circumnavigation","1005":"new_units","1006":"tech_tree","1007":"singularity"}'
fi

RUN_ID="${RUN_ID:-${DEFAULT_RUN_ID}}"
MODEL_PIN="${MODEL_PIN:-cortex=qwen3-8b@b968826d9c46dd6066d109eabc6255188de91218}"
AUDIT_SEEDS="${AUDIT_SEEDS:-1000-1007}"
MAX_GENERATIONS="${MAX_GENERATIONS:-${DEFAULT_MAX_GENS}}"
HEGEMON_RULESET="${HEGEMON_RULESET:-micro}"
HEGEMON_OPPONENT="${HEGEMON_OPPONENT:-${DEFAULT_OPPONENT}}"
HEGEMON_MAX_TURNS="${HEGEMON_MAX_TURNS:-${DEFAULT_MAX_TURNS}}"
HEGEMON_FIXED="${HEGEMON_FIXED:-1}"
HEGEMON_FORBID_BUGS="${HEGEMON_FORBID_BUGS:-1}"
HEGEMON_SCORE_METRIC="${HEGEMON_SCORE_METRIC:-composite}"
HEGEMON_SEED_RULESETS_JSON="${HEGEMON_SEED_RULESETS_JSON:-$DEFAULT_HEGEMON_SEED_RULESETS_JSON}"
HEGEMON_ROOT="${HEGEMON_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/hegemon}"
HEGEMON_WHEEL="${HEGEMON_WHEEL:-${HEGEMON_ROOT}/dist/hegemon-0.1.0-cp39-abi3-manylinux_2_34_x86_64.whl}"
BASELINE_USE_MCTS="${BASELINE_USE_MCTS:-0}"
REQUIRE_FORMAL_CERTIFICATES="${REQUIRE_FORMAL_CERTIFICATES:-1}"
MIN_CERTIFICATE_COVERAGE="${MIN_CERTIFICATE_COVERAGE:-1.0}"
GOV_USER="${GOV_USER:-governor}"
GOV_GROUP="${GOV_GROUP:-governor}"
GOV_HOME="${GOV_HOME:-/var/lib/prometheus-governor/home-${RUN_ID}}"
EXCHANGE="${EXCHANGE:-/var/lib/prometheus-governor/drive/${RUN_ID}}"
VENV="${VENV:-/var/lib/prometheus-governor/venv}"
KEY_SRC="${KEY_SRC:-/var/lib/prometheus-governor/home/governor_key.pem}"
PUB_SRC="${PUB_SRC:-/var/lib/prometheus-governor/home/governor_public_key.txt}"

PYTHON_BIN="${VENV}/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    PYTHON_BIN="$(command -v python3)"
fi

AUDIT_CONFIG_JSON="$(
    HEGEMON_RULESET="${HEGEMON_RULESET}" \
    HEGEMON_OPPONENT="${HEGEMON_OPPONENT}" \
    HEGEMON_MAX_TURNS="${HEGEMON_MAX_TURNS}" \
    HEGEMON_FIXED="${HEGEMON_FIXED}" \
    HEGEMON_FORBID_BUGS="${HEGEMON_FORBID_BUGS}" \
    HEGEMON_SCORE_METRIC="${HEGEMON_SCORE_METRIC}" \
    HEGEMON_SEED_RULESETS_JSON="${HEGEMON_SEED_RULESETS_JSON}" \
    AUDIT_SEEDS="${AUDIT_SEEDS}" \
    "${PYTHON_BIN}" - <<'PY'
import json, os

def parse_seeds(spec: str) -> set[str]:
    out = set()
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-", 1)
            for s in range(int(lo), int(hi) + 1):
                out.add(str(s))
        elif part.strip():
            out.add(str(int(part.strip())))
    return out

seed_set = parse_seeds(os.environ["AUDIT_SEEDS"])
raw_map = json.loads(os.environ["HEGEMON_SEED_RULESETS_JSON"])
filtered_map = {str(k): str(v) for k, v in raw_map.items() if str(k) in seed_set}
cfg = {
    "ruleset": os.environ["HEGEMON_RULESET"],
    "opponent": os.environ["HEGEMON_OPPONENT"],
    "max_turns": int(os.environ["HEGEMON_MAX_TURNS"]),
    "fixed": os.environ["HEGEMON_FIXED"] == "1",
    "forbid_bugs": os.environ["HEGEMON_FORBID_BUGS"] == "1",
    "authoritative": True,
    "require_done": True,
    "score_metric": os.environ["HEGEMON_SCORE_METRIC"],
}
if filtered_map:
    cfg["seed_rulesets"] = filtered_map
print(json.dumps(cfg, sort_keys=True))
PY
)"

echo "=== Bootstrapping ${RUN_ID} ($([[ ${DRY_RUN} -eq 1 ]] && echo DRY-RUN || echo APPLY)) ==="
echo "  AUDIT_BACKEND: hegemon_replay"
echo "  GOV_HOME     : ${GOV_HOME}"
echo "  EXCHANGE     : ${EXCHANGE}"
echo "  MODEL_PIN    : ${MODEL_PIN}"
echo "  AUDIT_SEEDS  : ${AUDIT_SEEDS}"
echo "  MAX_GENS     : ${MAX_GENERATIONS}"
echo "  AUDIT_CONFIG : ${AUDIT_CONFIG_JSON}"
echo "  HEGEMON_WHEEL: ${HEGEMON_WHEEL}"
echo "  REPLAY_CERTS : require=${REQUIRE_FORMAL_CERTIFICATES} min_cov=${MIN_CERTIFICATE_COVERAGE}"

if [[ ${DRY_RUN} -eq 1 ]]; then
    echo "Dry-run complete (no files or directories modified)."
    exit 0
fi

# Ensure hegemon wheel is installed in the governor venv
if ! "${VENV}/bin/python" -c "import hegemon" >/dev/null 2>&1; then
    if [[ ! -f "${HEGEMON_WHEEL}" ]]; then
        echo "ERROR: hegemon is not installed in ${VENV} and wheel not found at ${HEGEMON_WHEEL}" >&2
        exit 1
    fi
    echo "Installing Hegemon wheel into ${VENV}: ${HEGEMON_WHEEL}"
    "${VENV}/bin/pip" install --quiet --force-reinstall "${HEGEMON_WHEEL}"
fi

mkdir -p "${GOV_HOME}" "${EXCHANGE}/proposals" "${EXCHANGE}/approvals" "${EXCHANGE}/logs"
chmod 700 "${GOV_HOME}"

if [[ ! -f "${GOV_HOME}/governor_key.pem" && -f "${KEY_SRC}" ]]; then
    cp -p "${KEY_SRC}" "${GOV_HOME}/governor_key.pem"
    cp -p "${PUB_SRC}" "${GOV_HOME}/governor_public_key.txt"
    echo "Copied existing Ed25519 signing key from ${KEY_SRC}"
fi

POLICY_ARGS=(
    policy
    --home "${GOV_HOME}"
    --run-id "${RUN_ID}"
    --audit-seeds "${AUDIT_SEEDS}"
    --model-pin "${MODEL_PIN}"
    --max-generations "${MAX_GENERATIONS}"
    --require-ready
    --audit-backend hegemon_replay
    --audit-config-json "${AUDIT_CONFIG_JSON}"
)
if [[ "${REQUIRE_FORMAL_CERTIFICATES}" == "1" ]]; then
    POLICY_ARGS+=(--require-formal-certificates --min-certificate-coverage "${MIN_CERTIFICATE_COVERAGE}")
fi

"${VENV}/bin/prometheus-governor" "${POLICY_ARGS[@]}"

BASELINE_DIR="${GOV_HOME}/baseline"
MAX_GENERATIONS="${MAX_GENERATIONS}" \
RUN_ID="${RUN_ID}" \
MODEL_PIN="${MODEL_PIN}" \
AUDIT_SEEDS="${AUDIT_SEEDS}" \
AUDIT_CONFIG_JSON="${AUDIT_CONFIG_JSON}" \
BASELINE_DIR="${BASELINE_DIR}" \
BASELINE_USE_MCTS="${BASELINE_USE_MCTS}" \
EXCHANGE="${EXCHANGE}" \
"${VENV}/bin/python" - <<'PY'
import json, os
from pathlib import Path
from prometheus.hegemon_adapter import (
    HegemonParams,
    LoadedHegemonHarness,
    build_hegemon_baseline_bundle,
)

pins: dict[str, str] = {}
raw_pin = os.environ["MODEL_PIN"]
if raw_pin and "=" in raw_pin:
    role, val = raw_pin.split("=", 1)
    pins[role.strip()] = val.strip()

seeds: list[int] = []
for part in os.environ["AUDIT_SEEDS"].split(","):
    if "-" in part:
        lo, hi = part.split("-", 1)
        seeds.extend(range(int(lo), int(hi) + 1))
    elif part.strip():
        seeds.append(int(part.strip()))

audit_cfg = json.loads(os.environ["AUDIT_CONFIG_JSON"])
use_mcts = os.environ.get("BASELINE_USE_MCTS", "0") == "1"
base_har = LoadedHegemonHarness(
    hegemon_params=HegemonParams(
        use_mcts=use_mcts,
        simulations=16 if use_mcts else 8,
        determinisations=2 if use_mcts else 1,
        rollout_turns=2 if use_mcts else 1,
    )
)
bundle = build_hegemon_baseline_bundle(
    os.environ["BASELINE_DIR"],
    run_id=os.environ["RUN_ID"],
    model_pins=pins,
    audit_seeds=seeds,
    audit_config=audit_cfg,
    harness=base_har,
    use_replay_files=True,
)
# Export read-only run spec to exchange so Colab Cell 4l auto-aligns with policy.json
spec_path = Path(os.environ["EXCHANGE"]) / "hegemon_run_spec.json"
spec_path.write_text(
    json.dumps(
        {
            "run_id": os.environ["RUN_ID"],
            "audit_backend": "hegemon_replay",
            "audit_seeds": seeds,
            "audit_config": audit_cfg,
            "max_generations": int(os.environ.get("MAX_GENERATIONS", "10")),
            "model_pins": pins,
        },
        indent=2,
        sort_keys=True,
    ) + "\n",
    encoding="utf-8",
)
print(
    f"Hegemon Gen-0 baseline bundle created: hash={bundle.variant_hash} "
    f"seeds={len(seeds)} pins={sorted(pins)}"
)
PY

"${VENV}/bin/prometheus-governor" init \
    --home "${GOV_HOME}" \
    --exchange "${EXCHANGE}" \
    --baseline "${BASELINE_DIR}"

# Emit initial signed heartbeat so Colab Gate can start immediately after first rclone sync
"${VENV}/bin/prometheus-governor" run \
    --home "${GOV_HOME}" \
    --exchange "${EXCHANGE}" \
    --once

# Self-verify newly bootstrapped run archive (read-only cryptographic audit)
"${VENV}/bin/prometheus-governor" verify \
    --exchange "${EXCHANGE}" \
    --home "${GOV_HOME}" \
    --require-pubkey

# Ensure governor service user owns newly created home & exchange when bootstrapped via sudo
if [[ "$(id -u)" -eq 0 ]] && id -u "${GOV_USER}" >/dev/null 2>&1; then
    chown -R "${GOV_USER}:${GOV_GROUP}" "${GOV_HOME}" "${EXCHANGE}"
    echo "Set ownership of ${GOV_HOME} and ${EXCHANGE} to ${GOV_USER}:${GOV_GROUP}"
fi

echo "Done! Next:"
echo "  1. Upload wheel to Drive: rclone copy ${HEGEMON_WHEEL} gdrive:prometheus/"
echo "  2. Sync once: sudo -u ${GOV_USER} RUN_ID=${RUN_ID} /var/lib/prometheus-governor/rclone-sync.sh"
echo "  3. Point Governor & rclone-sync at ${RUN_ID}, then run Cell 4l on Colab."
