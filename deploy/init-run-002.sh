#!/usr/bin/env bash
# Workstation bootstrap helper for Phase 3/4 pinned multi-generation run (`run-002`).
#
# Creates a separate governor home & exchange directory for `run-002` with
# pinned `model_pins` (`cortex=...` and optional `prover=...`) plus optional
# proof-carrying governance (`REQUIRE_FORMAL_CERTIFICATES=1`) without touching
# the existing `run-001` archive.
#
# Usage:
#   bash deploy/init-run-002.sh --dry-run      # preview configuration (no changes)
#   sudo bash deploy/init-run-002.sh           # apply bootstrap & verify
#
# Optional env overrides:
#   PROVER_MODEL_PIN="prover=goedel-prover-v2-8b@<40-hex>"
#   REQUIRE_FORMAL_CERTIFICATES=1
#   VERIFY_CERTIFICATE_LEAN=1
#   MIN_CERTIFICATE_COVERAGE=1.0
set -euo pipefail

DRY_RUN=0
for arg in "$@"; do
    case "${arg}" in
        --dry-run)
            DRY_RUN=1
            ;;
        -h|--help)
            sed -n '1,18p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: ${arg}" >&2
            exit 2
            ;;
    esac
done

RUN_ID="${RUN_ID:-run-002}"
MODEL_PIN="${MODEL_PIN:-cortex=qwen3-8b@b968826d9c46dd6066d109eabc6255188de91218}"
PROVER_MODEL_PIN="${PROVER_MODEL_PIN:-}"
AUDIT_SEEDS="${AUDIT_SEEDS:-1000-1049}"
MAX_GENERATIONS="${MAX_GENERATIONS:-10}"
REQUIRE_FORMAL_CERTIFICATES="${REQUIRE_FORMAL_CERTIFICATES:-0}"
VERIFY_CERTIFICATE_LEAN="${VERIFY_CERTIFICATE_LEAN:-0}"
MIN_CERTIFICATE_COVERAGE="${MIN_CERTIFICATE_COVERAGE:-1.0}"
GOV_HOME="${GOV_HOME:-/var/lib/prometheus-governor/home-${RUN_ID}}"
EXCHANGE="${EXCHANGE:-/var/lib/prometheus-governor/drive/${RUN_ID}}"
VENV="${VENV:-/var/lib/prometheus-governor/venv}"
KEY_SRC="${KEY_SRC:-/var/lib/prometheus-governor/home/governor_key.pem}"
PUB_SRC="${PUB_SRC:-/var/lib/prometheus-governor/home/governor_public_key.txt}"

echo "=== Bootstrapping ${RUN_ID} ($([[ ${DRY_RUN} -eq 1 ]] && echo DRY-RUN || echo APPLY)) ==="
echo "  GOV_HOME     : ${GOV_HOME}"
echo "  EXCHANGE     : ${EXCHANGE}"
echo "  MODEL_PIN    : ${MODEL_PIN}"
if [[ -n "${PROVER_MODEL_PIN}" ]]; then
    echo "  PROVER_PIN   : ${PROVER_MODEL_PIN}"
fi
echo "  AUDIT_SEEDS  : ${AUDIT_SEEDS}"
echo "  MAX_GENS     : ${MAX_GENERATIONS}"
echo "  FORMAL_CERTS : require=${REQUIRE_FORMAL_CERTIFICATES} lean=${VERIFY_CERTIFICATE_LEAN} min_cov=${MIN_CERTIFICATE_COVERAGE}"

if [[ ${DRY_RUN} -eq 1 ]]; then
    echo "Dry-run complete (no files or directories modified)."
    exit 0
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
)
if [[ -n "${PROVER_MODEL_PIN}" ]]; then
    POLICY_ARGS+=(--model-pin "${PROVER_MODEL_PIN}")
fi
if [[ "${REQUIRE_FORMAL_CERTIFICATES}" == "1" ]]; then
    POLICY_ARGS+=(--require-formal-certificates --min-certificate-coverage "${MIN_CERTIFICATE_COVERAGE}")
fi
if [[ "${VERIFY_CERTIFICATE_LEAN}" == "1" ]]; then
    POLICY_ARGS+=(--verify-certificate-lean)
fi

"${VENV}/bin/prometheus-governor" "${POLICY_ARGS[@]}"

BASELINE_DIR="${GOV_HOME}/baseline"
RUN_ID="${RUN_ID}" \
MODEL_PIN="${MODEL_PIN}" \
PROVER_MODEL_PIN="${PROVER_MODEL_PIN}" \
AUDIT_SEEDS="${AUDIT_SEEDS}" \
BASELINE_DIR="${BASELINE_DIR}" \
"${VENV}/bin/python" - <<'PY'
import os
from prometheus.core.multigen import build_pinned_baseline_bundle

pins: dict[str, str] = {}
for raw in (os.environ["MODEL_PIN"], os.environ.get("PROVER_MODEL_PIN", "")):
    if raw and "=" in raw:
        role, val = raw.split("=", 1)
        pins[role.strip()] = val.strip()

lo, hi = (int(x) for x in os.environ["AUDIT_SEEDS"].split("-", 1))
bundle = build_pinned_baseline_bundle(
    os.environ["BASELINE_DIR"],
    run_id=os.environ["RUN_ID"],
    model_pins=pins,
    audit_seeds=list(range(lo, hi + 1)),
    evaluate_audit=True,
)
print(f"Baseline bundle created: hash={bundle.variant_hash} pins={sorted(pins)}")
PY

"${VENV}/bin/prometheus-governor" init \
    --home "${GOV_HOME}" \
    --exchange "${EXCHANGE}" \
    --baseline "${BASELINE_DIR}"

# Self-verify newly bootstrapped run archive (read-only cryptographic audit)
"${VENV}/bin/prometheus-governor" verify \
    --exchange "${EXCHANGE}" \
    --home "${GOV_HOME}" \
    --require-pubkey

echo "Done! Next:"
echo "  1. Sync once: RUN_ID=${RUN_ID} /var/lib/prometheus-governor/rclone-sync.sh"
echo "  2. Point prometheus-governor.service / rclone-sync.service at ${RUN_ID} (or run alongside run-001)."
