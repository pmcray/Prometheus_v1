#!/usr/bin/env bash
# Auditable workstation upgrade helper for the Prometheus v1 governor.
#
# Safely stages a local wheel into `/var/lib/prometheus-governor/wheels/`,
# installs it offline (`--no-deps --force-reinstall`) into the governor venv,
# optionally installs `deploy/rclone-sync.sh`, snapshots the previous state
# for rollback, restarts `prometheus-governor.service`, and runs read-only
# `prometheus-governor verify` on the active run exchange.
#
# Defaults to DRY-RUN mode; pass `--apply` to execute changes.
# Review carefully before running with `sudo`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

GOV_USER="${GOV_USER:-governor}"
GOV_GROUP="${GOV_GROUP:-governor}"
GOV_ROOT="${GOV_ROOT:-/var/lib/prometheus-governor}"
VENV="${VENV:-${GOV_ROOT}/venv}"
GOV_HOME="${GOV_HOME:-${GOV_ROOT}/home}"
RUN_ID="${RUN_ID:-run-001}"
EXCHANGE="${EXCHANGE:-${GOV_ROOT}/drive/${RUN_ID}}"
RCLONE_SRC="${RCLONE_SRC:-${REPO_ROOT}/deploy/rclone-sync.sh}"
RCLONE_DST="${RCLONE_DST:-${GOV_ROOT}/rclone-sync.sh}"
SERVICE_NAME="${SERVICE_NAME:-prometheus-governor.service}"

APPLY=0
SKIP_RCLONE=0
NO_RESTART=0
SKIP_VERIFY=0
WHEEL_PATH=""
ROLLBACK_DIR=""

usage() {
    cat <<EOF
Usage: sudo bash deploy/upgrade-governor.sh [OPTIONS]

Safely preview or apply an offline upgrade of the workstation governor venv
and rclone-sync.sh script. Dry-run is the default unless --apply is passed.

Options:
  --apply                 Execute the upgrade (default is dry-run preview)
  --dry-run               Preview planned actions and diffs without modifying anything
  --wheel PATH            Path to prometheus_v1-*.whl (default: newest in dist/)
  --run-id ID             Run ID for post-upgrade verify (default: ${RUN_ID})
  --skip-rclone           Do not update ${RCLONE_DST}
  --no-restart            Do not restart ${SERVICE_NAME}
  --skip-verify           Skip post-upgrade cryptographic verify check
  --rollback DIR          Restore rclone-sync.sh and prior wheel from a backup dir
  -h, --help              Show this help and exit
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --apply)       APPLY=1; shift ;;
        --dry-run)     APPLY=0; shift ;;
        --wheel)       WHEEL_PATH="$2"; shift 2 ;;
        --run-id)      RUN_ID="$2"; EXCHANGE="${GOV_ROOT}/drive/${RUN_ID}"; shift 2 ;;
        --skip-rclone) SKIP_RCLONE=1; shift ;;
        --no-restart)  NO_RESTART=1; shift ;;
        --skip-verify) SKIP_VERIFY=1; shift ;;
        --rollback)    ROLLBACK_DIR="$2"; shift 2 ;;
        -h|--help)     usage; exit 0 ;;
        *)             echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

pick_latest_wheel() {
    python3 - "${REPO_ROOT}/dist" <<'PY'
import pathlib, re, sys
dist = pathlib.Path(sys.argv[1])
wheels = list(dist.glob("prometheus_v1-*.whl"))
if not wheels:
    sys.exit(1)
def ver_key(p: pathlib.Path):
    m = re.search(r"prometheus_v1-(\d+)\.(\d+)\.(\d+)", p.name)
    return tuple(int(x) for x in m.groups()) if m else (0, 0, 0)
wheels.sort(key=ver_key)
print(wheels[-1])
PY
}

run_as_gov() {
    if [[ "$(id -un)" == "${GOV_USER}" ]]; then
        "$@"
    else
        sudo -u "${GOV_USER}" "$@"
    fi
}

if [[ -n "${ROLLBACK_DIR}" ]]; then
    echo "=== Prometheus v1 Governor Rollback ==="
    echo "  Mode        : $([[ ${APPLY} -eq 1 ]] && echo APPLY || echo DRY-RUN)"
    echo "  Backup dir  : ${ROLLBACK_DIR}"
    if [[ ! -d "${ROLLBACK_DIR}" ]]; then
        echo "ERROR: backup directory not found: ${ROLLBACK_DIR}" >&2
        exit 1
    fi
    PRIOR_WHL=""
    if [[ -f "${ROLLBACK_DIR}/prior_wheel_path.txt" ]]; then
        PRIOR_WHL="$(cat "${ROLLBACK_DIR}/prior_wheel_path.txt")"
    fi
    echo "  Prior wheel : ${PRIOR_WHL:-<none recorded>}"
    echo "  Prior rclone: $([[ -f "${ROLLBACK_DIR}/rclone-sync.sh" ]] && echo present || echo absent)"
    if [[ ${APPLY} -ne 1 ]]; then
        echo "Dry-run complete. Re-run with --rollback \"${ROLLBACK_DIR}\" --apply to restore."
        exit 0
    fi
    if [[ -n "${PRIOR_WHL}" && -f "${PRIOR_WHL}" ]]; then
        run_as_gov "${VENV}/bin/pip" install --no-deps --force-reinstall "${PRIOR_WHL}"
    else
        echo "WARNING: no cached prior wheel available to reinstall." >&2
    fi
    if [[ -f "${ROLLBACK_DIR}/rclone-sync.sh" ]]; then
        install -o "${GOV_USER}" -g "${GOV_GROUP}" -m 0750 "${ROLLBACK_DIR}/rclone-sync.sh" "${RCLONE_DST}"
    fi
    if [[ ${NO_RESTART} -ne 1 ]]; then
        systemctl restart "${SERVICE_NAME}"
        sleep 2
        systemctl is-active "${SERVICE_NAME}"
    fi
    echo "Rollback complete."
    exit 0
fi

if [[ -z "${WHEEL_PATH}" ]]; then
    if ! WHEEL_PATH="$(pick_latest_wheel)"; then
        echo "ERROR: no wheel found in ${REPO_ROOT}/dist; build one first (python -m build --wheel) or pass --wheel." >&2
        exit 1
    fi
fi
if [[ ! -f "${WHEEL_PATH}" ]]; then
    echo "ERROR: wheel not found: ${WHEEL_PATH}" >&2
    exit 1
fi
WHEEL_PATH="$(realpath "${WHEEL_PATH}")"
WHEEL_NAME="$(basename "${WHEEL_PATH}")"
WHEEL_SHA="$(sha256sum "${WHEEL_PATH}" | awk '{print $1}')"

CUR_VER="<unreadable>"
if [[ -x "${VENV}/bin/python" ]]; then
    CUR_VER="$(run_as_gov "${VENV}/bin/python" -c 'import prometheus; print(prometheus.__version__)' 2>/dev/null || echo "<unknown>")"
fi

echo "=== Prometheus v1 Workstation Governor Upgrade ==="
echo "  Mode            : $([[ ${APPLY} -eq 1 ]] && echo APPLY || echo DRY-RUN)"
echo "  Current version : ${CUR_VER}"
echo "  Target wheel    : ${WHEEL_PATH}"
echo "  Wheel SHA-256   : ${WHEEL_SHA}"
echo "  Governor venv   : ${VENV}"
echo "  Run exchange    : ${EXCHANGE}"
echo "  Update rclone   : $([[ ${SKIP_RCLONE} -eq 0 ]] && echo yes || echo no)"
echo "  Restart service : $([[ ${NO_RESTART} -eq 0 ]] && echo yes || echo no)"

RCLONE_CHANGED=0
if [[ ${SKIP_RCLONE} -eq 0 ]]; then
    echo ""
    echo "--- rclone-sync.sh diff ---"
    if [[ -f "${RCLONE_DST}" ]]; then
        if diff -u "${RCLONE_DST}" "${RCLONE_SRC}"; then
            echo "(no differences — deployed rclone-sync.sh already matches repo)"
        else
            RCLONE_CHANGED=1
        fi
    else
        echo "(destination ${RCLONE_DST} does not exist yet; will install)"
        RCLONE_CHANGED=1
    fi
fi

if [[ ${APPLY} -ne 1 ]]; then
    echo ""
    echo "Dry-run complete — no files or services were modified."
    echo "To apply, re-run with --apply."
    exit 0
fi

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
BACKUP_DIR="${GOV_ROOT}/backups/${STAMP}"
WHEELS_DIR="${GOV_ROOT}/wheels"
STAGED_WHEEL="${WHEELS_DIR}/${WHEEL_NAME}"

install -d -o "${GOV_USER}" -g "${GOV_GROUP}" -m 0750 "${BACKUP_DIR}" "${WHEELS_DIR}"

# Snapshot prior state for rollback
printf '%s\n' "${CUR_VER}" > "${BACKUP_DIR}/prior_version.txt"
if [[ -x "${VENV}/bin/pip" ]]; then
    run_as_gov "${VENV}/bin/pip" freeze > "${BACKUP_DIR}/pip_freeze.txt" || true
fi
if [[ -f "${RCLONE_DST}" ]]; then
    cp -p "${RCLONE_DST}" "${BACKUP_DIR}/rclone-sync.sh"
fi
if [[ "${CUR_VER}" != "<unknown>" && "${CUR_VER}" != "<unreadable>" ]]; then
    PRIOR_CACHED="${WHEELS_DIR}/prometheus_v1-${CUR_VER}-py3-none-any.whl"
    if [[ -f "${PRIOR_CACHED}" ]]; then
        printf '%s\n' "${PRIOR_CACHED}" > "${BACKUP_DIR}/prior_wheel_path.txt"
    fi
fi
chown -R "${GOV_USER}:${GOV_GROUP}" "${BACKUP_DIR}"

# Stage wheel into a governor-readable directory (so /home/pmc stays 0750)
install -o "${GOV_USER}" -g "${GOV_GROUP}" -m 0640 "${WHEEL_PATH}" "${STAGED_WHEEL}"

echo ""
echo "Installing ${WHEEL_NAME} offline into ${VENV}..."
run_as_gov "${VENV}/bin/pip" install --no-deps --force-reinstall "${STAGED_WHEEL}"
NEW_VER="$(run_as_gov "${VENV}/bin/python" -c 'import prometheus; print(prometheus.__version__)')"
echo "Installed version: ${NEW_VER}"

if [[ ${SKIP_RCLONE} -eq 0 && ${RCLONE_CHANGED} -eq 1 ]]; then
    echo "Installing updated ${RCLONE_DST}..."
    install -o "${GOV_USER}" -g "${GOV_GROUP}" -m 0750 "${RCLONE_SRC}" "${RCLONE_DST}"
fi

if [[ ${NO_RESTART} -ne 1 ]]; then
    echo "Restarting ${SERVICE_NAME}..."
    systemctl restart "${SERVICE_NAME}"
    sleep 2
    systemctl is-active "${SERVICE_NAME}"
fi

if [[ ${SKIP_VERIFY} -ne 1 && -d "${EXCHANGE}" ]]; then
    echo ""
    echo "Running read-only cryptographic audit verify on ${EXCHANGE}..."
    run_as_gov "${VENV}/bin/prometheus-governor" verify \
        --exchange "${EXCHANGE}" \
        --home "${GOV_HOME}" \
        --require-pubkey
fi

echo ""
echo "Upgrade complete (${CUR_VER} -> ${NEW_VER})."
echo "Backup saved at: ${BACKUP_DIR}"
echo "Rollback cmd   : sudo bash deploy/upgrade-governor.sh --rollback \"${BACKUP_DIR}\" --apply"
