#!/usr/bin/env bash
# Two-way copy between Google Drive and the governor's local exchange folder.
# Run from a systemd timer (every 30-60 s) as the `governor` user.
#
# One-time setup:  rclone config   -> create a remote named "gdrive" (Google Drive)
#
# Direction matters (NEVER use destructive `rclone sync` across a shared folder):
#   proposals/ and logs/                    Drive -> workstation  (written by Colab)
#   approvals/, heartbeat, baseline_hash    workstation -> Drive  (written by governor)
set -euo pipefail

RUN_ID="${RUN_ID:-run-001}"
REMOTE_ROOT="${REMOTE_ROOT:-gdrive:prometheus}"
LOCAL_ROOT="${LOCAL_ROOT:-/var/lib/prometheus-governor/drive}"
REMOTE="${REMOTE:-${REMOTE_ROOT}/${RUN_ID}}"
LOCAL="${LOCAL:-${LOCAL_ROOT}/${RUN_ID}}"

mkdir -p "${LOCAL}/proposals" "${LOCAL}/approvals" "${LOCAL}/logs"

# Ensure remote subdirectories exist so initial copy never aborts under set -e.
for sub in proposals approvals logs; do
    rclone mkdir "${REMOTE}/${sub}"
done

# Pull Colab outputs -> workstation
rclone copy "${REMOTE}/proposals" "${LOCAL}/proposals" --checksum
rclone copy "${REMOTE}/logs"      "${LOCAL}/logs"      --checksum
# Pull optional Phase 1/2/3/4 telemetry & checkpoints for local Observatory (never touches approvals/heartbeat)
rclone copy "${REMOTE}" "${LOCAL}" --max-depth 1 \
    --include "checkpoint.json" \
    --include "audit_checkpoint.json" \
    --include "phase1_checkpoint.json" \
    --include "phase2_checkpoint.json" \
    --include "law_shift_benchmark.json" \
    --include "multigen_checkpoint.json" \
    --include "formalizer_report.json" \
    --include "scorecard.json" \
    --include "tier3_benchmark.json" \
    --include "multigen_replay.json" \
    --include "hegemon_multigen_checkpoint.json" \
    --include "hegemon_gauntlet.json" \
    --include "hegemon_learning_curve.json" \
    --include "vs_transformer_scorecard.json" \
    --include "g1_live_llm_scorecard_*.json" \
    --include "g1_live_llm_scorecard_*.md" \
    --include "arc_benchmark.json" \
    --include "arc_official_eval.json" \
    --include "arc_wake_sleep_curve.json" \
    --include "arc_governed_campaign.json" \
    --include "translation_benchmark.json" \
    --include "mundaneum_report.json" \
    --include "prover_*.json" \
    --include "bakeoff_*.json" \
    --include "memory_state.json" \
    --include "ashby_state.json" \
    --checksum

# Pull shared top-level bake-off & Lean 4 prover checkpoints from gdrive:prometheus/ (read-only telemetry)
rclone copy "${REMOTE_ROOT}" "${LOCAL_ROOT}" --max-depth 1 \
    --include "prover_*.json" \
    --include "bakeoff_*.json" \
    --checksum

# Push governor outputs -> Drive
rclone copy "${LOCAL}/approvals" "${REMOTE}/approvals" --checksum
if [[ -f "${LOCAL}/baseline_hash.txt" ]]; then
    rclone copyto "${LOCAL}/baseline_hash.txt" "${REMOTE}/baseline_hash.txt" --checksum
fi
if [[ -f "${LOCAL}/heartbeat.json" ]]; then
    rclone copyto "${LOCAL}/heartbeat.json" "${REMOTE}/heartbeat.json" --checksum
fi
if [[ -f "${LOCAL}/hegemon_run_spec.json" ]]; then
    rclone copyto "${LOCAL}/hegemon_run_spec.json" "${REMOTE}/hegemon_run_spec.json" --checksum
fi
