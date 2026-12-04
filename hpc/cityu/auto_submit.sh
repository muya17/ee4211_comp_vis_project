#!/usr/bin/env bash
# Poll for a free Slurm submit slot, then submit and attach a watchdog.
#
# Usage: bash hpc/cityu/auto_submit.sh "<SUBMIT_CMD>" [INTERVAL_SECONDS]
#
# Intended to run inside tmux so it survives logout:
#   tmux new-session -d -s autosubmit \
#     "bash hpc/cityu/auto_submit.sh 'bash hpc/cityu/submit_notebook_execute.sh' 1800"
set -u

SUBMIT_CMD="${1:?usage: auto_submit.sh '<submit cmd>' [interval_seconds]}"
INTERVAL="${2:-1800}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOG="$REPO/hpc/auto_submit.log"

log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

log "auto_submit start: submit='$SUBMIT_CMD' interval=${INTERVAL}s"

nonqos_fails=0
while true; do
  out=$(cd "$REPO" && bash -c "$SUBMIT_CMD" 2>&1)
  id=$(echo "$out" | grep -oE 'submitted_job_id=[0-9]+' | cut -d= -f2 | head -1)
  if [[ -n "$id" ]]; then
    log "SUBMITTED job=$id"
    tmux kill-session -t "wd_$id" 2>/dev/null || true
    tmux new-session -d -s "wd_$id" "bash hpc/cityu/watchdog.sh $id '$SUBMIT_CMD' 3"
    log "watchdog attached (wd_$id)"
    echo "submitted_job_id=$id"
    exit 0
  fi

  if echo "$out" | grep -qiE 'QOSMaxSubmit|Job violates accounting/QOS|QOSMaxSubmitJobPerUserLimit'; then
    log "QOS submit limit hit; retry in ${INTERVAL}s"
    nonqos_fails=0
  else
    nonqos_fails=$((nonqos_fails + 1))
    log "submit failed (non-QOS, $nonqos_fails/3): $(echo "$out" | tail -2 | tr '\n' ' ')"
    if (( nonqos_fails >= 3 )); then
      log "giving up after 3 non-QOS failures"
      exit 1
    fi
  fi
  sleep "$INTERVAL"
done
