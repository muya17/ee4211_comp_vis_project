#!/usr/bin/env bash
# Slurm watchdog: monitor a job, resubmit on failure/preemption, log everything.
#
# Usage:
#   bash hpc/cityu/watchdog.sh <JOB_ID> "<SUBMIT_CMD>" [MAX_RESUBMITS=3] [LOG_FILE]
#
# SUBMIT_CMD is run from the repo root and must print "submitted_job_id=<id>".
# The watchdog is meant to run inside tmux so it survives logout, e.g.:
#   tmux new-session -d -s wd_<JOB_ID> \
#     "bash hpc/cityu/watchdog.sh <JOB_ID> 'bash hpc/cityu/submit_x.sh' 3"
set -u

JOB_ID="${1:?usage: watchdog.sh JOB_ID SUBMIT_CMD [MAX_RESUBMITS] [LOG_FILE]}"
SUBMIT_CMD="${2:?submit command}"
MAX="${3:-3}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOG="${4:-$REPO/hpc/watchdog_${JOB_ID}.log}"

log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

log "watchdog start: job=$JOB_ID submit='$SUBMIT_CMD' max_resubmits=$MAX repo=$REPO"

resubmits=0
last_q=""
while true; do
  q=$(squeue -j "$JOB_ID" -h -o '%T' 2>/dev/null | grep -vE 'Last update|^$' | head -1)
  if [[ -n "$q" ]]; then
    if [[ "$q" != "$last_q" ]]; then
      log "job $JOB_ID state=$q"
      last_q="$q"
    fi
    sleep 180
    continue
  fi

  # not in queue: read final state (sacct can lag a few seconds)
  fin=""
  for _ in 1 2 3 4 5; do
    fin=$(sacct -j "$JOB_ID" -n -P -o State,ExitCode 2>/dev/null | awk -F'|' 'NR==1{print $1"|"$2}')
    [[ -n "$fin" && "$fin" != "|" ]] && break
    sleep 10
  done
  state="${fin%%|*}"; code="${fin##*|}"

  if [[ "$state" == "PENDING" || "$state" == "RUNNING" || "$state" == "CONFIGURING" || "$state" == "COMPLETING" ]]; then
    # not actually terminal (squeue lag right after resubmit); keep waiting
    sleep 60
    continue
  fi

  if [[ "$state" == "COMPLETED" ]]; then
    log "job $JOB_ID COMPLETED exit=$code"
    exit 0
  fi

  if (( resubmits >= MAX )); then
    log "job $JOB_ID ended ($state $code); max resubmits reached — giving up"
    exit 1
  fi

  resubmits=$((resubmits + 1))
  log "job $JOB_ID ended ($state $code) -> resubmit $resubmits/$MAX"
  new_id=$(cd "$REPO" && bash -c "$SUBMIT_CMD" 2>&1 | grep -oE 'submitted_job_id=[0-9]+' | cut -d= -f2 | head -1)
  if [[ -z "$new_id" ]]; then
    log "resubmit failed to return a job id — giving up"
    exit 1
  fi
  log "resubmitted as job $new_id"
  JOB_ID="$new_id"; last_q=""
  sleep 30
done
