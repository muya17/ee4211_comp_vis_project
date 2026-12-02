#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOB_ID="$(sbatch --parsable "$SCRIPT_DIR/notebook_execute.slurm")"

echo "submitted_job_id=$JOB_ID"
echo "monitor: squeue -j $JOB_ID"
echo "account: sacct -j $JOB_ID --format=JobID,JobName,Partition,State,Elapsed,Timelimit,ExitCode"
