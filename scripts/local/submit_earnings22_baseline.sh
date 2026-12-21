#!/usr/bin/env bash

# Submit the 3 Whisper baseline ASR jobs (no_prompt, oracle, random) on Earnings-22.
# Single SSH session with one heredoc; sleep between submissions.
# Prints the 3 jobids.

set -euo pipefail

REMOTE_HOST="${REMOTE_HOST:-cluster}"
REMOTE_ROOT="${REMOTE_ROOT:-$HOME/ASR-Keyword-boosting}"
REMOTE_SCRIPTS="${REMOTE_ROOT}/scripts/slurm/keyword_biasing"

ssh "${REMOTE_HOST}" bash -s <<EOF
set -euo pipefail
echo "=== submitting no_prompt ==="
JOB_NO_PROMPT=\$(sbatch --parsable "${REMOTE_SCRIPTS}/asr_whisper_no_prompt_earnings22_wcss.sh")
echo "jobid (no_prompt): \${JOB_NO_PROMPT}"
sleep 3

echo "=== submitting oracle ==="
JOB_ORACLE=\$(sbatch --parsable "${REMOTE_SCRIPTS}/asr_whisper_oracle_earnings22_wcss.sh")
echo "jobid (oracle):    \${JOB_ORACLE}"
sleep 3

echo "=== submitting random ==="
JOB_RANDOM=\$(sbatch --parsable "${REMOTE_SCRIPTS}/asr_whisper_random_earnings22_wcss.sh")
echo "jobid (random):    \${JOB_RANDOM}"
sleep 3

echo ""
echo "=== summary ==="
echo "no_prompt: \${JOB_NO_PROMPT}"
echo "oracle:    \${JOB_ORACLE}"
echo "random:    \${JOB_RANDOM}"

echo ""
echo "=== current queue ==="
squeue --me --format='%.10i %.30j %.8T %.10M %.6D %R'
EOF
