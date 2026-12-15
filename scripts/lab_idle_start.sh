#!/usr/bin/env bash
# Start the lab queue runner once production has been idle for MINUTES consecutive minutes
# (default 10), so a window never takes the cluster between an agent's requests.
#
# usage: scripts/lab_idle_start.sh [MINUTES] [LOG_NAME]
#
# A minute is idle when production's /metrics shows no running or waiting request and its
# finished-request counter has not moved since the previous minute. Then the runner starts
# (`queue run`, which itself refuses a busy cluster); the watcher exits once a window is held.
set -uo pipefail
need=${1:-10}
log_name=${2:-queue-lab}
if ! [[ "$need" =~ ^[1-9][0-9]*$ ]]; then
  echo "invalid idle minutes: $need (expected positive integer)" >&2
  exit 2
fi
if ! [[ "$log_name" =~ ^[A-Za-z0-9._-]+$ ]] || [[ "$log_name" == *..* ]]; then
  echo "invalid log name: $log_name" >&2
  exit 2
fi
repo=$(cd "$(dirname "$0")/.." && pwd)
metrics_url="${SPARK_METRICS_URL:-http://127.0.0.1:8000/metrics}"
hold_file="${SPARK_HOLD_FILE:-$HOME/spark-hold.json}"
poll_sleep="${SPARK_IDLE_SLEEP:-60}"
launch_wait="${SPARK_LAUNCH_WAIT:-90}"
max_polls="${SPARK_IDLE_MAX_POLLS:-0}"
idle=0
polls=0
last=""
say() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
has_metric() { awk -v name="$1" '$1 ~ "^"name"({|$)" {found=1; exit} END {exit !found}' <<<"$metrics"; }
sum() { awk -v name="$1" '$1 ~ "^"name"({|$)" {s += $2} END {printf "%d", s}' <<<"$metrics"; }

while true; do
  if [ -e "$hold_file" ]; then say "a window is held; watcher done"; exit 0; fi
  metrics=$(curl -fsS -m 10 "$metrics_url" 2>/dev/null || true)
  if [ -z "$metrics" ] \
    || ! has_metric vllm:num_requests_running \
    || ! has_metric vllm:num_requests_waiting \
    || ! has_metric vllm:request_success_total; then
    idle=0
    last=""
    say "metrics unavailable or incomplete; idle_minutes=0"
  else
    running=$(sum vllm:num_requests_running)
    waiting=$(sum vllm:num_requests_waiting)
    finished=$(sum vllm:request_success_total)
    if [ "$running" = 0 ] && [ "$waiting" = 0 ] && [ "$finished" = "$last" ]; then
      idle=$((idle + 1))
    else
      idle=0
    fi
    last=$finished
    say "running=$running waiting=$waiting finished=$finished idle_minutes=$idle"
  fi
  if [ "$idle" -ge "$need" ]; then
    say "idle for $need minutes; starting the queue runner"
    mkdir -p "$repo/results/private/lab"
    (cd "$repo" && setsid -f bash -c \
      'python3 scripts/lab.py queue run --production-config config/cluster.json >> "results/private/lab/$1.log" 2>&1' \
      _ "$log_name" < /dev/null > /dev/null 2>&1)
    if [ "$launch_wait" != 0 ]; then sleep "$launch_wait"; fi
    if [ -e "$hold_file" ]; then say "window open"; exit 0; fi
    idle=0
  fi
  polls=$((polls + 1))
  if [ "$max_polls" -gt 0 ] && [ "$polls" -ge "$max_polls" ]; then
    exit 0
  fi
  if [ "$poll_sleep" != 0 ]; then sleep "$poll_sleep"; fi
done
