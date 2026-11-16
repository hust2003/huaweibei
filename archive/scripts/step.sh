#!/usr/bin/env bash
# Show the exact command and stream output to the shared terminal log.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p result
step_log="result/execution_steps.log"
step_time="$(TZ=Asia/Shanghai date '+%Y-%m-%d %H:%M:%S')"
{
  printf '\n[%s] 执行命令：' "$step_time"
  printf '%q ' "$@"
  printf '\n'
} | tee -a "$step_log"
set +e
"$@" 2>&1 | tee -a "$step_log"
step_status=${PIPESTATUS[0]}
set -e
printf '[%s] 命令结束，退出码=%s\n' "$(TZ=Asia/Shanghai date '+%Y-%m-%d %H:%M:%S')" "$step_status" | tee -a "$step_log"
exit "$step_status"
