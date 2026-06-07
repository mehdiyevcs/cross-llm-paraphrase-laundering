#!/bin/bash
# Phase 2 orchestration: symmetric AI-real control.
#
#   Stage 1  AR generation              (31_generate_ar.py, Anthropic)
#   Stage 2  parallel laundering        (40_launder.py)
#              - process CFPM: chains cf+pm  -> OpenAI + Google
#              - process WF:   chain  wf     -> Anthropic
#            WF and CF+PM hit different provider rate pools, so they run
#            concurrently with no throttling -> ~2x faster than sequential.
#
# A built-in watchdog monitors each laundering log; if a process hangs
# (log idle > STALE_SECS) or crashes before printing its completion marker,
# it is killed and relaunched. 40_launder.py resumes from its checkpoint,
# so a restart loses nothing.
#
# Usage:   nohup bash scripts/run_phase2.sh > logs/phase2_orchestrator_stdout.log 2>&1 &
#
# After this finishes, run:
#   python scripts/70_evaluate.py --mode symmetric
#   python scripts/85_phase_comparison.py

set -u
cd "$(dirname "$0")/.." || exit 1          # -> Experiment/
PY="../.venv/bin/python"
mkdir -p logs

STALE_SECS=900       # 15 min of log silence -> treat as hung
CHECK_SECS=120       # watchdog poll interval
DONE_MARKER="==================== overall ===================="

ts()  { date "+%Y-%m-%d %H:%M:%S"; }
olog() { echo "[$(ts)] $*" | tee -a logs/phase2_orchestrator.log; }

CFPM_CMD=("$PY" -u scripts/40_launder.py --v0_sources ar --prompts v1_minimal --chains cf pm --workers 8)
WF_CMD=("$PY"   -u scripts/40_launder.py --v0_sources ar --prompts v1_minimal --chains wf      --workers 8)

# --------------------------------------------------------------------------
# Stage 1 -- AR generation. Must finish before WF laundering (both Anthropic).
# --------------------------------------------------------------------------
olog "Stage 1: AR generation starting (31_generate_ar.py --workers 8)"
$PY -u scripts/31_generate_ar.py --workers 8 > logs/phase2_ar_gen.log 2>&1
if [ $? -ne 0 ]; then
  olog "Stage 1 FAILED -- inspect logs/phase2_ar_gen.log -- aborting"
  exit 1
fi
AR_TOTAL=$(grep -c '"status": "accepted"' data/v0/ar/*/af.jsonl 2>/dev/null | awk -F: '{s+=$2} END{print s}')
olog "Stage 1 complete: ${AR_TOTAL:-?} AR articles accepted across benchmarks"

# --------------------------------------------------------------------------
# Stage 2 -- parallel laundering with watchdog.
# --------------------------------------------------------------------------
launch_cfpm() { nohup "${CFPM_CMD[@]}" >> logs/phase2_launder_cfpm.log 2>&1 & echo $!; }
launch_wf()   { nohup "${WF_CMD[@]}"   >> logs/phase2_launder_wf.log   2>&1 & echo $!; }

CFPM_PID=$(launch_cfpm)
WF_PID=$(launch_wf)
olog "Stage 2: launched  CF+PM pid=$CFPM_PID  |  WF pid=$WF_PID"

cfpm_done=0
wf_done=0

while true; do
  sleep "$CHECK_SECS"
  now=$(date +%s)

  for tag in cfpm wf; do
    if [ "$tag" = cfpm ]; then pid=$CFPM_PID; logf=logs/phase2_launder_cfpm.log; done_flag=$cfpm_done
    else pid=$WF_PID; logf=logs/phase2_launder_wf.log; done_flag=$wf_done; fi
    [ "$done_flag" -eq 1 ] && continue

    if kill -0 "$pid" 2>/dev/null; then
      # alive -- check for a hang
      last=$(stat -f %m "$logf" 2>/dev/null || echo "$now")
      idle=$(( now - last ))
      if [ "$idle" -gt "$STALE_SECS" ]; then
        olog "WATCHDOG: $tag idle ${idle}s -- killing pid=$pid"
        kill "$pid" 2>/dev/null; sleep 3; kill -9 "$pid" 2>/dev/null
        if [ "$tag" = cfpm ]; then CFPM_PID=$(launch_cfpm); olog "WATCHDOG: cfpm relaunched pid=$CFPM_PID"
        else WF_PID=$(launch_wf); olog "WATCHDOG: wf relaunched pid=$WF_PID"; fi
      fi
    else
      # dead -- finished cleanly, or crashed?
      if grep -q "$DONE_MARKER" "$logf" 2>/dev/null; then
        olog "Stage 2: $tag finished cleanly"
        if [ "$tag" = cfpm ]; then cfpm_done=1; else wf_done=1; fi
      else
        olog "WATCHDOG: $tag died without completion marker -- relaunching (resume)"
        if [ "$tag" = cfpm ]; then CFPM_PID=$(launch_cfpm); olog "WATCHDOG: cfpm relaunched pid=$CFPM_PID"
        else WF_PID=$(launch_wf); olog "WATCHDOG: wf relaunched pid=$WF_PID"; fi
      fi
    fi
  done

  if [ "$cfpm_done" -eq 1 ] && [ "$wf_done" -eq 1 ]; then
    break
  fi
done

olog "Stage 2 COMPLETE -- all AR laundering done."
olog "Next: python scripts/70_evaluate.py --mode symmetric  &&  python scripts/85_phase_comparison.py"
