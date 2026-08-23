#!/bin/bash
# Daily pipeline wrapper - runs each step as separate subprocess to avoid memory pressure
#
# Each step runs in its own Python process, so memory is fully freed between steps.
# This prevents macOS from killing the process due to accumulated memory usage.

set -e  # Exit on first error

LOG_FILE="/Users/matthewgillies/PitcherGamePreds/logs/daily_pipeline_$(date +%Y%m%d).log"
SUCCESS_MARKER="/Users/matthewgillies/PitcherGamePreds/logs/pipeline_last_success.txt"
mkdir -p /Users/matthewgillies/PitcherGamePreds/logs

PYTHON="/Applications/miniconda3/envs/mlbenv/bin/python"
SCRIPT="/Users/matthewgillies/PitcherGamePreds/scripts/daily_pipeline.py"

cd /Users/matthewgillies/PitcherGamePreds

# Check if pipeline already ran successfully today (for backup schedule)
if [ -f "$SUCCESS_MARKER" ]; then
    LAST_SUCCESS=$(cat "$SUCCESS_MARKER" | cut -d'T' -f1)
    TODAY=$(date +%Y-%m-%d)
    if [ "$LAST_SUCCESS" = "$TODAY" ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Pipeline already ran successfully today, skipping" >> "$LOG_FILE"
        exit 0
    fi
fi

# Limit memory per process to 6GB (leave 2GB for system)
ulimit -v 6291456 2>/dev/null || true

# Clear disk cache before starting (helps with memory pressure)
sync

echo "============================================================" >> "$LOG_FILE"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting daily pipeline (subprocess mode)" >> "$LOG_FILE"
echo "============================================================" >> "$LOG_FILE"

# Step 1: Update Statcast profiles
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Step 1/5: Updating Statcast profiles..." >> "$LOG_FILE"
$PYTHON "$SCRIPT" --step profiles >> "$LOG_FILE" 2>&1
sleep 2  # Allow memory to be reclaimed

# Step 2: Update rolling stats
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Step 2/5: Updating rolling stats..." >> "$LOG_FILE"
$PYTHON "$SCRIPT" --step rolling >> "$LOG_FILE" 2>&1
sleep 2

# Step 3: Retrain models
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Step 3/5: Retraining models..." >> "$LOG_FILE"
$PYTHON "$SCRIPT" --step retrain >> "$LOG_FILE" 2>&1
sleep 2

# Step 4: Settle auto bets
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Step 4/5: Settling auto bets..." >> "$LOG_FILE"
$PYTHON "$SCRIPT" --step settle >> "$LOG_FILE" 2>&1

# Step 5: Restart Streamlit app
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Step 5/5: Restarting Streamlit app..." >> "$LOG_FILE"
$PYTHON "$SCRIPT" --step restart >> "$LOG_FILE" 2>&1

# Write success marker
echo "$(date -Iseconds)" > /Users/matthewgillies/PitcherGamePreds/logs/pipeline_last_success.txt

# Clear failure marker if exists
rm -f /Users/matthewgillies/PitcherGamePreds/logs/pipeline_failure.txt

# Re-arm a one-off wake for the start of betting hours (10am MT window) so the
# auto-bet daemon actually runs during the day. pmset repeat only allows one
# recurring wake (used for the 2am pipeline), so we schedule the betting wake
# here each morning. Requires passwordless sudo for pmset (see sudoers.d).
# Non-fatal: never let a wake-scheduling failure abort the pipeline.
sudo /usr/bin/pmset schedule wake "$(date '+%m/%d/%Y') 09:55:00" >> "$LOG_FILE" 2>&1 || \
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] WARN: could not schedule betting wake (pmset sudo?)" >> "$LOG_FILE"

echo "============================================================" >> "$LOG_FILE"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Pipeline complete!" >> "$LOG_FILE"
echo "============================================================" >> "$LOG_FILE"
