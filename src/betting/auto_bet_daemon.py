#!/usr/bin/env python3
"""
Auto-bet script - runs via launchd on a schedule.

Launchd calls this every 30 minutes. Script checks if it's betting hours,
settles previous bets, places new bets, then exits.

Betting hours: 10am-6pm Mountain Time.
"""

import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytz

from src.betting.auto_bet import place_auto_bets, get_auto_bet_summary
from src.betting.settle_bets import settle_all_pending


MOUNTAIN = pytz.timezone('America/Denver')
BETTING_START_HOUR = 10  # 10am MT
BETTING_END_HOUR = 18    # 6pm MT
STATE_FILE = Path(__file__).parent.parent.parent / "logs" / "autobet_last_settle.txt"


def log(msg: str):
    """Print timestamped log message."""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"[{timestamp}] {msg}", flush=True)


def is_betting_hours() -> bool:
    """Check if current time is within betting hours."""
    now = datetime.now(MOUNTAIN)
    return BETTING_START_HOUR <= now.hour < BETTING_END_HOUR


def get_last_settle_date() -> str | None:
    """Get the last date we settled bets."""
    try:
        if STATE_FILE.exists():
            return STATE_FILE.read_text().strip()
    except:
        pass
    return None


def set_last_settle_date(date_str: str):
    """Record that we settled bets for this date."""
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(date_str)
    except:
        pass


def settle_previous_bets():
    """Settle any pending bets from previous days."""
    log("Settling pending bets...")

    try:
        results = settle_all_pending()

        if results:
            wins = sum(1 for r in results if r['status'] == 'won')
            losses = sum(1 for r in results if r['status'] == 'lost')
            pushes = sum(1 for r in results if r['status'] == 'push')
            total_pnl = sum(r['pnl'] for r in results)
            log(f"Settled {len(results)} bets: {wins}W-{losses}L-{pushes}P, P&L: ${total_pnl:+.2f}")
        else:
            log("No bets to settle")

    except Exception as e:
        log(f"Error settling bets: {e}")


def check_and_place_bets():
    """Check for props and place auto bets."""
    log("Checking for props...")

    try:
        bets = place_auto_bets()

        if bets:
            log(f"Placed {len(bets)} auto bets:")
            for bet in bets:
                log(f"  {bet['pitcher']}: {bet['prop_type']} {bet['side'].upper()} {bet['line']} @ {bet['odds']:+d}")
        else:
            log("No new bets (already placed or no props available)")

        # Show current stats
        summary = get_auto_bet_summary()
        log(f"Record: {summary['wins']}W-{summary['losses']}L-{summary['pushes']}P | P&L: ${summary['total_pnl']:+.2f} ({summary['roi']:.1f}% ROI)")

    except Exception as e:
        log(f"Error placing bets: {e}")
        import traceback
        traceback.print_exc()


def run_once():
    """Run a single check cycle. Called by launchd every 30 minutes."""
    now = datetime.now(MOUNTAIN)
    today = now.strftime('%Y-%m-%d')

    if not is_betting_hours():
        log(f"Outside betting hours ({now.strftime('%H:%M')} MT). Skipping.")
        return

    log(f"=== Auto-bet check ({now.strftime('%H:%M')} MT) ===")

    # Settle previous days' bets (once per day)
    last_settle = get_last_settle_date()
    if last_settle != today:
        settle_previous_bets()
        set_last_settle_date(today)

    # Check for and place bets
    check_and_place_bets()

    log("Done.")


if __name__ == "__main__":
    run_once()
