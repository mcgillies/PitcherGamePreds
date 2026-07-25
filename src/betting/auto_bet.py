"""
Auto-betting system for tracking model performance against actual odds.

Places simulated $1 bets on all matching props every day.
"""

import sys
import unicodedata
from pathlib import Path
from datetime import date

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import gc

from src.betting import espn_odds, database
from src.betting.database import Bet, BetStatus, BetSide
from src.game_predictor_binary import GamePredictorBinary
from src.data.mlb_api import get_pitcher_game_logs

# Minimum MLB starts/appearances a pitcher must have on record before we'll
# auto-bet on them. Without this, a debut pitcher has no game logs, the model
# falls back to league-average defaults, and the low rookie line produces a
# huge phantom edge (e.g. Kohl Drake over 3.5 K). Gate those out.
MIN_CAREER_STARTS = 5

# Cache eligibility within a run so we hit the API once per pitcher.
_starts_cache: dict[int, int] = {}


def count_recent_starts(pitcher_id: int, season: int | None = None) -> int:
    """Count a pitcher's appearances with batters faced over the current and
    previous season (a proxy for career experience, consistent with how the
    predictor sources its rolling sample). Returns 0 for true debuts."""
    if pitcher_id in _starts_cache:
        return _starts_cache[pitcher_id]

    from datetime import datetime
    if season is None:
        season = datetime.now().year

    total = 0
    for yr in (season, season - 1):
        try:
            logs = get_pitcher_game_logs(pitcher_id, season=yr, limit=200)
            total += sum(1 for g in logs if g.get("batters_faced"))
        except Exception as e:
            print(f"  [warn] could not fetch game logs for {pitcher_id} ({yr}): {e}")

    _starts_cache[pitcher_id] = total
    return total


def get_predictor():
    """Load the game predictor."""
    return GamePredictorBinary(
        ensemble_dir="models/binary_ensemble",
        preprocessor_path="models/matchup_preprocessor.pkl",
        pitcher_profiles_path="data/profiles/pitcher_arsenal.csv",
        batter_profiles_path="data/profiles/batter_profiles.csv",
        pitcher_rolling_path="data/profiles/pitcher_rolling.csv",
        batter_rolling_path="data/profiles/batter_rolling.csv",
        park_factors_path="data/profiles/park_factors.csv",
    )


def _normalize_name(name: str) -> str:
    """Lowercase and strip diacritics so accented names from the model slate
    (e.g. "Eury Pérez") match the ESPN props feed's stripped spelling
    ("Eury Perez"). Without this, the accented surname token fails to overlap
    and the pitcher is silently skipped."""
    decomposed = unicodedata.normalize("NFKD", name)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower()


def match_prediction_to_prop(prediction: dict, prop: dict) -> bool:
    """Check if a prediction matches a prop (same pitcher)."""
    pred_name = _normalize_name(prediction.get("pitcher_name", ""))
    prop_name = _normalize_name(prop.get("pitcher_name", ""))

    # Handle name variations (e.g., "Jacob deGrom" vs "Jacob DeGrom")
    pred_parts = set(pred_name.split())
    prop_parts = set(prop_name.split())

    # Match if significant overlap in name parts
    overlap = pred_parts & prop_parts
    return len(overlap) >= 2 or pred_name == prop_name


def determine_bet_side(model_prediction: float, line: float, prop_type: str) -> tuple[BetSide, float]:
    """
    Determine which side to bet (over/under) based on model prediction.

    Returns:
        Tuple of (side, edge) where edge is how far off the line is
    """
    edge = model_prediction - line

    if edge > 0:
        return BetSide.OVER, edge
    else:
        return BetSide.UNDER, abs(edge)


def place_auto_bets(game_date: str | None = None, dry_run: bool = False) -> list[dict]:
    """
    Place auto bets for all matching predictions and props.

    Args:
        game_date: Date to place bets for (default: today)
        dry_run: If True, don't actually save bets to DB

    Returns:
        List of bet details that were placed
    """
    if game_date is None:
        game_date = date.today().isoformat()

    # Get existing auto bets for this date to avoid duplicates
    existing_bets = database.get_bets(game_date=game_date, is_auto=True)
    already_bet = set()
    for bet in existing_bets:
        # Track pitcher+prop_type combos we've already bet on
        key = (bet.pitcher_name.lower(), bet.prop_type)
        already_bet.add(key)

    if already_bet:
        print(f"Already have {len(already_bet)} auto bets for {game_date}, checking for new props...")

    # Get predictions
    predictor = get_predictor()
    predictions = predictor.predict_day(game_date)

    # Flatten predictions to list of pitcher predictions
    pitcher_preds = []
    for game in predictions:
        for side in ["away_prediction", "home_prediction"]:
            pred = game.get(side)
            if pred:
                pitcher_preds.append({
                    **pred,
                    "home_team": game.get("home_team"),
                    "away_team": game.get("away_team"),
                })

    # Get ESPN odds
    props = espn_odds.get_todays_pitcher_props()

    # Match and place bets
    bets_placed = []

    for prop in props:
        prop_type = prop.get("prop_type")
        if prop_type not in ["strikeouts", "hits_allowed"]:
            continue  # Only bet on K and H for now

        line = prop.get("line")
        over_odds = prop.get("over_odds")
        under_odds = prop.get("under_odds")

        if line is None:
            continue

        # Find matching prediction
        for pred in pitcher_preds:
            if not match_prediction_to_prop(pred, prop):
                continue

            # Skip if we already bet on this pitcher+prop_type
            pitcher_name = pred.get("pitcher_name", "")
            bet_key = (pitcher_name.lower(), prop_type)
            if bet_key in already_bet:
                continue

            # Eligibility gate: require enough MLB history. Debut/thin-sample
            # pitchers get a league-average fallback projection that produces
            # phantom edges, so skip anyone below the minimum.
            pitcher_id = pred.get("pitcher_id")
            if pitcher_id is not None:
                starts = count_recent_starts(pitcher_id)
                if starts < MIN_CAREER_STARTS:
                    print(f"  [skip] {pitcher_name}: only {starts} recent MLB "
                          f"appearances (< {MIN_CAREER_STARTS}), not eligible")
                    continue

            # Get model's prediction for this prop type
            stats = pred.get("expected_stats", {})
            if prop_type == "strikeouts":
                model_pred = stats.get("K")
            elif prop_type == "hits_allowed":
                model_pred = stats.get("H")
            else:
                continue

            if model_pred is None:
                continue

            # Determine bet side
            side, edge = determine_bet_side(model_pred, line, prop_type)

            # Get odds for our side
            if side == BetSide.OVER:
                odds = over_odds
            else:
                odds = under_odds

            if odds is None:
                continue

            # Create bet
            bet = Bet(
                id=None,
                created_at=None,
                game_date=game_date,
                pitcher_name=pred.get("pitcher_name"),
                prop_type=prop_type,
                line=line,
                side=side,
                odds=odds,
                stake=1.0,  # $1 per bet
                model_prediction=model_pred,
                model_edge=edge,
                bookmaker=prop.get("bookmaker", "draftkings"),
                status=BetStatus.PENDING,
                actual_result=None,
                pnl=None,
                home_team=prop.get("home_team") or pred.get("home_team"),
                away_team=prop.get("away_team") or pred.get("away_team"),
                is_auto=True,
            )

            bet_info = {
                "pitcher": bet.pitcher_name,
                "prop_type": bet.prop_type,
                "line": bet.line,
                "side": bet.side.value,
                "odds": bet.odds,
                "model_prediction": bet.model_prediction,
                "edge": bet.model_edge,
            }

            if not dry_run:
                bet_id = database.add_bet(bet, track_bankroll=False)
                if bet_id is None:
                    continue  # Duplicate bet, skip
                bet_info["bet_id"] = bet_id

            bets_placed.append(bet_info)
            break  # Only one bet per pitcher per prop type

    # Clean up predictor to free memory
    del predictor
    gc.collect()

    return bets_placed


def get_auto_bet_summary() -> dict:
    """Get summary of auto-bet performance."""
    stats = database.get_stats_by_type(is_auto=True)
    return stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Place auto bets for today")
    parser.add_argument("--date", help="Date to place bets for (YYYY-MM-DD)")
    parser.add_argument("--dry-run", action="store_true", help="Don't save bets to DB")
    args = parser.parse_args()

    game_date = args.date or date.today().isoformat()

    print(f"Placing auto bets for {game_date}...")
    bets = place_auto_bets(game_date, dry_run=args.dry_run)

    if bets:
        print(f"\nPlaced {len(bets)} auto bets:")
        for bet in bets:
            print(f"  {bet['pitcher']}: {bet['prop_type']} {bet['side'].upper()} {bet['line']} @ {bet['odds']}")
            print(f"    Model: {bet['model_prediction']:.2f}, Edge: {bet['edge']:.2f}")
    else:
        print("No bets placed")

    # Show summary
    print("\n--- Auto Bet Summary ---")
    summary = get_auto_bet_summary()
    print(f"Total bets: {summary['total_bets']}")
    print(f"Record: {summary['wins']}W-{summary['losses']}L-{summary['pushes']}P")
    print(f"Win rate: {summary['win_rate']*100:.1f}%")
    print(f"Total P&L: ${summary['total_pnl']:.2f}")
    print(f"ROI: {summary['roi']:.1f}%")
