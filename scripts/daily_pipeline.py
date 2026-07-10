#!/usr/bin/env python3
"""
Daily data pipeline for pitcher predictions.

Updates:
1. Statcast pitch data (incremental)
2. Pitcher/batter profiles
3. Rolling stats
4. Optionally retrains models

Run with: python scripts/daily_pipeline.py [--retrain]

Memory-optimized for 8GB RAM systems.
"""

import argparse
import gc
import os
import smtplib
import sys
from datetime import datetime, timedelta
from email.mime.text import MIMEText
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from pybaseball import statcast, cache

# Import mlb_data for rich profile generation
from mlb_data import get_pitcher_arsenal, get_batter_pitch_stats

# Import config for rolling windows and decay half-lives
from src.config import (
    PITCHER_ROLLING_WINDOWS, BATTER_ROLLING_WINDOWS,
    PITCHER_ARSENAL_HALF_LIFE, PITCHER_USAGE_HALF_LIFE, PITCHER_PERF_HALF_LIFE,
    BATTER_PERF_HALF_LIFE, BATTER_BATTED_BALL_HALF_LIFE,
)

# Enable pybaseball cache
cache.enable()


def clear_mem(aggressive: bool = False):
    """Run garbage collection and log memory."""
    gc.collect()
    if aggressive:
        # Force collection of all generations
        gc.collect(0)
        gc.collect(1)
        gc.collect(2)
    try:
        import psutil
        mem_gb = psutil.Process().memory_info().rss / 1024**3
        log(f"  [Memory: {mem_gb:.2f} GB]")
    except ImportError:
        pass


def optimize_df_memory(df: pd.DataFrame) -> pd.DataFrame:
    """Aggressively reduce DataFrame memory usage in-place."""
    for col in df.columns:
        col_type = df[col].dtype
        if col_type == 'int64':
            df[col] = pd.to_numeric(df[col], downcast='integer')
        elif col_type == 'float64':
            df[col] = pd.to_numeric(df[col], downcast='float')
        elif col_type == 'object':
            num_unique = df[col].nunique()
            if num_unique / len(df) < 0.5:  # Low cardinality
                df[col] = df[col].astype('category')
    return df


def log(msg: str):
    """Print timestamped log message."""
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}")


def send_failure_notification(error_msg: str, traceback_str: str = ""):
    """Send email notification on pipeline failure."""
    # Check for required env vars
    smtp_host = os.environ.get("SMTP_HOST")
    smtp_user = os.environ.get("SMTP_USER")
    smtp_pass = os.environ.get("SMTP_PASS")
    notify_email = os.environ.get("NOTIFY_EMAIL", "mcgillies@shaw.ca")

    if not all([smtp_host, smtp_user, smtp_pass]):
        log("  Email notification skipped (SMTP_HOST/USER/PASS not configured)")
        # Write failure to a marker file as fallback
        failure_file = PROJECT_ROOT / "logs" / "pipeline_failure.txt"
        with open(failure_file, "w") as f:
            f.write(f"Pipeline failed at {datetime.now().isoformat()}\n")
            f.write(f"Error: {error_msg}\n\n")
            f.write(traceback_str)
        log(f"  Failure logged to {failure_file}")
        return

    try:
        msg = MIMEText(f"Daily pipeline failed at {datetime.now().isoformat()}\n\n"
                       f"Error: {error_msg}\n\n"
                       f"Traceback:\n{traceback_str}")
        msg["Subject"] = "PitcherGamePreds Pipeline FAILED"
        msg["From"] = smtp_user
        msg["To"] = notify_email

        with smtplib.SMTP(smtp_host, 587) as server:
            server.starttls()
            server.login(smtp_user, smtp_pass)
            server.send_message(msg)

        log(f"  Failure notification sent to {notify_email}")
    except Exception as e:
        log(f"  Failed to send email notification: {e}")


def update_statcast_profiles(end_date: str = None):
    """
    Update pitcher and batter profiles from Statcast using incremental updates.

    Loads existing historical pitches, fetches only new data, appends it,
    and rebuilds profiles from the complete dataset.
    """
    log("Updating Statcast profiles (incremental)...")

    # Import config for DATA_START
    from src.config import DATA_START

    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")

    raw_dir = PROJECT_ROOT / "data" / "raw"
    output_dir = PROJECT_ROOT / "data" / "profiles"
    output_dir.mkdir(parents=True, exist_ok=True)

    pitches_path = raw_dir / "pitches.parquet"

    # Load existing historical data if available
    if pitches_path.exists():
        log(f"  Loading existing pitches from {pitches_path}...")
        existing_pitches = pd.read_parquet(pitches_path)
        log(f"  Loaded {len(existing_pitches):,} existing pitches")

        # Find the last date in existing data
        existing_pitches['game_date'] = pd.to_datetime(existing_pitches['game_date'])
        last_date = existing_pitches['game_date'].max()
        # Start fetching from the day after the last date
        start_date = (last_date + timedelta(days=1)).strftime("%Y-%m-%d")
        log(f"  Last date in existing data: {last_date.strftime('%Y-%m-%d')}")
    else:
        log(f"  No existing pitches found, fetching full history from {DATA_START}")
        existing_pitches = None
        start_date = DATA_START

    # Check if we need to fetch new data
    if start_date > end_date:
        log(f"  Data is already up to date (last: {start_date}, today: {end_date})")
        if existing_pitches is not None:
            data = existing_pitches
        else:
            log("  No data available")
            return None
    else:
        # Fetch new data in chunks to reduce memory pressure
        log(f"  Fetching new Statcast data from {start_date} to {end_date} (chunked)...")

        CHUNK_DAYS = 5  # Fetch 5 days at a time to limit memory
        all_new_pitches = []

        current_start = datetime.strptime(start_date, "%Y-%m-%d")
        final_end = datetime.strptime(end_date, "%Y-%m-%d")

        while current_start <= final_end:
            chunk_end = min(current_start + timedelta(days=CHUNK_DAYS - 1), final_end)
            chunk_start_str = current_start.strftime("%Y-%m-%d")
            chunk_end_str = chunk_end.strftime("%Y-%m-%d")

            try:
                log(f"    Fetching {chunk_start_str} to {chunk_end_str}...")
                chunk = statcast(start_dt=chunk_start_str, end_dt=chunk_end_str)
                if not chunk.empty:
                    chunk = optimize_df_memory(chunk)
                    all_new_pitches.append(chunk)
                    log(f"    Got {len(chunk):,} pitches")
                del chunk
                clear_mem()
            except Exception as e:
                log(f"    Error fetching chunk {chunk_start_str}-{chunk_end_str}: {e}")

            current_start = chunk_end + timedelta(days=1)

        if all_new_pitches:
            new_pitches = pd.concat(all_new_pitches, ignore_index=True)
            del all_new_pitches
            clear_mem()
            log(f"  Retrieved {len(new_pitches):,} total new pitches")
        else:
            new_pitches = pd.DataFrame()
            log("  No new pitches retrieved")

        # Combine existing and new data
        if existing_pitches is not None and not new_pitches.empty:
            log("  Appending new pitches to existing data...")
            # Optimize existing before concat
            existing_pitches = optimize_df_memory(existing_pitches)
            data = pd.concat([existing_pitches, new_pitches], ignore_index=True)
            del existing_pitches, new_pitches
            clear_mem(aggressive=True)
            # Remove any duplicates (by game_pk + at_bat_number + pitch_number)
            if all(col in data.columns for col in ['game_pk', 'at_bat_number', 'pitch_number']):
                before_dedup = len(data)
                data = data.drop_duplicates(subset=['game_pk', 'at_bat_number', 'pitch_number'], keep='last')
                if before_dedup != len(data):
                    log(f"  Removed {before_dedup - len(data)} duplicate pitches")
            log(f"  Combined dataset: {len(data):,} total pitches")
        elif existing_pitches is not None:
            data = existing_pitches
            del existing_pitches
        else:
            data = new_pitches
            del new_pitches

        # Save updated pitches atomically (write to temp, then rename)
        log(f"  Saving updated pitches to {pitches_path}...")
        temp_path = pitches_path.with_suffix('.parquet.tmp')
        data.to_parquet(temp_path, index=False)
        temp_path.rename(pitches_path)  # Atomic on POSIX
        log(f"  Saved {len(data):,} pitches")

        # Free full data - we'll reload a subset for profiles
        del data
        clear_mem(aggressive=True)

    # Reload data for profile generation - use only recent data to save memory
    # With exponential decay, data older than ~3 half-lives contributes <12.5%
    # Use last 150 days which covers ~3x the longest half-life
    PROFILE_DAYS = 150
    profile_start = (datetime.strptime(end_date, "%Y-%m-%d") - timedelta(days=PROFILE_DAYS)).strftime("%Y-%m-%d")
    log(f"  Loading recent data ({PROFILE_DAYS} days) for profile generation...")

    data = pd.read_parquet(pitches_path)
    data['game_date'] = pd.to_datetime(data['game_date'])
    # Filter to recent data only for memory efficiency
    data = data[data['game_date'] >= profile_start].copy()
    data['game_date'] = data['game_date'].dt.strftime('%Y-%m-%d')
    data = optimize_df_memory(data)
    log(f"  Loaded {len(data):,} recent pitches for profiles")
    clear_mem()

    if data.empty:
        log("  No Statcast data available")
        return None

    # Build pitcher profiles using mlb_data (rich features)
    # Uses exponential decay weighting for recency bias (games-based, not calendar-based)
    log("  Building pitcher profiles (with exponential decay weighting)...")
    try:
        pitcher_profiles = get_pitcher_arsenal(
            profile_start, end_date,
            min_pitches=100,
            pitches_df=data,
            use_decay=True,
            arsenal_half_life=PITCHER_ARSENAL_HALF_LIFE,
            usage_half_life=PITCHER_USAGE_HALF_LIFE,
            performance_half_life=PITCHER_PERF_HALF_LIFE,
        )
        pitcher_profiles.to_csv(output_dir / "pitcher_arsenal.csv", index=False)
        log(f"  Saved {len(pitcher_profiles)} pitcher profiles with {len(pitcher_profiles.columns)} columns")
        del pitcher_profiles
        clear_mem(aggressive=True)
    except Exception as e:
        log(f"  Error building pitcher profiles: {e}")
        import traceback
        traceback.print_exc()

    # Build batter profiles using mlb_data (rich features)
    # Uses exponential decay weighting for recency bias (games-based, not calendar-based)
    log("  Building batter profiles (with exponential decay weighting)...")
    try:
        batter_profiles = get_batter_pitch_stats(
            profile_start, end_date,
            min_pitches=100,
            pitches_df=data,
            use_decay=True,
            performance_half_life=BATTER_PERF_HALF_LIFE,
            batted_ball_half_life=BATTER_BATTED_BALL_HALF_LIFE,
        )
        batter_profiles.to_csv(output_dir / "batter_profiles.csv", index=False)
        log(f"  Saved {len(batter_profiles)} batter profiles with {len(batter_profiles.columns)} columns")
        del batter_profiles
        clear_mem(aggressive=True)
    except Exception as e:
        log(f"  Error building batter profiles: {e}")
        import traceback
        traceback.print_exc()

    # Save plate appearances for rolling stats (filter without copy)
    log("  Saving plate appearances...")
    pa_mask = data['events'].notna()
    data[pa_mask].to_parquet(output_dir / "plate_appearances.parquet", index=False)
    log(f"  Saved {pa_mask.sum():,} plate appearances")
    del pa_mask, data
    clear_mem(aggressive=True)

    # Don't return full data - let caller reload if needed
    # This allows memory to be freed
    return None


def compute_pitcher_rolling_latest(pitches_df: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    """
    Compute latest rolling stats for pitchers using proper methodology.

    Returns one row per pitcher with their most recent rolling averages.
    """
    df = pitches_df  # No copy - work with original

    # Get unique pitcher-game combinations (starts)
    starts = df.groupby(['pitcher', 'game_date']).agg(
        pitches=('release_speed', 'count'),
        whiffs=('description', lambda x: x.isin(['swinging_strike', 'swinging_strike_blocked']).sum()),
        swings=('description', lambda x: x.isin([
            'swinging_strike', 'swinging_strike_blocked',
            'foul', 'foul_tip', 'hit_into_play'
        ]).sum()),
        called_strikes=('description', lambda x: (x == 'called_strike').sum()),
        in_zone=('zone', lambda x: x.between(1, 9).sum()),
        out_zone=('zone', lambda x: (~x.between(1, 9)).sum()),
        strikeouts=('events', lambda x: x.isin(['strikeout', 'strikeout_double_play']).sum()),
        walks=('events', lambda x: x.isin(['walk']).sum()),
        pa_count=('events', lambda x: x.notna().sum()),
        avg_velo=('release_speed', 'mean'),
        avg_exit_velo=('launch_speed', 'mean'),
        xwoba=('estimated_woba_using_speedangle', 'mean'),
        batted_balls=('launch_speed', 'count'),
        hard_hit=('launch_speed', lambda x: (x >= 95).sum()),
    ).reset_index()

    # Compute chase swings separately
    chase_data = df[~df['zone'].between(1, 9)].groupby(['pitcher', 'game_date']).agg(
        out_zone_swings=('description', lambda x: x.isin([
            'swinging_strike', 'swinging_strike_blocked',
            'foul', 'foul_tip', 'hit_into_play'
        ]).sum()),
    ).reset_index()

    starts = starts.merge(chase_data, on=['pitcher', 'game_date'], how='left')
    starts['out_zone_swings'] = starts['out_zone_swings'].fillna(0)
    starts = starts.sort_values(['pitcher', 'game_date'])

    # Compute rates
    starts['whiff_rate'] = starts['whiffs'] / starts['swings'].replace(0, np.nan)
    starts['csw_rate'] = (starts['whiffs'] + starts['called_strikes']) / starts['pitches']
    starts['k_rate'] = starts['strikeouts'] / starts['pa_count'].replace(0, np.nan)
    starts['bb_rate'] = starts['walks'] / starts['pa_count'].replace(0, np.nan)
    starts['zone_rate'] = starts['in_zone'] / starts['pitches']
    starts['chase_rate'] = starts['out_zone_swings'] / starts['out_zone'].replace(0, np.nan)
    starts['barrel_rate'] = np.nan  # Simplified - skip barrel calc
    starts['hard_hit_rate'] = starts['hard_hit'] / starts['batted_balls'].replace(0, np.nan)

    rolling_stats = [
        'whiff_rate', 'csw_rate', 'k_rate', 'bb_rate',
        'zone_rate', 'chase_rate', 'avg_velo',
        'xwoba', 'avg_exit_velo', 'barrel_rate', 'hard_hit_rate'
    ]

    # Compute rolling stats for each window
    rolling_cols = []
    for window in windows:
        for stat in rolling_stats:
            col_name = f'p_roll{window}_{stat}'
            starts[col_name] = (
                starts.groupby('pitcher')[stat]
                .rolling(window=window, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )
            rolling_cols.append(col_name)

    # Get the latest row per pitcher
    latest = starts.sort_values('game_date').groupby('pitcher').tail(1)
    output_cols = ['pitcher'] + rolling_cols
    result = latest[output_cols].rename(columns={'pitcher': 'pitcher_id'})

    return result


def compute_batter_rolling_latest(pitches_df: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    """
    Compute latest rolling stats for batters using proper methodology.

    Returns one row per batter with their most recent rolling averages.
    """
    df = pitches_df  # No copy - work with original

    # Get unique batter-game combinations
    games = df.groupby(['batter', 'game_date']).agg(
        pitches=('release_speed', 'count'),
        whiffs=('description', lambda x: x.isin(['swinging_strike', 'swinging_strike_blocked']).sum()),
        swings=('description', lambda x: x.isin([
            'swinging_strike', 'swinging_strike_blocked',
            'foul', 'foul_tip', 'hit_into_play'
        ]).sum()),
        in_zone=('zone', lambda x: x.between(1, 9).sum()),
        out_zone=('zone', lambda x: (~x.between(1, 9)).sum()),
        strikeouts=('events', lambda x: x.isin(['strikeout', 'strikeout_double_play']).sum()),
        walks=('events', lambda x: x.isin(['walk']).sum()),
        pa_count=('events', lambda x: x.notna().sum()),
        avg_exit_velo=('launch_speed', 'mean'),
        xwoba=('estimated_woba_using_speedangle', 'mean'),
        batted_balls=('launch_speed', 'count'),
        hard_hit=('launch_speed', lambda x: (x >= 95).sum()),
    ).reset_index()

    # Compute zone/chase swings
    zone_swing_data = df[df['zone'].between(1, 9)].groupby(['batter', 'game_date']).agg(
        zone_swings=('description', lambda x: x.isin([
            'swinging_strike', 'swinging_strike_blocked',
            'foul', 'foul_tip', 'hit_into_play'
        ]).sum()),
    ).reset_index()

    chase_data = df[~df['zone'].between(1, 9)].groupby(['batter', 'game_date']).agg(
        chase_swings=('description', lambda x: x.isin([
            'swinging_strike', 'swinging_strike_blocked',
            'foul', 'foul_tip', 'hit_into_play'
        ]).sum()),
    ).reset_index()

    games = games.merge(zone_swing_data, on=['batter', 'game_date'], how='left')
    games = games.merge(chase_data, on=['batter', 'game_date'], how='left')
    games['zone_swings'] = games['zone_swings'].fillna(0)
    games['chase_swings'] = games['chase_swings'].fillna(0)

    # Compute barrels separately (requires both launch_speed and launch_angle)
    barrel_data = df[
        (df['launch_speed'] >= 98) &
        (df['launch_angle'].between(26, 30))
    ].groupby(['batter', 'game_date']).size().reset_index(name='barrels')
    games = games.merge(barrel_data, on=['batter', 'game_date'], how='left')
    games['barrels'] = games['barrels'].fillna(0)

    games = games.sort_values(['batter', 'game_date'])

    # Compute rates
    games['whiff_rate'] = games['whiffs'] / games['swings'].replace(0, np.nan)
    games['contact_rate'] = 1 - games['whiff_rate']
    games['k_rate'] = games['strikeouts'] / games['pa_count'].replace(0, np.nan)
    games['bb_rate'] = games['walks'] / games['pa_count'].replace(0, np.nan)
    games['zone_swing_rate'] = games['zone_swings'] / games['in_zone'].replace(0, np.nan)
    games['chase_rate'] = games['chase_swings'] / games['out_zone'].replace(0, np.nan)
    games['barrel_rate'] = games['barrels'] / games['batted_balls'].replace(0, np.nan)
    games['hard_hit_rate'] = games['hard_hit'] / games['batted_balls'].replace(0, np.nan)

    rolling_stats = [
        'whiff_rate', 'contact_rate', 'k_rate', 'bb_rate',
        'zone_swing_rate', 'chase_rate',
        'xwoba', 'avg_exit_velo', 'barrel_rate', 'hard_hit_rate'
    ]

    # Compute rolling stats for each window
    rolling_cols = []
    for window in windows:
        for stat in rolling_stats:
            col_name = f'b_roll{window}_{stat}'
            games[col_name] = (
                games.groupby('batter')[stat]
                .rolling(window=window, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )
            rolling_cols.append(col_name)

    # Get the latest row per batter
    latest = games.sort_values('game_date').groupby('batter').tail(1)
    output_cols = ['batter'] + rolling_cols
    result = latest[output_cols].rename(columns={'batter': 'batter_id'})

    return result


def update_rolling_stats(pitches_df: pd.DataFrame = None):
    """Update rolling stats for pitchers and batters using proper methodology."""
    log("Updating rolling stats...")

    profiles_dir = PROJECT_ROOT / "data" / "profiles"
    raw_dir = PROJECT_ROOT / "data" / "raw"

    pitches_path = raw_dir / "pitches.parquet"
    if not pitches_path.exists():
        log("  No pitches data found, skipping rolling stats")
        return

    # Only load last 90 days - more than enough for rolling windows (max 100 games)
    ROLLING_DAYS = 90
    end_date = datetime.now()
    start_date = (end_date - timedelta(days=ROLLING_DAYS)).strftime("%Y-%m-%d")

    # Only load columns needed for rolling stats
    rolling_cols = [
        'pitcher', 'batter', 'game_date', 'game_type',
        'release_speed', 'launch_speed', 'launch_angle',
        'description', 'events', 'zone', 'estimated_woba_using_speedangle'
    ]

    log(f"  Loading last {ROLLING_DAYS} days for rolling stats...")
    pitches_df = pd.read_parquet(pitches_path, columns=rolling_cols)
    pitches_df['game_date'] = pd.to_datetime(pitches_df['game_date'])
    pitches_df = pitches_df[pitches_df['game_date'] >= start_date]

    # Filter out spring training
    if 'game_type' in pitches_df.columns:
        pitches_df = pitches_df[pitches_df['game_type'] != 'S']
        pitches_df = pitches_df.drop(columns=['game_type'])

    pitches_df = optimize_df_memory(pitches_df)
    log(f"  Loaded {len(pitches_df):,} pitches")
    clear_mem()

    # Calculate pitcher rolling stats with proper windows
    log(f"  Calculating pitcher rolling stats (windows: {PITCHER_ROLLING_WINDOWS})...")
    pitcher_rolling = compute_pitcher_rolling_latest(pitches_df, PITCHER_ROLLING_WINDOWS)
    pitcher_rolling.to_csv(profiles_dir / "pitcher_rolling.csv", index=False)
    log(f"  Saved {len(pitcher_rolling)} pitcher rolling stats with {len(pitcher_rolling.columns)} columns")
    del pitcher_rolling
    clear_mem()

    # Calculate batter rolling stats with proper windows
    log(f"  Calculating batter rolling stats (windows: {BATTER_ROLLING_WINDOWS})...")
    batter_rolling = compute_batter_rolling_latest(pitches_df, BATTER_ROLLING_WINDOWS)
    batter_rolling.to_csv(profiles_dir / "batter_rolling.csv", index=False)
    log(f"  Saved {len(batter_rolling)} batter rolling stats with {len(batter_rolling.columns)} columns")
    del batter_rolling, pitches_df
    clear_mem()




def rebuild_preprocessor(data: pd.DataFrame) -> None:
    """Rebuild the matchup preprocessor from fresh data."""
    from src.data.preprocess import MatchupPreprocessor

    log("  Rebuilding preprocessor...")

    preprocessor = MatchupPreprocessor()
    preprocessor.fit(data)

    output_path = PROJECT_ROOT / "models" / "matchup_preprocessor.pkl"
    preprocessor.save(str(output_path))
    log(f"  Preprocessor saved to {output_path}")


def retrain_models():
    """Retrain the binary ensemble models (including preprocessor)."""
    log("Retraining models...")

    from src.model.train_binary_models import BinaryModelEnsemble, prepare_features
    from src.data.preprocess import MatchupPreprocessor

    pitches_path = PROJECT_ROOT / "data" / "raw" / "pitches.parquet"
    if not pitches_path.exists():
        log("  No pitches data found, skipping model training")
        return

    # Only load columns we actually need to reduce memory
    needed_columns = [
        'game_pk', 'game_date', 'at_bat_number', 'pitcher', 'batter',
        'p_throws', 'stand', 'events', 'description', 'zone',
        'release_speed', 'launch_speed', 'launch_angle',
        'estimated_woba_using_speedangle',
    ]

    # Load last 12 months of data for training (memory efficient, still plenty of data)
    TRAIN_DAYS = 365
    end_date = datetime.now()
    train_start = (end_date - timedelta(days=TRAIN_DAYS)).strftime("%Y-%m-%d")

    log(f"  Loading pitches (last {TRAIN_DAYS} days, selected columns)...")
    pitches = pd.read_parquet(pitches_path, columns=needed_columns)
    pitches['game_date'] = pd.to_datetime(pitches['game_date'])
    pitches = pitches[pitches['game_date'] >= train_start]
    log(f"  Loaded {len(pitches):,} pitches")

    # Convert to memory-efficient dtypes
    pitches['game_pk'] = pitches['game_pk'].astype('int32')
    pitches['at_bat_number'] = pitches['at_bat_number'].astype('int16')
    pitches['pitcher'] = pitches['pitcher'].astype('int32')
    pitches['batter'] = pitches['batter'].astype('int32')
    for col in ['release_speed', 'launch_speed', 'launch_angle', 'estimated_woba_using_speedangle']:
        if col in pitches.columns:
            pitches[col] = pd.to_numeric(pitches[col], downcast='float')
    pitches = optimize_df_memory(pitches)
    clear_mem(aggressive=True)

    # Load profiles
    profiles_dir = PROJECT_ROOT / "data" / "profiles"
    log("  Loading profiles...")
    pitcher_profiles = pd.read_csv(profiles_dir / "pitcher_arsenal.csv")
    batter_profiles = pd.read_csv(profiles_dir / "batter_profiles.csv")
    log(f"  Pitcher profiles: {len(pitcher_profiles)}, Batter profiles: {len(batter_profiles)}")

    # Build enriched matchup data using preprocessor
    log("  Building matchup data (this may take a while)...")
    preprocessor = MatchupPreprocessor()
    matchups = preprocessor.build_matchup_data(
        pitches_df=pitches,
        pitcher_profiles=pitcher_profiles,
        batter_profiles=batter_profiles,
        pitcher_rolling_windows=PITCHER_ROLLING_WINDOWS,
        batter_rolling_windows=BATTER_ROLLING_WINDOWS,
    )
    log(f"  Built {len(matchups):,} matchups with {len(matchups.columns)} columns")

    # Free memory - pitches and profiles no longer needed
    del pitches, pitcher_profiles, batter_profiles
    clear_mem()

    # Filter to valid outcomes
    valid_outcomes = ["strikeout", "walk", "single", "double", "triple", "home_run", "field_out", "grounded_into_double_play", "force_out", "sac_fly", "fielders_choice_out"]
    data = matchups[matchups['events'].isin(valid_outcomes)].copy()

    # Map events to outcome classes
    event_to_outcome = {
        "strikeout": "K",
        "walk": "BB",
        "single": "1B",
        "double": "2B",
        "triple": "3B",
        "home_run": "HR",
        "field_out": "OUT",
        "grounded_into_double_play": "OUT",
        "force_out": "OUT",
        "sac_fly": "OUT",
        "fielders_choice_out": "OUT",
    }
    data["outcome"] = data["events"].map(event_to_outcome)
    data = data.dropna(subset=["outcome"])

    log(f"  Training data: {len(data):,} plate appearances")

    # Free matchups - we now have filtered data
    del matchups
    clear_mem()

    # Rebuild preprocessor on enriched data
    rebuild_preprocessor(data)

    # Prepare features with new preprocessor
    log("  Preparing features...")
    try:
        X, y, feature_names, outcome_classes = prepare_features(
            data,
            preprocessor_path=str(PROJECT_ROOT / "models" / "matchup_preprocessor.pkl"),
        )
    except Exception as e:
        log(f"  Error preparing features: {e}")
        return

    del data
    clear_mem()

    # Convert to float32 to reduce memory (models work fine with float32)
    log("  Converting features to float32 to reduce memory...")
    X = X.astype(np.float32)
    clear_mem()

    log(f"  Training on {len(X):,} samples (all data)")

    # Train ensemble with memory-efficient mode
    log("  Training binary ensemble (memory-efficient mode)...")
    output_dir = PROJECT_ROOT / "models" / "binary_ensemble"
    output_dir.mkdir(parents=True, exist_ok=True)

    ensemble = BinaryModelEnsemble(
        time_budget_per_model=150,  # 2.5 mins per model
        feature_selection=True,
        feature_selection_threshold=0.2,
        min_num_leaves=32,
        estimator_list=['lgbm', 'xgboost'],  # Exclude catboost - causes calibration issues
    )
    ensemble.fit(
        X, y,
        X_val=None,
        y_val=None,
        verbose=1,
        save_dir=output_dir,
        memory_efficient=True,  # Save models to disk, don't keep in memory
        retrain_full=True,  # Retrain on all data after finding hyperparameters
    )
    log(f"  Model saved to {output_dir}")
    log("  Model training complete")

    # Final cleanup
    del ensemble, X, y
    clear_mem()


def settle_auto_bets():
    """Settle pending auto bets using newly updated stats."""
    log("Settling pending auto bets...")

    try:
        from src.betting.settle_bets import settle_all_pending
        from src.betting.auto_bet import get_auto_bet_summary

        results = settle_all_pending()

        if results:
            wins = sum(1 for r in results if r['status'] == 'won')
            losses = sum(1 for r in results if r['status'] == 'lost')
            pushes = sum(1 for r in results if r['status'] == 'push')
            total_pnl = sum(r['pnl'] for r in results)
            log(f"  Settled {len(results)} bets: {wins}W-{losses}L-{pushes}P, P&L: ${total_pnl:+.2f}")
        else:
            log("  No bets to settle")

        # Show current auto-bet performance
        summary = get_auto_bet_summary()
        log(f"  Auto-bet record: {summary['wins']}W-{summary['losses']}L-{summary['pushes']}P")
        log(f"  Total P&L: ${summary['total_pnl']:+.2f} ({summary['roi']:.1f}% ROI)")

    except Exception as e:
        log(f"  Error settling bets: {e}")


def restart_streamlit_app():
    """Restart the Streamlit app to pick up new models."""
    import subprocess

    log("Restarting Streamlit app...")

    # Kill existing streamlit process
    subprocess.run(["pkill", "-f", "streamlit run src/betting"], capture_output=True)

    # Start new process
    subprocess.Popen(
        ["/Applications/miniconda3/envs/mlbenv/bin/streamlit", "run", "src/betting/streamlit_app.py"],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )

    log("  Streamlit app restarted")


def run_step(step_name: str) -> bool:
    """Run a single pipeline step. Returns True on success."""
    log(f"Running step: {step_name}")

    try:
        if step_name == "profiles":
            update_statcast_profiles()
        elif step_name == "rolling":
            update_rolling_stats()
        elif step_name == "retrain":
            retrain_models()
        elif step_name == "settle":
            settle_auto_bets()
        elif step_name == "restart":
            restart_streamlit_app()
        else:
            log(f"Unknown step: {step_name}")
            return False

        log(f"Step {step_name} complete")
        return True
    except Exception as e:
        log(f"Step {step_name} failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description="Daily data pipeline")
    parser.add_argument("--retrain", action="store_true", help="Retrain models after data update")
    parser.add_argument("--skip-profiles", action="store_true", help="Skip Statcast profiles update")
    parser.add_argument("--skip-rolling", action="store_true", help="Skip rolling stats update")
    parser.add_argument("--skip-settle", action="store_true", help="Skip auto-bet settlement")
    parser.add_argument("--step", type=str, help="Run single step: profiles, rolling, retrain, settle, restart")
    args = parser.parse_args()

    # Single step mode - run one step and exit
    if args.step:
        success = run_step(args.step)
        sys.exit(0 if success else 1)

    # Full pipeline mode
    log("=" * 60)
    log("Starting daily pipeline")
    log("=" * 60)

    try:
        if not args.skip_profiles:
            update_statcast_profiles()
            clear_mem()

        if not args.skip_rolling:
            update_rolling_stats()
            clear_mem()

        if args.retrain:
            retrain_models()
            clear_mem()

        # Settle pending auto bets (after stats are updated)
        if not args.skip_settle:
            settle_auto_bets()

        # Restart app to pick up new models
        restart_streamlit_app()

        log("=" * 60)
        log("Pipeline complete!")
        log("=" * 60)

        # Write success marker (can be monitored for staleness)
        success_file = PROJECT_ROOT / "logs" / "pipeline_last_success.txt"
        with open(success_file, "w") as f:
            f.write(datetime.now().isoformat())

        # Clear any previous failure marker
        failure_file = PROJECT_ROOT / "logs" / "pipeline_failure.txt"
        if failure_file.exists():
            failure_file.unlink()

    except Exception as e:
        log(f"Pipeline failed: {e}")
        import traceback
        tb_str = traceback.format_exc()
        print(tb_str)
        send_failure_notification(str(e), tb_str)
        sys.exit(1)


if __name__ == "__main__":
    main()
