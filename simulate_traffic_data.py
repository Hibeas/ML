"""
Augment traffic CSV with synthetic timestamps and adjusted delays.

Real records often cover only a short window (e.g. one hour on one day).
This script copies each row to new day/hour combinations and rescales
delay_seconds using typical rush-hour / weekend patterns so the regressor
can learn hour and day_of_week effects.
"""

import argparse
import sys
from datetime import timedelta

import numpy as np
import pandas as pd

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

# Relative congestion vs baseline (hour 14 weekday ~= 1.0)
HOUR_MULTIPLIERS = {
    0: 0.15,
    1: 0.12,
    2: 0.10,
    3: 0.10,
    4: 0.12,
    5: 0.20,
    6: 0.45,
    7: 1.15,
    8: 1.35,
    9: 1.25,
    10: 1.05,
    11: 1.00,
    12: 1.05,
    13: 1.10,
    14: 1.00,
    15: 1.15,
    16: 1.40,
    17: 1.50,
    18: 1.45,
    19: 1.20,
    20: 0.90,
    21: 0.70,
    22: 0.45,
    23: 0.25,
}

WEEKEND_MULTIPLIER = 0.82
NOISE_STD = 0.12


def delay_multiplier(hour: int, day_of_week: int) -> float:
    base = HOUR_MULTIPLIERS[hour]
    if day_of_week >= 5:
        base *= WEEKEND_MULTIPLIER
    return base


def status_from_delay(delay_seconds: float, magnitude: float) -> str:
    if delay_seconds >= 200 or magnitude >= 3:
        return "CRITICAL"
    if delay_seconds >= 80 or magnitude >= 2:
        return "WARNING"
    if delay_seconds >= 30 or magnitude >= 1:
        return "CONGESTION"
    if delay_seconds > 0:
        return "OK"
    return "CLEAR"


def simulate_row(row: pd.Series, new_ts: pd.Timestamp, rng: np.random.Generator) -> dict:
    hour = new_ts.hour
    dow = new_ts.dayofweek
    mult = delay_multiplier(hour, dow)
    noise = 1.0 + rng.normal(0, NOISE_STD)

    delay = max(0, int(round(row["delay_seconds"] * mult * noise)))
    length = max(0.0, float(row["length_meters"]) * mult * noise)
    magnitude = int(np.clip(round(row["magnitude"] * mult * noise), 0, 4))

    out = row.to_dict()
    out["timestamp"] = new_ts.strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")
    base_id = str(row["event_id"]).split("_sim_")[0]
    out["source_event_id"] = base_id
    out["event_id"] = f"{base_id}_sim_{new_ts.strftime('%Y%m%d_%H%M%S')}"
    out["delay_seconds"] = delay
    out["length_meters"] = round(length, 4)
    out["magnitude"] = magnitude
    out["status"] = status_from_delay(delay, magnitude)
    out["is_synthetic"] = True
    return out


def build_augmented_df(
    df: pd.DataFrame,
    days_back: int,
    hours: list[int],
    copies_per_record: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp", "lat", "lon"])

    if "is_synthetic" not in df.columns:
        df["is_synthetic"] = False
    if "source_event_id" not in df.columns:
        df["source_event_id"] = df["event_id"].astype(str).str.split("_sim_").str[0]

    originals = df[~df["is_synthetic"]].copy()
    if originals.empty:
        print("[-] Brak oryginalnych rekordów do augmentacji.")
        return df

    base_date = originals["timestamp"].max().normalize()
    day_offsets = list(range(1, days_back + 1))
    synthetic_rows: list[dict] = []

    print(
        f"[+] Augmentacja {len(originals)} rekordów x {copies_per_record} kopii "
        f"(losowe dni 1-{days_back}, godziny {hours[0]}-{hours[-1]})"
    )

    for _, row in originals.iterrows():
        for _ in range(copies_per_record):
            day_offset = int(rng.choice(day_offsets))
            hour = int(rng.choice(hours))
            minute = int(rng.integers(0, 60))
            second = int(rng.integers(0, 60))
            new_date = base_date - timedelta(days=day_offset)
            new_ts = new_date.replace(hour=hour, minute=minute, second=second, microsecond=0)
            synthetic_rows.append(simulate_row(row, new_ts, rng))

    synthetic_df = pd.DataFrame(synthetic_rows)
    combined = pd.concat([df, synthetic_df], ignore_index=True)
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate traffic data across days and hours.")
    parser.add_argument("--input", default="traffic_ml_dataset.csv")
    parser.add_argument("--output", default="traffic_ml_dataset_augmented.csv")
    parser.add_argument("--source-type", default="tomtom_traffic_api", help="Only augment this source (empty = all rows)")
    parser.add_argument("--days-back", type=int, default=21, help="How many past days to simulate")
    parser.add_argument(
        "--copies-per-record",
        type=int,
        default=5,
        help="Synthetic copies per original row (random day/hour)",
    )
    parser.add_argument(
        "--hours",
        default="6-22",
        help="Hours to simulate, e.g. '6-22' or '7,8,9,17,18'",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        df = pd.read_csv(args.input)
    except FileNotFoundError:
        print(f"[-] Nie znaleziono pliku: {args.input}")
        return

    if args.source_type:
        to_augment = df[df["source_type"] == args.source_type]
        keep = df[df["source_type"] != args.source_type]
    else:
        to_augment = df
        keep = pd.DataFrame(columns=df.columns)

    if "6-22" in args.hours and len(args.hours) <= 5:
        hours = list(range(6, 23))
    else:
        hours = [int(h.strip()) for h in args.hours.split(",") if h.strip()]

    rng = np.random.default_rng(args.seed)
    augmented_part = build_augmented_df(
        to_augment, args.days_back, hours, args.copies_per_record, rng
    )

    if not keep.empty:
        if "is_synthetic" not in keep.columns:
            keep["is_synthetic"] = False
        result = pd.concat([keep, augmented_part], ignore_index=True)
    else:
        result = augmented_part

    result.to_csv(args.output, index=False)

    real_count = (~result.get("is_synthetic", False)).sum() if "is_synthetic" in result.columns else len(result)
    synth_count = result["is_synthetic"].sum() if "is_synthetic" in result.columns else 0
    ts = pd.to_datetime(result["timestamp"], utc=True, errors="coerce")
    print(f"[+] Zapisano: {args.output}")
    print(f"[+] Rekordy: {len(result)} (oryginalne: {real_count}, syntetyczne: {synth_count})")
    print(f"[+] Zakres czasu: {ts.min()} -> {ts.max()}")
    print(f"[+] Unikalne godziny: {sorted(ts.dropna().dt.hour.unique().tolist())}")


if __name__ == "__main__":
    main()
