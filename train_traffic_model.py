import argparse
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

TARGET = "delay_seconds"
FEATURES = ["lat", "lon", "hour", "day_of_week", "is_weekend"]

# ZTM reports bus speed, not road delay — map slow speed -> congestion proxy (seconds).
ZTM_FREE_FLOW_KMH = 35.0
ZTM_MAX_DELAY = 350


def parse_timestamps(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, format="mixed", errors="coerce")


def ztm_delay_proxy(speed_kmh: float) -> int:
    speed = max(0.0, float(speed_kmh or 0))
    if speed >= ZTM_FREE_FLOW_KMH:
        return 0
    ratio = 1.0 - speed / ZTM_FREE_FLOW_KMH
    return int(min(ZTM_MAX_DELAY, round(ratio * ZTM_MAX_DELAY)))


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = parse_timestamps(df["timestamp"])
    df = df.dropna(subset=["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    return df


def base_event_id(df: pd.DataFrame) -> pd.Series:
    if "source_event_id" in df.columns:
        return df["source_event_id"].fillna(df["event_id"])
    return df["event_id"].astype(str).str.split("_sim_").str[0]


def label_tomtom_rows(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_proxy_label"] = False
    df["label_source"] = np.where(df["is_synthetic"], "tomtom_synthetic", "tomtom_real")
    return df


def prepare_ztm_rows(ztm: pd.DataFrame) -> pd.DataFrame:
    ztm = ztm.dropna(subset=["speed_kmh"]).copy()
    ztm["delay_seconds"] = ztm["speed_kmh"].apply(ztm_delay_proxy)
    ztm["is_synthetic"] = False
    ztm["is_proxy_label"] = True
    ztm["label_source"] = "ztm_proxy"
    return ztm


def load_dataset(path: str, include_ztm: bool = False) -> pd.DataFrame:
    try:
        raw = pd.read_csv(path, low_memory=False)
    except FileNotFoundError:
        return pd.DataFrame()

    before = len(raw)
    raw = raw.dropna(subset=["lat", "lon", "timestamp"])

    if "is_synthetic" not in raw.columns:
        raw["is_synthetic"] = False

    tomtom = raw[raw["source_type"] == "tomtom_traffic_api"].copy()
    tomtom = label_tomtom_rows(tomtom)
    parts = [tomtom]

    ztm_count = 0
    if include_ztm:
        ztm = prepare_ztm_rows(raw[raw["source_type"] == "public_transit_gps"])
        ztm_count = len(ztm)
        if not ztm.empty:
            parts.append(ztm)

    df = pd.concat(parts, ignore_index=True)
    df = add_time_features(df)

    dropped = before - len(df)
    if dropped:
        print(f"[!] Odrzucono {dropped} wierszy (brak współrzędnych / zły timestamp / inne źródła).")
    if include_ztm:
        print(f"[+] Do treningu dodano {ztm_count} rekordów ZTM (proxy delay z speed_kmh).")

    return df


def split_data(df: pd.DataFrame, test_size: float, random_state: int, split_mode: str):
    groups = base_event_id(df)

    if split_mode == "random":
        return train_test_split(
            df[FEATURES],
            df[TARGET],
            test_size=test_size,
            random_state=random_state,
        )

    if split_mode == "group":
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(splitter.split(df, groups=groups))
        X_train = df.iloc[train_idx][FEATURES]
        X_test = df.iloc[test_idx][FEATURES]
        y_train = df.iloc[train_idx][TARGET]
        y_test = df.iloc[test_idx][TARGET]
        return X_train, X_test, y_train, y_test

    if split_mode == "real-holdout":
        test = df[df["label_source"] == "tomtom_real"]
        train = df[df["label_source"].isin(["tomtom_synthetic", "ztm_proxy"])]
        if test.empty:
            raise ValueError("Brak realnych rekordów TomTom do testu (label_source=tomtom_real).")
        if train.empty:
            raise ValueError(
                "Brak danych treningowych. Uruchom simulate_traffic_data.py i/lub --include-ztm."
            )
        return train[FEATURES], test[FEATURES], train[TARGET], test[TARGET]

    raise ValueError(f"Nieznany split_mode: {split_mode}")


def print_dataset_summary(df: pd.DataFrame) -> None:
    counts = df["label_source"].value_counts().to_dict()
    print(f"[+] Rekordy łącznie: {len(df)} | źródła: {counts}")
    print(f"[+] Godziny: {sorted(df['hour'].unique().tolist())}")
    print(f"[+] Dni tygodnia: {sorted(df['day_of_week'].unique().tolist())}")
    print(f"[+] Zakres czasu: {df['timestamp'].min()} -> {df['timestamp'].max()}")
    if "ztm_proxy" in counts:
        ztm = df[df["label_source"] == "ztm_proxy"]
        print(
            f"[+] ZTM proxy delay: średnia {ztm['delay_seconds'].mean():.1f}s, "
            f"mediana {ztm['delay_seconds'].median():.1f}s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train traffic delay regressor.")
    parser.add_argument(
        "--dataset",
        default="traffic_ml_dataset_augmented.csv",
        help="CSV path (use traffic_ml_dataset.csv for raw data only)",
    )
    parser.add_argument(
        "--include-ztm",
        action="store_true",
        help="Dodaj dane ZTM (public_transit_gps) z proxy delay wyliczonym ze speed_kmh",
    )
    parser.add_argument(
        "--split",
        choices=["group", "random", "real-holdout"],
        default="real-holdout",
        help="real-holdout=test tylko na real TomTom, train=synthetic (+ opcjonalnie ZTM)",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"[+] Wczytywanie zbioru danych {args.dataset} pod kątem REGRESJI...")
    df = load_dataset(args.dataset, include_ztm=args.include_ztm)
    if df.empty:
        fallback = "traffic_ml_dataset.csv"
        if args.dataset != fallback:
            print(f"[-] Brak {args.dataset}, próbuję {fallback}...")
            df = load_dataset(fallback, include_ztm=args.include_ztm)
        if df.empty:
            print("[-] Brak pliku datasetu.")
            return

    if len(df) < 100:
        print("[-] Za mało danych do wyszkolenia sensownego modelu regresji.")
        return

    print_dataset_summary(df)
    print(f"[+] Trenujemy model do prognozowania kolumny: '{TARGET}'")
    print(f"[+] Cechy wejściowe (Spatio-Temporal): {FEATURES}")
    print(f"[+] Podział danych: {args.split}")
    if args.include_ztm:
        print("[!] ZTM używa proxy delay — metryki liczymy tylko na realnych danych TomTom.")

    try:
        X_train, X_test, y_train, y_test = split_data(
            df, test_size=args.test_size, random_state=args.seed, split_mode=args.split
        )
    except ValueError as exc:
        print(f"[-] {exc}")
        return

    if args.split == "real-holdout":
        train_mask = df["label_source"].isin(["tomtom_synthetic", "ztm_proxy"])
        train_breakdown = df.loc[train_mask, "label_source"].value_counts().to_dict()
        print(f"[+] Train: {len(X_train)} wierszy | skład: {train_breakdown}")
    else:
        print(f"[+] Train: {len(X_train)} wierszy")
    print(f"[+] Test: {len(X_test)} wierszy (tylko real TomTom w trybie real-holdout)")

    print("[+] Rozpoczynanie treningu Random Forest Regressor...")
    model = RandomForestRegressor(
        n_estimators=150, max_depth=12, random_state=args.seed, n_jobs=-1
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print("\n" + "=" * 20 + " METRYKI JAKOŚCI PROGNOZY (REGRESJA) " + "=" * 20)
    print(f"Średni błąd bezwzględny (MAE): {mae:.2f} sekund (myli się o ok. {mae / 60:.1f} min)")
    print(f"Pierwiastek błędu średniokwadratowego (RMSE): {rmse:.2f} sekund")
    print(f"Współczynnik determinacji (R2 Score): {r2:.4f}")
    print("=" * 75)

    importances = dict(zip(FEATURES, model.feature_importances_.round(3)))
    print(f"[+] Ważność cech: {importances}")

    model_path = "traffic_delay_regressor.pkl"
    joblib.dump(model, model_path)
    print(f"[+] SUKCES! Model predykcji opóźnień zapisany w: '{model_path}'")


if __name__ == "__main__":
    main()
