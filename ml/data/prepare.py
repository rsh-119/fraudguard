
import pandas as pd
import numpy as np
from pathlib import Path

def load_and_prepare(csv_path: str) -> pd.DataFrame:
    """Load raw Sparkov CSV and prepare for feature engineering."""
    
    df = pd.read_csv(csv_path)
    
    # Drop unnamed index column if present (from bad to_csv)
    if df.columns[0].startswith("Unnamed"):
        df = df.drop(columns=df.columns[0])
    
    print(f"loaded {df.shape[0]:,} rows")
    
    # Parse timestamp (critical!)
    df["ts"] = pd.to_datetime(df["trans_date_trans_time"], utc=True)
    
    # CRITICAL: sort by timestamp ascending
    # Velocity and geo features only make sense if we process in time order
    df = df.sort_values("ts").reset_index(drop=True)
    print(f"sorted by timestamp: {df['ts'].min()} -> {df['ts'].max()}")
    
    # Card ID as string (avoid float precision issues)
    df["card_id"] = df["cc_num"].astype(str)
    
    # Map state to 'country' (this dataset is all US, so state = region).
    # NOTE: `state` is the cardholder's HOME state (constant per card), so the
    # is_new_country feature stays ~0 on this dataset. Activating it would require
    # deriving region from merchant coords (reverse geocoding) — out of scope here.
    df["country"] = df["state"]

    # Transaction location = MERCHANT location (where the card was actually used).
    # The raw lat/long are the cardholder's HOME address (constant per card) and
    # therefore give zero geo signal. merch_lat/merch_long vary per transaction and
    # power the impossible-travel features (geo_distance_from_last, speed_kmh).
    df["lat"] = df["merch_lat"]
    df["long"] = df["merch_long"]

    # Keep only columns we need; drop identifiers
    # Keep: ts, card_id, amt, merchant, category, lat, long, country, is_fraud
    keep_cols = ["ts", "card_id", "amt", "merchant", "category",
                 "lat", "long", "country", "is_fraud"]
    df = df[keep_cols]
    
    print(f"final shape: {df.shape}")
    print(f"fraud rate: {df['is_fraud'].mean():.4%}")
    
    return df


if __name__ == "__main__":
    # Test: load from your local path
    csv_path = Path(__file__).parent / "raw" / "fraudTest.csv"
    df = load_and_prepare(str(csv_path))
    print("\nFirst few rows:")
    print(df.head())
    print("\nData types:")
    print(df.dtypes)