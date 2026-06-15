import pandas as pd
import yfinance as yf
import numpy as np


def fetch_macro_data(start_date: str, end_date: str) -> pd.DataFrame:
    """Downloads historical EOD data for the macro asset universe."""
    tickers = {"spy": "SPY", "gld": "GLD", "ief": "IEF", "vix": "^VIX"}

    print("Ingesting historical cross-asset market matrices...")
    data_frames = []

    for key, ticker in tickers.items():
        df = yf.download(ticker, start=start_date, end=end_date)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index()
        df.columns = [col.lower() for col in df.columns]

        df = df[["date", "close"]].rename(columns={"close": key})
        data_frames.append(df)

    master_df = data_frames[0]
    for next_df in data_frames[1:]:
        master_df = pd.merge(master_df, next_df, on="date", how="inner")

    return master_df


def engineer_regime_features(df: pd.DataFrame) -> pd.DataFrame:
    """Applies original feature engineering to extract baseline structural metrics."""
    print("Executing statistical feature extraction pipeline...")
    processed_df = df.copy()

    processed_df["spy_returns"] = np.log(
        processed_df["spy"] / processed_df["spy"].shift(1)
    )
    processed_df["spy_variance"] = processed_df["spy_returns"].rolling(window=5).var()
    processed_df["vix_level"] = processed_df["vix"]

    processed_df = processed_df.dropna().reset_index(drop=True)
    return processed_df
