# import os
# import pandas as pd
from src.data_loader import fetch_macro_data, engineer_regime_features
from src.model import fit_regime_model
from src.strategy import run_portfolio_backtest


def main():
    # Configure backtest parameters spanning 2020 through 2024 to capture major macro events
    start_date = "2020-01-01"
    end_date = "2024-12-31"

    # 1. Run Data Ingestion and Engineering
    raw_df = fetch_macro_data(start_date, end_date)
    raw_df.to_csv("data/raw/macro_universe.csv", index=False)

    features_df = engineer_regime_features(raw_df)

    # 2. Run Unsupervised Gaussian HMM Training Engine
    hmm_model, final_matrix = fit_regime_model(features_df, n_regimes=2)

    # Cache processed matrix outputs
    final_matrix.to_csv("data/processed/regime_allocations.csv", index=False)
    print("Engineered data matrices successfully cached to data/processed/")

    # 3. Trigger Portfolio Event-Driven Backtest
    run_portfolio_backtest(final_matrix)


if __name__ == "__main__":
    main()
