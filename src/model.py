import pandas as pd
import numpy as np
from hmmlearn.hmm import GaussianHMM


def fit_regime_model(features_df: pd.DataFrame, n_regimes=2) -> tuple:
    """Trains unsupervised Gaussian HMM using raw core features."""
    print(f"Training unsupervised Gaussian HMM ({n_regimes} target states)...")

    feature_cols = ["spy_returns", "spy_variance", "vix_level"]
    X = features_df[feature_cols].values

    model = GaussianHMM(
        n_components=n_regimes, covariance_type="full", n_iter=100, random_state=42
    )
    model.fit(X)

    hidden_states = model.predict(X)

    state_vix_means = [
        features_df.loc[hidden_states == i, "vix_level"].mean()
        for i in range(n_regimes)
    ]
    high_vol_state = np.argmax(state_vix_means)

    sorted_states = np.where(hidden_states == high_vol_state, 1, 0)

    output_df = features_df.copy()
    output_df["regime_state"] = sorted_states

    return model, output_df
