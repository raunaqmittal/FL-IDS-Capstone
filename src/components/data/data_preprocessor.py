import numpy as np
import pandas as pd


def variance_filter(df: pd.DataFrame, feature_cols: list) -> list:
    return [c for c in feature_cols if df[c].var() > 0]            # Step 3: drop zero-variance


def correlation_filter(df: pd.DataFrame, feature_cols: list, threshold: float = 0.95) -> list:
    corr = df[feature_cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop = {c for c in upper.columns if (upper[c] > threshold).any()}
    return [c for c in feature_cols if c not in drop]              # Step 4: Pearson pruning
