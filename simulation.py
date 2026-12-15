"""Generate two-segment Gaussian regressions for model recovery tests."""
import numpy as np
import pandas as pd


def simulate(n_entities=80, repeats=4, sigma=0.45, seed=42):
    """Return shuffled design (including ID), response, row labels and true beta.

    repeats=1 gives independent cross-sectional observations. With repeats>1,
    all observations from the same entity share one latent segment.
    """
    rng = np.random.default_rng(seed)
    beta = np.array([
        [-2.0,  2.0],  # intercept, ordered as in BaseSelection.reorder
        [ 1.5,  0.0],
        [-1.2,  0.0],
        [ 0.0, -1.5],
        [ 0.0,  1.2],
        [ 0.9, -0.9],
        [ 0.0,  0.0],
        [ 0.0,  0.0],
        [ 0.0,  0.0],
    ])
    ids = rng.permutation(np.repeat(np.arange(n_entities), repeats))
    segment = rng.permutation(np.arange(n_entities) % 2)[ids]
    # Binary occurrence indicators with correlated pairs.
    x = rng.binomial(1, 0.45, size=(len(ids), len(beta) - 1))
    for j in (1, 3, 6):
        copy = rng.random(len(ids)) < 0.35
        x[copy, j] = x[copy, j - 1]
    X = pd.DataFrame(x, columns=[f"x{i+1}" for i in range(x.shape[1])])
    X.insert(0, "const", 1.0)
    signal = (X.to_numpy() * beta[:, segment].T).sum(axis=1)
    y = signal + rng.normal(0, sigma, len(ids))
    X.insert(0, "id", ids)
    return X, y, segment, beta
