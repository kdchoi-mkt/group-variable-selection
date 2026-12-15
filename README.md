# Bayesian Group Variable Selection

This package provides a Python implementation of the model proposed by Kim, Lee, and McCulloch (2024).

> Kim, S., Lee, S., & McCulloch, R. (2024). A topic-based segmentation model for identifying segment-level drivers of star ratings from unstructured text reviews. *Journal of Marketing Research, 61*(6), 1132–1151.

The original R code was provided by `sunghoon-cloud`.

## Quick start

Use `BayesianVariableSelection` to estimate a segment for each observation. Use `PanelVariableSelection` when repeated observations from the same entity should share a segment.

```python
from BayesianVariableSelection.BayesianVariableSelection import BayesianVariableSelection
from BayesianVariableSelection.PanelVariableSelection import PanelVariableSelection

# X is a numeric NumPy array with a first column of ones for the intercept.
# y is a one-dimensional NumPy array with one value per row of X.
bvs = BayesianVariableSelection(X, y)

# df is a pandas DataFrame with an ID column followed by the columns of X.
panel = PanelVariableSelection(df, y, id_cols="id")

for model in (bvs, panel):
    model.initialize(segment_no=2, iteration=600, burnin=400, step=2, random_seed=123)
    model.fit()

    beta = model.posterior_mean("mu")
    selection_prob = model.posterior_mean("z")  # selection posterior mean
    selected = selection_prob[1:] >= 0.87  # exclude the intercept
    labels = model.find_membership()
    summary = model.get_word_summary(seg_no=0, include_intercept=True)
```

## API reference

### Model configuration

Both models take `X` and `y` in the same row order. The first predictor column must contain ones for the intercept.

| Parameter | Description |
| --- | --- |
| `dist_type="cooccur"` | Define each word’s neighborhood using Euclidean distances between word occurrence vectors. Use `"correlate"` to define neighborhoods using pairwise correlations. |
| `weight=None` | In correlation mode, the model divides each row by its weight and resets the intercept to one. For counts aggregated by store, use the number of reviews per store. Weights default to one. |
| `track=False` | Set to `True` to plot the distribution of running selection posterior means in Jupyter. |
| `id_cols=None` | For `PanelVariableSelection`, pass a column name or a list of names to identify entities. The model excludes these columns from the regression. With `None`, it estimates membership separately for each row. |

### `model.initialize()` and `model.fit()`

Call `initialize()` to configure the sampler, then call `fit()` to run it.

| Parameter | Description |
| --- | --- |
| `segment_no` | Number of latent segments. |
| `burnin=2000` | Number of initial iterations to discard. |
| `iteration=2000` | Number of iterations to run after burn-in, before thinning. |
| `step=10` | Save the first draw after burn-in and then one draw every `step` iterations. The quick start retains 300 draws. |
| `cutoff=0.3` | Quantile used to define each word’s neighborhood. In `"cooccur"` mode, distances must fall below this quantile. In `"correlate"` mode, correlations must exceed it. |
| `random_seed=None` | Set an integer seed to reproduce a sampling run. |
| `hyperparameters=None` | Pass a dictionary to override the defaults shown below. |

```python
hyperparameters = {
    "sp1": 1,
    "sp2": 1,
    "r1": 1,
    "r2": 0.01,
    "J": 0.01,
}
```

Increasing `J` makes a word more likely to be selected when more of its neighbors are already selected.

### Posterior results

- `model.posterior_mean("mu")` returns the posterior mean of each regression coefficient. Rows correspond to predictors and columns to segments.
- `model.posterior_mean("z")` returns the selection posterior mean for each predictor and segment. The quick start selects predictors with a mean of at least 0.87.
- `model.find_membership()` returns the most frequently sampled segment for each row. Rows with the same panel ID share a segment.
- `model.get_word_summary(seg_no=0)` summarizes selection and coefficient estimates for the first segment. Set `include_intercept=True` to include the intercept.

### Topics and dendrograms

- `model.find_topic_by_seg(k, p_dim, cut=0.95)` returns the neighborhood matrix and word indices for segment `k`. Obtain `p_dim` from `model.find_cooccurance_structure(cut)` using the same threshold.
- `model.visualize_topic_seg(seg_no=0, k=2, cut=0.95)` returns a Plotly dendrogram for the first segment. Here, `k` is the number of clusters. Words that merge at lower heights have more similar neighborhood profiles.

These topic methods use a strict `> cut` comparison for both the selection posterior mean and the fraction of draws in which a word appears in a neighborhood.
