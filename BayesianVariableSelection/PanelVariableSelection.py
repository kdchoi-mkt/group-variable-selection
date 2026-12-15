###################################################################
###### Latent Class Regression with Shared Panel Membership #######
###################################################################

# Data Processing Tools
import pandas as pd
import numpy as np

# Math Objects
from scipy.special import logsumexp

# Inherit base object from BayesianVariableSelection
from .BayesianVariableSelection import BayesianVariableSelection


class PanelVariableSelection(BayesianVariableSelection):
    def __init__(self, X, y, weight = None, dist_type = 'cooccur', track = False, id_cols = None):
        """Constructor of PanelVariableSelection

        Parameter
        =========
        X: DataFrame containing ID columns and numeric regressors when id_cols is given.
           Include the intercept explicitly, as in BayesianVariableSelection.
        y: dependent variable in the same row order as X
        id_cols: column name or list of column names defining a shared membership.
                 None delegates to BayesianVariableSelection without preprocessing.
        """
        self.id_cols = id_cols

        if id_cols is not None:
            if isinstance(id_cols, str):
                id_cols = [id_cols]

            self.id_cols = id_cols.copy()

            # Preserve the first appearance of each ID, including composite IDs.
            entity_id = pd.MultiIndex.from_frame(X[id_cols])
            self.entity_index, entity_id = pd.factorize(entity_id, sort = False)
            self.entity_ids = entity_id.to_frame(index = False)
            self.entity_ids.columns = id_cols
            self.n_entities = len(entity_id)
            _, self.entity_first = np.unique(self.entity_index, return_index = True)

            # IDs are used for membership only, not for regression or neighborhoods.
            X = X.drop(columns = id_cols).to_numpy(dtype = float)
            y = np.asarray(y, dtype = float).reshape(-1)
            if len(y) != len(X):
                raise ValueError('X and y must have the same number of observations')
            if not np.isfinite(X).all() or not np.isfinite(y).all():
                raise ValueError('Regressors and y must contain finite numeric values')

            if weight is not None:
                weight = np.asarray(weight, dtype = float).reshape(-1)
                if len(weight) != len(X):
                    raise ValueError('weight must have one value per observation')

        super().__init__(X, y, weight, dist_type, track)

    def _initialize_estimates(self):
        # Reuse the original parameter draws and segment ordering.
        super()._initialize_estimates()

        if self.id_cols is not None:
            # Share the representative row's initial label within each ID.
            H_entity = self.H[self.entity_first]
            self.H = H_entity[self.entity_index]

    def sample_d(self, nk):
        if self.K == 1:
            return super().sample_d(nk)

        if self.id_cols is not None:
            # d describes the distribution of entities, rather than rows.
            H_entity = self.H[self.entity_first]
            nk = np.bincount(H_entity, minlength = self.K)

        return super().sample_d(nk)

    def sample_H(self, mu, d):
        if self.K == 1:
            return np.zeros(self.N, dtype = int)

        if self.id_cols is None:
            return super().sample_H(mu, d)

        # ID-level Segmentation
        full_resid = self.y[:, np.newaxis] - self.X @ mu
        row_loglik = -full_resid ** 2 / (2 * self.sig_2)

        entity_loglik = np.zeros(shape = (self.n_entities, self.K))
        np.add.at(entity_loglik, self.entity_index, row_loglik)

        # Include d once per entity; the common Gaussian constant cancels.
        with np.errstate(divide = 'ignore'):
            log_score = entity_loglik + np.log(d)
        log_prob = log_score - logsumexp(log_score, axis = 1, keepdims = True)
        prob = np.exp(log_prob)

        if not np.isfinite(prob).all():
            raise ValueError('Nonfinite membership probabilities; check residuals, sig_2, and d')

        H_entity = np.array([
            np.random.choice(self.K, p = p) for p in prob
        ])

        # 2. Row-level Expansion
        H = H_entity[self.entity_index]
        return H
