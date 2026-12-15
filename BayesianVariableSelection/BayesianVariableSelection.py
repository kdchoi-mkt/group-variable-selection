###################################################################
###### Latent Class Regression with Group Variable Selection ######
###################################################################

# Data Processing Tools
import pandas as pd
import numpy as np

from tqdm.auto import tqdm

# Math Objects
import time
from pathlib import Path
from numpy import nan as NULL
from scipy.stats import invgamma, uniform, norm, dirichlet, rv_discrete
from scipy.cluster import hierarchy
from scipy.spatial.distance import cdist, pdist, squareform

from statsmodels.api import OLS

# Inherit base object from Interface
from .BaseBayesianSelection import BaseSelection 

class BayesianVariableSelection(BaseSelection):
    def __init__(self, X: pd.DataFrame, y: pd.Series, weight = None, dist_type = 'cooccur', track = False):
        """Constructor of BayesianVariableSelection
        
        Parameter
        =========
        X: word occurrance matrix
        y: dependent variable (e.g. avg. rating)
        """
        self.X = X
        self.y = y
        self.dist_type = dist_type
        self.track = track
        
        if isinstance(weight, type(None)):
            weight = np.ones(y.shape)
        
        self.weight = weight
        
        if dist_type == 'correlate':
            self.X = self.X / weight[:, np.newaxis]
            # Intercept = 1
            self.X[:, 0] = 1

    def diagnose_model(self, sig = 0.05):
        """Diagnose whether the correlation between X and y are fertile to apply the correlation-based variable selection model.
        The method exploits statsmodels.regression.linear_model.OLS
        
        Parameter
        =========
        sig: significance score
        """
        result = OLS(exog = self.X, endog = self.y).fit().summary()
        
        model_param = pd.DataFrame(result.tables[1].data).iloc[1:, :]
        model_param.columns = ['variable', 'parameter', 'std_err', 't_stat', 'p_value', 'CI_low', 'CI_upp']
        model_param['p_value'] = model_param['p_value'].apply(lambda x: float(x))

        model_param['variable'] = np.linspace(0, len(model_param) - 1, len(model_param))
        model_param['variable'] = model_param['variable'].astype(int)

        # Remove Intercept
        return model_param.loc[(model_param['p_value'] < sig) & (model_param['variable'] > 0), :]
        
    def _get_z_draws(self):
        if hasattr(self, 'post_z'):
            return self.post_z
        return getattr(self, 'posterior', {}).get('z', [])

    def _on_slider_change(self, change):
        idx = change["new"]
        draws = self._get_z_draws()
        posterior_z = np.mean(draws[:idx], axis = 0) if idx > 0 else np.zeros((self.P, self.K))
        with self.track_fig.batch_update():
            for k in range(self.K):
                self.track_fig.data[k].x = posterior_z[:, k]
            
    def _initialize_visual(self):
        # Variable Selection Tracker
        if self.track == True:
            import ipywidgets as widgets
            from IPython.display import display
            import plotly.express as px
            import plotly.graph_objects as go

            # Disconnect older views before creating widgets for this kernel.
            if hasattr(self, 'slider'):
                try:
                    self.slider.unobserve(self._on_slider_change, names = 'value')
                except (ValueError, KeyError):
                    pass
            draws = self._get_z_draws()
            saved = len(draws)
            initial_z = np.mean(draws, axis = 0) if saved > 0 else np.zeros((self.P, self.K))
            self.track_fig = go.FigureWidget(
                px.histogram(initial_z, 
                             template = 'simple_white', 
                             width = 800, height = 500, nbins = 50, 
                             range_y = (0, self.P), range_x = (0, 1), 
                             barmode = 'group')
            )
            self.slider = widgets.IntSlider(value=saved, min=0, max=saved, step=1,
                           description='Iter', continuous_update=True)
            self.slider.observe(self._on_slider_change, names = 'value')
            
            self.track_fig.update_layout(title = "Real-time Variable Selection Distribution Tracker")
            
            display(widgets.VBox([self.track_fig, self.slider]))
            
    def _initialize_posterior(self):
        ## Instore posterior sampling
        ## Rules: Save x P x K
        Save, P, K = self.iteration, self.P, self.K
        N = self.N
        m = 1
        
        self.post_alp = list()
        self.post_z = list()
        self.post_mu = list()
        self.post_tau = list()
        self.post_w = list()
        self.post_sig_2 = list()
        self.post_d = list()
        self.post_px = list()
        self.post_H = list()
        self.post_nk = list()
        self.post_p = list()
                
        ## Neighborhood savings
        self.setid_T = list()
        
        self.p_dim = None
        self.joint_D = None

    def _get_nbhd_dtype(self):
        # Keep -1 for empty entries and all feature IDs, including the intercept.
        for dtype in (np.int16, np.int32, np.int64):
            if self.P - 1 <= np.iinfo(dtype).max:
                return dtype
        raise ValueError('Feature IDs exceed the supported neighborhood integer range')

    def _initialize_hyperparameters(self, hyperparameters):
        # Configure Hyperparameters about Priors
        if hyperparameters == None:
            self.sp1, self.sp2, self.r1, self.r2 = (1, 1, 1, 0.01)
            self.J = 0.01
        else:
            self.sp1 = hyperparameters['sp1']
            self.sp2 = hyperparameters['sp2']
            self.r1 = hyperparameters['r1']
            self.r2 = hyperparameters['r2']
            self.J = hyperparameters['J']
    
    def _initialize_estimates(self):
        P, K = self.P, self.K
        theta = np.ones(K)
        d = theta / np.sum(theta)
        
        self.tau_2 = np.full(
            fill_value = invgamma(self.sp1, scale = self.sp2).rvs(1),
            shape = P
        )
        self.sig_2 = invgamma(self.r1, scale = self.r2).rvs(1)
        
        self.w = 0.5
        z = np.where(
            uniform().rvs(size = (P, K)) > self.w, 1, 0
        )
        mu = norm().rvs(size = (P, K))
        H = np.random.choice(
            range(K), size = self.N, replace = True, p = d
        )
        
        ordered = self.reorder(mu, H, z, d)
        self.pack_main_estimates(ordered['mu'], ordered['H'], ordered['z'], ordered['d'])
                
    
    def initialize(self, segment_no, iteration = 2000, burnin = 2000, cutoff = 0.3, step = 10, random_seed = None,
                  hyperparameters: list = None):
        """Initialize parameters for word variable selection
        
        Parameter
        ========
        segment_no: # of latent segment
        iteration: # of iteration during MCMC
        burnin: # of iteration to drop out
        cutoff: percentile to classify co-occurrance word groups
        hyperparameters: about setting priors
        """
        # Model configuration
        self.K = segment_no
        self.cutoff = cutoff
        self.N, self.P = self.X.shape
        
        # MCMC iteration information
        self._initialize_iteration(iteration, burnin, step, random_seed)

        # Posterior savings
        self._initialize_posterior()
        
        # Configure hyperparamters
        self._initialize_hyperparameters(hyperparameters)

        # Initialize estimates
        self._initialize_estimates()
    
    def _unique(self, l, K):
        # Preserve segment IDs when an intermediate or first segment is empty.
        return np.unique(l), np.bincount(np.asarray(l, dtype=int), minlength=K)
    
    def _calculate_squ_term(self):
        X = self.X
        P, K = self.P, self.K
        mu, H, z, d = self.unpack_main_estimates()
        
        V = np.zeros(shape = (P, K))
        
        for k in range(K):
            idk = np.argwhere(H == k).reshape(-1)
            V[:, k] = (X[idk, :] ** 2).sum(axis = 0)        

        return V

    def unpack_main_estimates(self):
        return self.mu, self.H, self.z, self.d
    
    def pack_main_estimates(self, mu, H, z, d):
        self.mu = mu
        self.H = H
        self.z = z
        self.d = d
    
    def sample_sig2(self):
        mu, H, z, d = self.unpack_main_estimates()
        
        res = 0
        for k in range(self.K):
            idk = np.argwhere(H == k).reshape(-1)
            res += np.power(
                self.y[idk] - self.X[idk, :] @ mu[:, k], 2
            ).sum()
            
        sig_alpha = self.N / 2 + self.r1
        sig_beta = res / 2 + self.r2
        sig_2 = invgamma(sig_alpha, scale = sig_beta).rvs(1)
        
        return sig_2
    
    def sample_z_mu(self):
        # Recall Dimensions & Input Datas
        X, y = self.X, self.y
        V = self.V
        P = self.P
        sig_2, tau_2 = self.sig_2, self.tau_2
        mu, H, z, d = self.unpack_main_estimates()
        
        # Define nbhd_ids
        nbhd_ids = np.full(shape = (self.P, self.P, self.K), fill_value = -1,
                           dtype = self._get_nbhd_dtype())
        
        X1 = np.clip(self.X, 0, 1)
        
        for k in range(self.K):
            idk = np.argwhere(H == k).reshape(-1)
            X_k = X[idk, :]
            residual = y[idk] - X_k @ mu[:, k]
            
            if self.dist_type == 'cooccur':
                # self.distance is deprecated. Use scipy.spatial.distance
                # dist_mat = self.distance(X1[idk, :])
                
                dist_mat = squareform(pdist(X1[idk, :].T))
            elif self.dist_type == 'correlate':
                # A singleton returns a scalar from corrcoef. With fewer than
                # two rows, correlations are undefined: retain only self links.
                dist_mat = np.corrcoef(X_k, rowvar = False) if len(X_k) >= 2 else np.eye(P)
                dist_mat[np.isnan(dist_mat)] = 0
                np.fill_diagonal(dist_mat, 1)
            else:
                raise ValueError(f"Non-supportive dist_type, name: {self.dist_type}")
            
            for j in range(P):
                dis_mm = dist_mat[j, :]
                thq = np.quantile(dis_mm, self.cutoff)
                
                # index where data is seleceted by 'nbhd'
                if self.dist_type == 'cooccur':
                    set_id = np.where(dis_mm < thq)[0] 
                elif self.dist_type == 'correlate':
                    set_id = np.where(dis_mm > thq)[0] 
                
                set_values = z[set_id, k] if len(set_id) > 0 else np.array([])
                Zk_1 = np.sum(set_values == 1)
                
                if len(set_id) > 0:
                    nbhd_ids[j, :len(set_id), k] = set_id
                
                eps = residual + X_k[:, j] * mu[j, k]
                tmp_mean = np.sum(eps * X_k[:, j]) / sig_2
                tmp_var = V[j, k] / sig_2 + 1 / tau_2[j]
                
                logr = (-self.J * Zk_1) + \
                        0.5 * np.log(V[j, k] * tau_2[j] / sig_2 + 1) - \
                        (tmp_mean ** 2 / (2 * tmp_var))
                logr = np.clip(logr, a_min = -np.inf, a_max = 100)
                
                # Draw Z by log_r 
                z[j, k] = 1 if np.random.uniform() < 1 / (1 + np.exp(logr)) else 0

                # Sample mu
                if z[j, k] == 0:
                    mu[j, k] = 0
                else:
                    bjmu = tmp_mean / tmp_var
                    mu[j, k] = np.random.normal(bjmu, 1 / np.sqrt(tmp_var))[0]

                residual = eps - X_k[:, j] * mu[j, k]
                    
        return z, mu, nbhd_ids

                
    def sample_tau_2(self, z, mu):
        a_w = z.sum(axis = 1)
        b_w = (mu ** 2).sum(axis = 1)
        
        a_t = a_w / 2 + self.sp1
        b_t = np.diag((mu ** 2) @ z.T) / 2 + self.sp2
        
        tau_2 = invgamma(a_t, scale = b_t).rvs(self.P)
        
        return tau_2
    
    def sample_d(self, nk):
        if self.K == 1:
            return np.ones(1)

        d = np.random.dirichlet(nk + np.ones(self.K)).reshape(-1)

        return d
    
    def sample_H(self, mu, d):
        if self.K == 1:
            return np.zeros(self.N, dtype = int)

        # To broadcast calculation, use np.tile on Y and transpose it
        full_resid = np.tile(self.y, reps = (self.K, 1)).T - self.X @ mu
        
        # What Error?
        full_resid = full_resid.astype(float)
        
        wp = np.exp(-full_resid ** 2 / (2 * self.sig_2)) * d
        
        # Error Handling...
        EPS = 1e-5
        wp = np.where(np.isnan(wp), EPS, wp)
        prob_total = wp.sum(axis = 1)
        wp[prob_total == 0] = np.ones(self.K) / self.K
        
        # sample H
        H = np.array([np.random.choice(self.K, p = prob / prob.sum()) for prob in wp])
        return H
                
    def estimation(self):
        # Recall Dimensions & Input datas
        P, K = self.P, self.K
        X, y = self.X, self.y
        mu, H, z, d = self.unpack_main_estimates()
        
        # Calculate # of data point in each seg K 
        _, nk = self._unique(H, K)
        
        # Calculate variance
        self.V = self._calculate_squ_term()
        
        # Sample sigma_2
        self.sig_2 = self.sample_sig2()
        
        # Sample mu and z
        z, mu, nbhd_ids = self.sample_z_mu()
        
        # sample tau_2
        self.tau_2 = self.sample_tau_2(z, mu)
        
        # One segment keeps its initialized H = 0 and d = 1.
        if K > 1:
            d = self.sample_d(nk)
            H = self.sample_H(mu, d)
        
        # Reorder & save
        new_param = self.reorder(mu, H, z, d)
        self.pack_main_estimates(
            new_param['mu'], 
            new_param['H'], 
            new_param['z'], 
            new_param['d']
        )
        self.nk = np.bincount(self.H, minlength=K)
        self.nbhd_ids = nbhd_ids[:, :, new_param['order']]
        
    
    def saving(self, index):
        # The next Gibbs sweep mutates live arrays in place.
        self.post_z.append(self.z.copy())
        self.post_mu.append(self.mu.copy())
        self.post_tau.append(self.tau_2.copy())
        
        self.post_d.append(self.d.copy())
        self.post_H.append(self.H.copy())
        self.post_nk.append(self.nk.copy())
        self.setid_T.append(self.nbhd_ids.astype(self._get_nbhd_dtype(), copy = True))
        
        self.post_w.append(self.w)
        self.post_sig_2.append(np.copy(self.sig_2))
        
        # Reset Network Structure
        self.p_dim = None
        self.joint_D = None
        
        # Update Variable Selection Tracker
        if self.track == True:
            posterior_z = np.array(self.post_z).mean(axis = 0)
            with self.track_fig.batch_update():
                for k in range(self.K):
                    self.track_fig.data[k].x = posterior_z[:, k]
                self.slider.max += 1
                self.slider.value = self.slider.max
        
        
    def finalize(self):
        # Also compact histories loaded from older float64 model files.
        nbhd_dtype = self._get_nbhd_dtype()
        self.setid_T = [nbhd.astype(nbhd_dtype, copy = False) for nbhd in self.setid_T]
        self.posterior = {
            'z': np.array(self.post_z),
            'mu': np.array(self.post_mu),
            'tau2': np.array(self.post_tau),
            'd': np.array(self.post_d),
            'H': np.array(self.post_H),
            'nk': np.array(self.post_nk),
            'nbhd': np.array(self.setid_T, dtype = nbhd_dtype),
            'sig2': np.array(self.post_sig_2)
        }
        
        
        
    def drop_draws(self, burnin):
        step = self.step
        drop_index = burnin // step
        if drop_index < 0 or drop_index >= len(self.post_z):
            raise ValueError('burnin must retain at least one saved draw')
        for attr in ('post_z', 'post_mu', 'post_tau', 'post_d', 'post_H',
                     'post_nk', 'setid_T', 'post_w', 'post_sig_2'):
            setattr(self, attr, getattr(self, attr)[drop_index:])
        self.finalize()
        self.p_dim = None
        self.joint_D = None
        
        return self.posterior
        
        
    def find_membership(self):
        membership = list()
        for ind in range(self.N):
            tmp = self.posterior['H'][:, ind]
            labels, nk = np.unique(tmp, return_counts = True)
            membership.append(labels[nk.argmax()])
            
        return np.array(membership)

    def get_feature_schema(self):
        """Return the coordinate system used by public variable results."""
        N, P = self.X.shape
        return {
            'n_observations': N,
            'n_features': P,
            'intercept_feature_id': 0,
            'word_feature_ids': tuple(range(1, P)),
            'topic_label_kind': 'word_index',
            'dist_type': self.dist_type
        }

    def _check_result(self, seg_no):
        if not hasattr(self, 'posterior') or len(self.posterior['mu']) == 0:
            raise RuntimeError('Run fit before requesting posterior results')
        if not isinstance(seg_no, (int, np.integer)) or not 0 <= seg_no < self.K:
            raise ValueError('seg_no must identify an existing segment')

    def get_word_summary(self, seg_no, include_intercept = False):
        """Return posterior summaries with full X-column feature IDs."""
        self._check_result(seg_no)
        mu = self.posterior['mu'][:, :, seg_no]
        z = self.posterior['z'][:, :, seg_no]
        count = (z == 1).sum(axis = 0)
        selected_mean = np.divide(
            np.where(z == 1, mu, 0).sum(axis = 0), count,
            out = np.full(mu.shape[1], np.nan), where = count > 0
        )
        result = pd.DataFrame({
            'feature_id': np.arange(mu.shape[1]),
            'inclusion_probability': z.mean(axis = 0),
            'posterior_mean': mu.mean(axis = 0),
            'mean_if_selected': selected_mean,
            'posterior_sd': mu.std(axis = 0),
            'posterior_q025': np.quantile(mu, .025, axis = 0),
            'posterior_q975': np.quantile(mu, .975, axis = 0)
        })
        return result if include_intercept else result.iloc[1:].reset_index(drop = True)

    def _cluster_profiles(self, matrix, k):
        if not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError('k must be a positive integer')
        size = len(matrix)
        if size == 0:
            return {}
        if size == 1 or k == 1:
            return {0: list(range(size))}
        Z = hierarchy.linkage(pdist(matrix), method = 'complete')
        assignments = hierarchy.cut_tree(Z, n_clusters = min(k, size)).reshape(-1)
        return {int(group): np.flatnonzero(assignments == group).tolist()
                for group in np.unique(assignments)}

    def get_topic_result(self, seg_no, k = 2, cut = 0.95):
        """Return topic groups as full feature IDs, independent of intermediate caches."""
        self._check_result(seg_no)
        if not 0 <= cut <= 1:
            raise ValueError('cut must be between zero and one')
        p_dim = self.find_cooccurance_structure(cut)
        matrix, word_ids = BayesianVariableSelection.find_topic_by_seg(self, seg_no, p_dim, cut)
        feature_ids = np.asarray(word_ids, dtype = int) + 1
        groups = self._cluster_profiles(matrix, k)
        return {
            'segment': int(seg_no),
            'selected_feature_ids': feature_ids.copy(),
            'matrix': matrix.copy(),
            'groups': {group: tuple(int(feature_ids[j]) for j in positions)
                       for group, positions in groups.items()}
        }
    
    def find_network_structure(self):
        if self.joint_D is None:
            nbhd = self.posterior['nbhd']
            S, P, _, K = nbhd.shape
            joint_D = np.zeros(shape = (P, P, K))

            for k in range(K):
                for j in range(P):
                    neighbors = nbhd[:, j, :, k].reshape(-1)
                    neighbors = neighbors[neighbors >= 0].astype(int)
                    joint_D[j, :, k] = np.bincount(neighbors, minlength = P)
                np.fill_diagonal(joint_D[:, :, k], S)

            self.joint_D = joint_D

        return self.joint_D

    
    def find_cooccurance_structure(self, cut = 0.95):
        S, P, _, K = self.posterior['nbhd'].shape

        joint_D = self.find_network_structure()
        p_dim = np.zeros(shape = (P, P, K)) - 1

        tt = self.posterior_mean('z')

        for k in range(K):
            sel_t = np.where(tt[:, k] > cut)[0]

            for j in range(P):
                pdim = np.where(joint_D[j, :, k] > cut * S)[0]
                pdim0 = np.intersect1d(pdim, sel_t, assume_unique=True)

                if len(pdim0) > 0:
                    p_dim[j, 0:len(pdim0), k] = list(pdim0)

        self.p_dim = p_dim
            
        return self.p_dim
        
    def find_topic_by_seg(self, k, p_dim, cut = 0.95):
        """Find topic by segment.
        Segment no: 0 ~ K-1"""
        symm_M = np.zeros(shape = (self.P, self.P))
        tt = self.posterior_mean('z')
        
        for j in range(self.P):
            tmp_i = p_dim[j, :, k]
            tmp_i = tmp_i[tmp_i != -1]
            symm_M[j, tmp_i.astype(int)] = 1
        
        # Remove intercept information
        sel_t = np.where(tt[:, k] > cut)[0]
        sel_t -= 1
        sel_t = sel_t[sel_t >= 0]
        self.select_ind = sel_t
        
        # Remove intercept information
        symm_M = symm_M[1:, :][:, 1:] 
        symm_M0 = symm_M[sel_t.astype(int).tolist(), :][:, sel_t.astype(int).tolist()]
        return symm_M0, sel_t
    
    def find_correlation_by_seg(self, seg_no, cut = 0.95):
        p_dim = self.find_cooccurance_structure(cut)
        symm_M0, label = self.find_topic_by_seg(seg_no, p_dim, cut)
        sel_t = self.select_ind
        
        select_mu = np.mean(
            np.array(self.post_mu),
            where = (np.array(self.post_z) == 1),
            axis = 0
        )[1:, seg_no]
        post_z = np.array(self.post_z).mean(axis = 0)[1:, seg_no]
        
        return pd.DataFrame(
            data = [
                post_z,
                select_mu,
                self.posterior_mean('mu')[1:, seg_no]
            ],
            index = ['select_ratio', 'coef|z=1', 'coef']
        ).transpose().reset_index()

    def find_group_members(self, seg_no, k = 2, cut = 0.95):
        p_dim = self.find_cooccurance_structure(cut)
        symm_M0, label = self.find_topic_by_seg(seg_no, p_dim, cut)
        return self._cluster_profiles(symm_M0, k)
    
    def visualize_topic_seg(self, seg_no, k = 2, cut = 0.95):
        p_dim = self.find_cooccurance_structure(cut)
        symm_M0, label = self.find_topic_by_seg(seg_no, p_dim, cut)
        
        Z = hierarchy.linkage(symm_M0, method = 'complete', metric = 'euclidean')
        thres = Z[-(k-1), 2] - 1e-9

        import plotly.figure_factory as ff
        fig = ff.create_dendrogram(X = symm_M0, labels = label, color_threshold = thres, linkagefun = lambda _: Z)\
                .update_layout(width = 600, height = 400, template = 'simple_white',
                        title = f"Dendrogram about Seg {seg_no}")
        
        return fig
    
    def export_data(self, copy = True) -> pd.DataFrame:
        """
        Export data used in the code, in forms of pandas dataframe
        """
        X = pd.DataFrame(self.X, copy = copy)
        y = pd.Series(self.y, copy = copy)
        
        return (X, y)
    
    def export_weights(self, copy = True):
        """Return observation weights in the same row order as export_data."""
        return pd.Series(np.asarray(self.weight).reshape(-1), name = 'count', copy = copy)

    def resurrect_display(self, html_path = None):
        """Restore Jupyter widgets or export the saved draws to an interactive HTML tracker."""
        if not hasattr(self, 'P') or not hasattr(self, 'K'):
            raise RuntimeError('Run initialize before displaying the selection tracker')
        if html_path is not None:
            from .selection_tracker import selection_tracker_html
            draws = self._get_z_draws()
            if len(draws) == 0:
                draws = np.empty((0, self.P, self.K), dtype = int)
            path = Path(html_path)
            path.parent.mkdir(parents = True, exist_ok = True)
            path.write_text(selection_tracker_html(draws), encoding = 'utf-8')
            return path
        self.track = True
        self._initialize_visual()
        
    def visualize_heatmap(self, seg_no, k = 2, cut = 0.95):
        p_dim = self.find_cooccurance_structure(cut)
        symm_M0, label = self.find_topic_by_seg(seg_no, p_dim, cut)
        
        Z = hierarchy.linkage(symm_M0, method = 'complete', metric = 'euclidean')
        thres = Z[-(k-1), 2] - 1e-9

        # Initialize figure by creating upper dendrogram
        import plotly.figure_factory as ff
        fig = ff.create_dendrogram(symm_M0, orientation='bottom', labels = label, color_threshold = thres, linkagefun = lambda _: Z).update_layout(template = 'simple_white')
        for i in range(len(fig['data'])):
            fig['data'][i]['yaxis'] = 'y2'

        # Create Side Dendrogram
        import plotly.graph_objects as go
        dendro_side = ff.create_dendrogram(symm_M0, orientation='right', labels = label, color_threshold = thres, linkagefun = lambda _: Z).update_layout(template = 'simple_white')
        for i in range(len(dendro_side['data'])):
            dendro_side['data'][i]['xaxis'] = 'x2'
        
        # Add Side Dendrogram Data to Figure
        for data in dendro_side['data']:
            fig.add_trace(data)

        # Create Heatmap
        dendro_leaves = dendro_side['layout']['yaxis']['ticktext']
        data_dist = pdist(symm_M0)
        heat_data = pd.DataFrame(squareform(data_dist), index = label, columns = label)

        heat_data = heat_data.loc[dendro_leaves.tolist(),:]
        heat_data = heat_data.loc[:,dendro_leaves.tolist()]
        
        heatmap = [
            go.Heatmap(
                x = dendro_leaves,
                y = dendro_leaves,
                z = heat_data,
                colorscale = 'inferno',
                colorbar = {
                    'x': 1.2
                }
            )
        ]
        
        heatmap[0]['x'] = fig['layout']['xaxis']['tickvals']
        heatmap[0]['y'] = dendro_side['layout']['yaxis']['tickvals']
        
        # Add Heatmap Data to Figure
        for data in heatmap:
            fig.add_trace(data)
            
        # Edit Layout
        fig.update_layout({'width':800, 'height':800,
                                 'showlegend':False, 'hovermode': 'closest',
                                 },
            yaxis=dict(automargin=True),
            xaxis=dict(automargin=True))

        # # Edit xaxis
        fig.update_layout(xaxis={'domain': [.15, 1],
                                          'mirror': False,
                                          'showgrid': False,
                                          'showline': False,
                                          'zeroline': False,
                                          'ticks':""})

        # Edit xaxis2
        fig.update_layout(xaxis2={'domain': [0, .135],
                                           'mirror': False,
                                           'showgrid': False,
                                           'showline': False,
                                           'zeroline': False,
                                           'showticklabels': False,
                                           'ticks':""})

        # Edit yaxis
        fig.update_layout(yaxis={'domain': [0, .85],
                                          'mirror': False,
                                          'showgrid': False,
                                          'showline': False,
                                          'zeroline': False,
                                          'side': 'right',
                                          'showticklabels': True,
                                          'tickmode': "array",
                                          'tickvals': dendro_side['layout']['yaxis']['tickvals'],
                                          'ticktext': dendro_leaves
                                })

        # Edit yaxis2
        fig.update_layout(yaxis2={'domain':[.825, .975],
                                           'mirror': False,
                                           'showgrid': False,
                                           'showline': False,
                                           'zeroline': False,
                                           'showticklabels': False,
                                           'ticks':""})

        # Plot!
        return fig
