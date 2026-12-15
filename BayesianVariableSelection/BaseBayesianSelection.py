import gzip
import pickle
import tempfile
from pathlib import Path

import numpy as np
from tqdm import tqdm

class BaseSelection(object):
    def __init__(self):
        pass

    def __getstate__(self):
        # Widgets hold notebook callbacks; retain the numerical model state.
        state = self.__dict__.copy()
        state.pop('track_fig', None)
        state.pop('slider', None)
        if 'track' in state:
            state['track'] = False
        return state

    def save(self, path):
        """Save the model and computed caches to .pkl or compressed .pkl.gz.

        The original object keeps its tracker. The saved object has track=False.
        Existing files are replaced after serialization completes successfully.
        """
        path = Path(path)
        path.parent.mkdir(parents = True, exist_ok = True)
        with tempfile.NamedTemporaryFile(dir = path.parent, prefix = path.name + '.',
                                         suffix = '.tmp', delete = False) as file:
            temporary = Path(file.name)

        try:
            compressed = path.suffix.lower() == '.gz'
            open_file = gzip.open if compressed else open
            options = {'compresslevel': 1} if compressed else {}
            with open_file(temporary, 'wb', **options) as file:
                pickle.dump(self, file, protocol = pickle.HIGHEST_PROTOCOL)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok = True)

        return path

    @classmethod
    def load(cls, path):
        """Load a trusted pickle and retain its original estimator class.

        Plain and gzip pickles are detected from their contents. Loading does
        not restore or change NumPy's global random-number generator state.
        """
        path = Path(path)
        with path.open('rb') as file:
            compressed = file.read(2) == b'\x1f\x8b'
        open_file = gzip.open if compressed else open
        with open_file(path, 'rb') as file:
            model = pickle.load(file)
        if not isinstance(model, cls):
            raise TypeError('Expected %s, found %s' % (cls.__name__, type(model).__name__))
        return model
    
    def _initialize_iteration(self, iteration, burnin, step, random_seed = None):
        self.iteration = iteration
        self.burnin = burnin
        self.step = step
        self.random_seed = random_seed
        
        if random_seed == None:
            pass
        else:
            np.random.seed(random_seed)

    def estimation(self):
        """Interface about estimation function
        
        MCMC iteration calls estimation() function when fit() function is called.
        You should override estimation function to work with the Selection object.
        """
        pass
        
    def saving(self, position):
        """Interface about saving function
        
        When the iteration exceed burnin phase, then posterior draws will be saved by calling saving() function.
        You should override saving function to save posterior results.
        """
        pass
    
    def finalize(self):
        """Interface about finalizing MCMC chains."""
        pass
    
    def _initialize_visual(self):
        """Interface about visualizing MCMC chains"""
        pass
    
    def fit(self):
        """Conduct MCMC iteration.
        
        Inherited object need to edit estimation() and saving() function.
        """
        self._initialize_visual()
        
        # MCMC Iteration Procedure
        for index in tqdm(range(self.iteration + self.burnin)):
            self.estimation()
            
            if (index >= self.burnin) & ((index - self.burnin) % self.step == 0):
                self.saving((index - self.burnin) / self.step)
        
        self.finalize()
        
    def update(self, iteration):
        """Update and save the posterior result with new iteration without initialize.
        Note: If the dimension for each saving objects are already specified, then the update function won't work.
        """
        for index in tqdm(range(iteration)):
            self.iteration += 1
            self.estimation()
            
            if index % self.step == 0:
                self.saving(index)
            
        self.finalize()
    
    def reorder(self, mu, H, z, d):
        """
        Reorder mu, H, z, d by the values in mu.

        Parameters:
            mu (np.ndarray): p x K matrix
            H (np.ndarray): 1D array of length n
            z (np.ndarray): p x K matrix
            d (np.ndarray): 1D array of length K

        Returns:
            dict: Reordered versions of mu, H, z, d
        """
        
        mu = mu.copy()
        H = H.copy()
        d = d.copy()
        z = z.copy()
        order = np.arange(mu.shape[1])

        K = mu.shape[1]
        p = mu.shape[0]
        n = len(H)

        stop = False
        l = np.arange(K)  # Equivalent to 1:K in R

        for i in range(p):
            if stop:
                break

            lc = l[np.argsort(mu[i, l])]

            # Temporary copies
            mutemp = mu.copy()
            Htemp = H.copy()
            dtemp = d.copy()
            ztemp = z.copy()
            ordertemp = order.copy()

            for t, idx in enumerate(lc):
                mu[:, l[t]] = mutemp[:, idx]
                z[:, l[t]] = ztemp[:, idx]
                H[Htemp == idx] = l[t]
                d[l[t]] = dtemp[idx]
                order[l[t]] = ordertemp[idx]

            l = np.sort(l[mu[i, l] == 0])
            if len(l) <= 1:
                stop = True

        return {"mu": mu, "H": H, "z": z, "d": d, "order": order}

    def posterior_mean(self, attr: str):
        """Compute the posterior mean for each estimates.
        
        Parameters
        =========
        attr: attributes for estimation (e.g. mu, z, ...)
        """
        
        return self.posterior[attr].mean(axis = 0)
        
    
    def distance(self, vectors: np.ndarray, p: float = 1) -> np.ndarray:
        """
        Compute the pairwise Lp-norm distance matrix for a set of column vectors without explicit loops.

        Parameters:
            vectors (np.ndarray): A 2D array of shape (dim, N) where each column is a vector.
            p (float): The order of the norm (default is 2, Euclidean distance).

        Returns:
            np.ndarray: A 2D array of shape (N, N) containing pairwise distances.
        """
        # Expand dimensions for broadcasting
        vectors_expanded = vectors[:, :, np.newaxis]  # Shape (dim, N, 1)
        diffs = vectors_expanded - vectors_expanded.transpose(0, 2, 1)  # Shape (dim, N, N)

        # Compute Lp norm distances
        distance_matrix = np.linalg.norm(diffs, ord=p, axis=0)

        return distance_matrix
