import numpy as np


class learning():
    def __init__(self,xn:np.ndarray,tn:np.ndarray):
        self.xn=xn
        self.tn=tn
    def calc_z_vectors(self, dimension, sigma):
        X = np.asarray(self.xn, dtype=np.float64)
        d = X.shape[1]
        b = np.random.uniform(0.0, 2.0 * np.pi, size=(dimension,))
        V = np.random.normal(loc=0.0, scale=1.0 / sigma, size=(dimension, d))
        proj = X @ V.T + b          # (N, D)
        return np.sqrt(2.0 / dimension) * np.cos(proj)


