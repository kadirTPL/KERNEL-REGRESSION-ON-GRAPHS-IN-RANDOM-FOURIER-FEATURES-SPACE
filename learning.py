# learning.py
import numpy as np
from gsp import GraphSignalProcessor


class BatchRffKrg:
    def __init__(
        self,
        gsp_processor: GraphSignalProcessor,
        dimension: int,
        sigma: float,
        alpha: float = 0.0,
        beta: float = 0.0,
    ) -> None:
        self.gsp = gsp_processor
        self.dimension = dimension
        self.sigma = sigma
        self.alpha = alpha
        self.beta = beta

        self.V: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.Z_train: np.ndarray | None = None
        self.H_o: np.ndarray | None = None

    def _init_rff_params(self, input_dim: int) -> None:
        self.b = np.random.uniform(0.0, 2.0 * np.pi, size=(self.dimension,))
        self.V = np.random.normal(
            loc=0.0,
            scale=1.0 / self.sigma,
            size=(self.dimension, input_dim),
        )

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if self.V is None or self.b is None:
            self._init_rff_params(X_arr.shape[1])
        self.Z_train = self.transform(X_arr)
        return self.Z_train

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.V is None or self.b is None:
            raise RuntimeError("RFF parameters are not initialized. Call fit_transform first.")
        X_arr = np.asarray(X, dtype=np.float64)
        proj = X_arr @ self.V.T + self.b  # (N, D)
        return np.sqrt(2.0 / self.dimension) * np.cos(proj)

    def fit(self, X: np.ndarray, T: np.ndarray) -> np.ndarray:
        """Solves Eq. (12) in column-major vectorized form for H_o of shape (D, K)."""
        Z = self.fit_transform(X)          # (N, D)
        T_arr = np.asarray(T, dtype=np.float64)  # (N, K)
        K = T_arr.shape[1]
        D = self.dimension
        L = self.gsp.laplacian             # (K, K)

        ZtZ = Z.T @ Z                      # (D, D)
        B_rff = np.kron(np.eye(K), ZtZ + self.alpha * np.eye(D))
        C_rff = np.kron(self.beta * L, ZtZ)

        rhs = (Z.T @ T_arr).reshape(-1, order="F")
        vec_H = np.linalg.solve(B_rff + C_rff, rhs)
        self.H_o = vec_H.reshape((D, K), order="F")
        return self.H_o

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.H_o is None:
            raise RuntimeError("Model is not fitted. Call fit first.")
        Z_test = self.transform(X)         # (N_test, D)
        return Z_test @ self.H_o           # (N_test, K)






class ClassicalBatchKrg:
    def __init__(self, gsp_processor:GraphSignalProcessor, sigma: float, alpha: float, beta: float,jitter: float = 1e-8,): 
        self.gsp=gsp_processor
        self.sigma=sigma
        self.alpha=alpha
        self.beta=beta
        self.jitter=jitter
        self.dual_weights=None
        self.x_train=None

    def _gaussian_kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        X1 = np.asarray(X1, dtype=np.float64)
        X2 = np.asarray(X2, dtype=np.float64)
        # ||x_i - x_j||^2 = ||x_i||^2 + ||x_j||^2 - 2 * x_i @ x_j.T
        sq_norms_1 = np.sum(X1 ** 2, axis=1, keepdims=True)       # (N1, 1)
        sq_norms_2 = np.sum(X2 ** 2, axis=1, keepdims=True).T     # (1, N2)
        sq_dist = np.maximum(sq_norms_1 + sq_norms_2 - 2.0 * (X1 @ X2.T), 0.0)
        return np.exp(-sq_dist / (2.0 * self.sigma ** 2))

    def fit(self, X: np.ndarray, T: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        T_arr = np.asarray(T, dtype=np.float64)

        self.x_train = X_arr
        K_train = self._gaussian_kernel(X_arr, X_arr)
        N, K = T_arr.shape
        I_N = np.eye(N, dtype=np.float64)
        I_K = np.eye(K, dtype=np.float64)

        K_reg = K_train + self.jitter * I_N if self.jitter > 0.0 else K_train
        B = np.kron(I_K, K_reg + self.alpha * I_N)
        C = np.kron(self.beta * self.gsp.laplacian, K_reg)

        rhs = T_arr.reshape(-1, order="F")
        psi_vec = np.linalg.solve(B + C, rhs)
        self.dual_weights = psi_vec.reshape((N, K), order="F")
        return self.dual_weights

    def predict(self, X: np.ndarray) -> np.ndarray: 
        if self.x_train is None or self.dual_weights is None:
            raise RuntimeError("Model is not fitted. Call fit first.")
        K_test=self._gaussian_kernel(X,self.x_train)
        return K_test@self.dual_weights    