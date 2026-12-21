"""Batch Kernel Regression on Graphs (RFF, Classical dual, and Spectral baselines).

Implements the batch Random Fourier Features KRG formulation (Elias et al.,
ICASSP 2021), the classical dual KRG baseline (Venkitaraman et al., 2019),
and an eigendecomposition-based spectral variant that inherits shared
serialization and chunked inference utilities.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from gsp import GraphSignalProcessor


def _solve_with_jitter_fallback(
    matrix: np.ndarray,
    rhs: np.ndarray,
    base_jitter: float = 1e-8,
    max_attempts: int = 5,
) -> np.ndarray:
    """Solve a linear system with progressive diagonal jitter fallback.

    Parameters
    ----------
    matrix : np.ndarray
        Square coefficient matrix of shape ``(M, M)``.
    rhs : np.ndarray
        Right-hand side vector or matrix of shape ``(M,)`` or ``(M, P)``.
    base_jitter : float, default=1e-8
        Initial diagonal perturbation used after a ``LinAlgError``.
    max_attempts : int, default=5
        Maximum number of jittered ``np.linalg.solve`` retries before
        falling back to least squares.

    Returns
    -------
    np.ndarray
        Solution array in ``np.float64`` matching ``rhs`` leading shape.
    """
    matrix_f64 = np.ascontiguousarray(matrix, dtype=np.float64)
    rhs_f64 = np.asarray(rhs, dtype=np.float64)
    size = matrix_f64.shape[0]
    jitter = 0.0

    for attempt in range(max_attempts):
        candidate = matrix_f64.copy()
        if jitter > 0.0:
            candidate[np.diag_indices(size)] += jitter
        try:
            return np.linalg.solve(candidate, rhs_f64)
        except np.linalg.LinAlgError:
            jitter = base_jitter * (10.0 ** attempt)

    # Last-resort numerical fallback if the matrix remains singular.
    solution, *_ = np.linalg.lstsq(matrix_f64, rhs_f64, rcond=None)
    return solution


class BatchRffKrg:
    """Batch Kernel Regression on Graphs using Random Fourier Features (Eq. 12).

    Parameters
    ----------
    gsp_processor : GraphSignalProcessor or None
        Graph signal processor holding the Laplacian ``L`` of shape ``(K, K)``.
        May be ``None`` when only calling :meth:`load_model` and :meth:`predict`.
    dimension : int
        Number of Random Fourier Features ``D`` (must be positive).
    sigma : float
        RBF/Gaussian kernel bandwidth parameter (must be positive).
    alpha : float, default=0.0
        L2 Tikhonov regularization weight on ``H``.
    beta : float, default=0.0
        Graph Laplacian smoothness regularization weight.
    seed : int or None, default=None
        Seed for the NumPy ``Generator`` used to sample RFF weights and phases.

    Attributes
    ----------
    rng : np.random.Generator
        Random number generator for reproducible RFF initialization.
    V : np.ndarray or None
        RFF frequency matrix of shape ``(D, d)`` in ``np.float64``.
    b : np.ndarray or None
        RFF phase vector of shape ``(D,)`` in ``np.float64``.
    H_o : np.ndarray or None
        Learned RFF regression coefficient matrix of shape ``(D, K)``.
    input_dim : int or None
        Input feature dimensionality ``d`` inferred during fitting/loading.

    Raises
    ------
    ValueError
        If ``dimension <= 0`` or ``sigma <= 0.0``.
    """

    def __init__(
        self,
        gsp_processor: GraphSignalProcessor | None,
        dimension: int,
        sigma: float,
        alpha: float = 0.0,
        beta: float = 0.0,
        seed: int | None = None,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be a positive integer.")
        if sigma <= 0.0:
            raise ValueError("sigma must be positive.")

        self.gsp = gsp_processor
        self.dimension = int(dimension)
        self.sigma = float(sigma)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.rng = np.random.default_rng(seed)

        self.V: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.H_o: np.ndarray | None = None
        self.input_dim: int | None = None

    def _init_rff_params(self, input_dim: int) -> None:
        """Sample RFF projection matrix ``V`` and phase offsets ``b``.

        Parameters
        ----------
        input_dim : int
            Number of input features ``d``.
        """
        self.input_dim = int(input_dim)
        self.b = self.rng.uniform(0.0, 2.0 * np.pi, size=(self.dimension,))
        self.V = self.rng.normal(
            loc=0.0,
            scale=1.0 / self.sigma,
            size=(self.dimension, self.input_dim),
        )

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Initialize RFF parameters on ``X`` and return mapped features ``Z``.

        Parameters
        ----------
        X : np.ndarray
            Reference input matrix of shape ``(N, d)``.

        Returns
        -------
        np.ndarray
            Random Fourier Feature matrix ``Z`` of shape ``(N, D)`` in ``np.float64``.

        Raises
        ------
        ValueError
            If ``X`` is not 2D.
        """
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D X of shape (N, d), got {X_arr.shape}.")
        self._init_rff_params(X_arr.shape[1])
        return self.transform(X_arr)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Map ``X`` to RFF space using stored ``V`` and ``b`` without resampling.

        Parameters
        ----------
        X : np.ndarray
            Input matrix of shape ``(N, d)``.

        Returns
        -------
        np.ndarray
            Mapped RFF matrix ``Z`` of shape ``(N, D)`` in ``np.float64``.

        Raises
        ------
        RuntimeError
            If RFF parameters have not been initialized or loaded.
        ValueError
            If ``X`` is not 2D or its feature dimension does not match ``V``.
        """
        if self.V is None or self.b is None:
            raise RuntimeError("RFF parameters are not initialized. Call fit or load_model first.")

        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D X of shape (N, d), got {X_arr.shape}.")
        if X_arr.shape[1] != self.V.shape[1]:
            raise ValueError(
                f"Feature dim mismatch: expected {self.V.shape[1]}, got {X_arr.shape[1]}."
            )

        proj = X_arr @ self.V.T + self.b
        return np.sqrt(2.0 / self.dimension) * np.cos(proj)

    def fit(self, X: np.ndarray, T: np.ndarray) -> np.ndarray:
        """Solve Eq. (12) in column-major vectorized form for ``H_o``.

        Parameters
        ----------
        X : np.ndarray
            Reference input matrix of shape ``(N, d)``.
        T : np.ndarray
            Target graph signal matrix of shape ``(N, K)``.

        Returns
        -------
        np.ndarray
            Learned RFF coefficient matrix ``H_o`` of shape ``(D, K)``.

        Raises
        ------
        RuntimeError
            If ``self.gsp`` is ``None``.
        ValueError
            If ``T`` shapes or Laplacian dimensions are incompatible.
        """
        if self.gsp is None:
            raise RuntimeError("GraphSignalProcessor is required for fit.")

        Z = self.fit_transform(X)
        T_arr = np.asarray(T, dtype=np.float64)
        if T_arr.ndim != 2 or T_arr.shape[0] != Z.shape[0]:
            raise ValueError("T must be 2D with the same number of rows as X.")

        K = T_arr.shape[1]
        D = self.dimension
        L = np.asarray(self.gsp.laplacian, dtype=np.float64)
        if L.shape != (K, K):
            raise ValueError(f"Laplacian shape {L.shape} does not match target dim ({K}, {K}).")

        # Assemble Kronecker system in Fortran/column-major vec() convention.
        ZtZ = Z.T @ Z
        eye_K = np.eye(K, dtype=np.float64)
        eye_D = np.eye(D, dtype=np.float64)

        system = np.kron(eye_K, ZtZ + self.alpha * eye_D)
        system += np.kron(self.beta * L, ZtZ)

        rhs = (Z.T @ T_arr).reshape(-1, order="F")
        vec_H = _solve_with_jitter_fallback(system, rhs)
        self.H_o = vec_H.reshape((D, K), order="F")
        return self.H_o

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target graph signals ``Y_hat`` using stored ``V``, ``b``, and ``H_o``.

        Parameters
        ----------
        X : np.ndarray
            Test input matrix of shape ``(N_test, d)``.

        Returns
        -------
        np.ndarray
            Predicted target signals of shape ``(N_test, K)`` in ``np.float64``.

        Raises
        ------
        RuntimeError
            If the model has not been fitted or loaded.
        """
        if self.H_o is None:
            raise RuntimeError("Model is not fitted. Call fit or load_model first.")
        Z_test = self.transform(X)
        return Z_test @ self.H_o

    def save_model(self, file_path: str | Path) -> None:
        """Save ``H_o``, RFF parameters (``V``, ``b``), and hyperparameters to ``.npz``.

        Parameters
        ----------
        file_path : str or pathlib.Path
            Destination path (with or without ``.npz`` suffix). Parent
            directories are created automatically if needed.

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        """
        if self.H_o is None or self.V is None or self.b is None:
            raise RuntimeError("Model is not fitted. Call fit first.")

        path = Path(file_path)
        if path.parent != Path("."):
            path.parent.mkdir(parents=True, exist_ok=True)

        np.savez(
            path,
            H_o=self.H_o,
            V=self.V,
            b=self.b,
            dimension=np.array([self.dimension], dtype=np.int64),
            sigma=np.array([self.sigma], dtype=np.float64),
            alpha=np.array([self.alpha], dtype=np.float64),
            beta=np.array([self.beta], dtype=np.float64),
        )

    def load_model(self, file_path: str | Path) -> None:
        """Load ``H_o``, RFF parameters (``V``, ``b``), and hyperparameters from ``.npz``.

        Parameters
        ----------
        file_path : str or pathlib.Path
            Source archive path (with or without ``.npz`` suffix).
        """
        path = Path(file_path)
        if not path.exists() and Path(f"{path}.npz").exists():
            path = Path(f"{path}.npz")

        with np.load(path) as data:
            self.H_o = np.asarray(data["H_o"], dtype=np.float64)
            self.V = np.asarray(data["V"], dtype=np.float64)
            self.b = np.asarray(data["b"], dtype=np.float64)
            self.dimension = int(data["dimension"][0])
            self.sigma = float(data["sigma"][0])
            self.alpha = float(data["alpha"][0])
            self.beta = float(data["beta"][0])
            self.input_dim = int(self.V.shape[1])


class ClassicalBatchKrg:
    """Classical dual Kernel Regression on Graphs baseline (Venkitaraman et al.).

    Parameters
    ----------
    gsp_processor : GraphSignalProcessor or None
        Graph signal processor holding the Laplacian ``L`` of shape ``(K, K)``.
        May be ``None`` when only calling :meth:`load_model` and :meth:`predict`.
    sigma : float
        Gaussian kernel bandwidth parameter (must be positive).
    alpha : float, default=0.0
        L2 regularization weight.
    beta : float, default=0.0
        Graph Laplacian smoothness regularization weight.
    jitter : float, default=1e-8
        Initial diagonal jitter added to ``K_train`` for numerical stability.

    Attributes
    ----------
    dual_weights : np.ndarray or None
        Learned dual coefficient matrix ``Psi`` of shape ``(N, K)``.
    x_train : np.ndarray or None
        Copied training input matrix of shape ``(N, d)`` in ``np.float64``.

    Raises
    ------
    ValueError
        If ``sigma <= 0.0``.
    """

    def __init__(
        self,
        gsp_processor: GraphSignalProcessor | None,
        sigma: float,
        alpha: float = 0.0,
        beta: float = 0.0,
        jitter: float = 1e-8,
    ) -> None:
        if sigma <= 0.0:
            raise ValueError("sigma must be positive.")

        self.gsp = gsp_processor
        self.sigma = float(sigma)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.jitter = float(jitter)
        self.dual_weights: np.ndarray | None = None
        self.x_train: np.ndarray | None = None

    def _gaussian_kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """Compute the pairwise RBF/Gaussian kernel matrix between ``X1`` and ``X2``.

        Parameters
        ----------
        X1 : np.ndarray
            First feature matrix of shape ``(N1, d)``.
        X2 : np.ndarray
            Second feature matrix of shape ``(N2, d)``.

        Returns
        -------
        np.ndarray
            Kernel matrix of shape ``(N1, N2)`` in ``np.float64``.

        Raises
        ------
        ValueError
            If inputs are not 2D or their feature dimensions disagree.
        """
        X1_arr = np.asarray(X1, dtype=np.float64)
        X2_arr = np.asarray(X2, dtype=np.float64)
        if X1_arr.ndim != 2 or X2_arr.ndim != 2:
            raise ValueError("Kernel inputs must be 2D arrays.")
        if X1_arr.shape[1] != X2_arr.shape[1]:
            raise ValueError(
                f"Feature dim mismatch: {X1_arr.shape[1]} vs {X2_arr.shape[1]}."
            )

        sq_norms_1 = np.sum(X1_arr ** 2, axis=1, keepdims=True)
        sq_norms_2 = np.sum(X2_arr ** 2, axis=1, keepdims=True).T
        sq_dist = np.maximum(sq_norms_1 + sq_norms_2 - 2.0 * (X1_arr @ X2_arr.T), 0.0)
        return np.exp(-sq_dist / (2.0 * self.sigma ** 2))

    def fit(self, X: np.ndarray, T: np.ndarray) -> np.ndarray:
        """Solve the dense Kronecker dual system for ``dual_weights``.

        Parameters
        ----------
        X : np.ndarray
            Training input matrix of shape ``(N, d)``.
        T : np.ndarray
            Target graph signal matrix of shape ``(N, K)``.

        Returns
        -------
        np.ndarray
            Dual weights matrix ``Psi`` of shape ``(N, K)`` in ``np.float64``.

        Raises
        ------
        RuntimeError
            If ``self.gsp`` is ``None``.
        ValueError
            If shapes of ``X``, ``T``, or ``L`` do not match.

        Notes
        -----
        Materializes an ``(N * K, N * K)`` system matrix; practical only for
        small-to-moderate ``N * K`` budgets.
        """
        if self.gsp is None:
            raise RuntimeError("GraphSignalProcessor is required for fit.")

        X_arr = np.asarray(X, dtype=np.float64)
        T_arr = np.asarray(T, dtype=np.float64)
        if X_arr.ndim != 2 or T_arr.ndim != 2 or X_arr.shape[0] != T_arr.shape[0]:
            raise ValueError("X and T must be 2D arrays with matching sample counts.")

        N, K = T_arr.shape
        L = np.asarray(self.gsp.laplacian, dtype=np.float64)
        if L.shape != (K, K):
            raise ValueError(f"Laplacian shape {L.shape} does not match target dim ({K}, {K}).")

        self.x_train = X_arr.copy()
        K_train = self._gaussian_kernel(self.x_train, self.x_train)

        eye_N = np.eye(N, dtype=np.float64)
        eye_K = np.eye(K, dtype=np.float64)
        K_reg = K_train.copy()
        if self.jitter > 0.0:
            K_reg[np.diag_indices(N)] += self.jitter

        system = np.kron(eye_K, K_reg + self.alpha * eye_N)
        system += np.kron(self.beta * L, K_reg)

        rhs = T_arr.reshape(-1, order="F")
        psi_vec = _solve_with_jitter_fallback(system, rhs, base_jitter=max(self.jitter, 1e-8))
        self.dual_weights = psi_vec.reshape((N, K), order="F")
        return self.dual_weights

    def predict(self, X: np.ndarray, batch_size: int | None = None) -> np.ndarray:
        """Predict target graph signals ``Y_hat`` using cached ``x_train``.

        Parameters
        ----------
        X : np.ndarray
            Test input matrix of shape ``(N_test, d)``.
        batch_size : int or None, default=None
            Optional row-chunk size for evaluating ``K_test`` to bound peak RAM.
            When ``None`` or ``<= 0``, evaluates all test rows at once.

        Returns
        -------
        np.ndarray
            Predicted target signals of shape ``(N_test, K)`` in ``np.float64``.

        Raises
        ------
        RuntimeError
            If the model has not been fitted or loaded.
        """
        if self.x_train is None or self.dual_weights is None:
            raise RuntimeError("Model is not fitted. Call fit or load_model first.")

        X_arr = np.asarray(X, dtype=np.float64)
        if batch_size is None or batch_size <= 0 or X_arr.shape[0] <= batch_size:
            K_test = self._gaussian_kernel(X_arr, self.x_train)
            return K_test @ self.dual_weights

        preds = np.empty((X_arr.shape[0], self.dual_weights.shape[1]), dtype=np.float64)
        for start in range(0, X_arr.shape[0], batch_size):
            end = start + batch_size
            K_chunk = self._gaussian_kernel(X_arr[start:end], self.x_train)
            preds[start:end] = K_chunk @ self.dual_weights
        return preds

    def save_model(self, file_path: str | Path) -> None:
        """Save ``dual_weights``, ``X_train``, and hyperparameters to ``.npz``.

        Parameters
        ----------
        file_path : str or pathlib.Path
            Destination archive path (with or without ``.npz`` suffix).

        Raises
        ------
        RuntimeError
            If the model is not fitted.
        """
        if self.dual_weights is None or self.x_train is None:
            raise RuntimeError("Model is not fitted. Call fit first.")

        path = Path(file_path)
        if path.parent != Path("."):
            path.parent.mkdir(parents=True, exist_ok=True)

        np.savez(
            path,
            dual_weights=self.dual_weights,
            X_train=self.x_train,
            sigma=np.array([self.sigma], dtype=np.float64),
            alpha=np.array([self.alpha], dtype=np.float64),
            beta=np.array([self.beta], dtype=np.float64),
            jitter=np.array([self.jitter], dtype=np.float64),
        )

    def load_model(self, file_path: str | Path) -> None:
        """Load ``dual_weights``, ``X_train``, and hyperparameters from ``.npz``.

        Parameters
        ----------
        file_path : str or pathlib.Path
            Source archive path (with or without ``.npz`` suffix).
        """
        path = Path(file_path)
        if not path.exists() and Path(f"{path}.npz").exists():
            path = Path(f"{path}.npz")

        with np.load(path) as data:
            self.dual_weights = np.asarray(data["dual_weights"], dtype=np.float64)
            self.x_train = np.asarray(data["X_train"], dtype=np.float64)
            self.sigma = float(data["sigma"][0])
            self.alpha = float(data["alpha"][0])
            self.beta = float(data["beta"][0])
            self.jitter = float(data["jitter"][0])


class SpectralClassicalBatchKrg(ClassicalBatchKrg):
    """Spectral eigendecomposition variant of :class:`ClassicalBatchKrg`.

    Inherits initialization, kernel evaluation, chunked prediction, and
    ``.npz`` persistence from :class:`ClassicalBatchKrg`, overriding only
    :meth:`fit` to avoid materializing the ``(N * K, N * K)`` Kronecker matrix.

    Notes
    -----
    Decomposes symmetric ``L`` and ``K_reg`` via ``np.linalg.eigh`` and
    clamps small negative eigenvalues to ``0.0``, which avoids Kronecker RAM
    blowups at the cost of ``O(N^3)`` eigendecomposition time.
    """

    def fit(self, X: np.ndarray, T: np.ndarray) -> np.ndarray:
        """Solve the dual KRG system in the joint eigenbasis of ``L`` and ``K_reg``.

        Parameters
        ----------
        X : np.ndarray
            Training input matrix of shape ``(N, d)``.
        T : np.ndarray
            Target graph signal matrix of shape ``(N, K)``.

        Returns
        -------
        np.ndarray
            Dual weights matrix ``Psi`` of shape ``(N, K)`` in ``np.float64``.

        Raises
        ------
        RuntimeError
            If ``self.gsp`` is ``None``.
        ValueError
            If shapes of ``X``, ``T``, or ``L`` do not match.
        """
        if self.gsp is None:
            raise RuntimeError("GraphSignalProcessor is required for fit.")

        X_arr = np.asarray(X, dtype=np.float64)
        T_arr = np.asarray(T, dtype=np.float64)
        if X_arr.ndim != 2 or T_arr.ndim != 2 or X_arr.shape[0] != T_arr.shape[0]:
            raise ValueError("X and T must be 2D arrays with matching sample counts.")

        N, K = T_arr.shape
        L = np.asarray(self.gsp.laplacian, dtype=np.float64)
        if L.shape != (K, K):
            raise ValueError(f"Laplacian shape {L.shape} does not match target dim ({K}, {K}).")

        # 1) Eigendecomposition of L: (K, K)
        L_sym = 0.5 * (L + L.T)
        lam, Q = np.linalg.eigh(L_sym)
        lam = np.maximum(lam, 0.0)

        # 2) Eigendecomposition of K_reg: (N, N)
        self.x_train = X_arr.copy()
        K_reg = self._gaussian_kernel(self.x_train, self.x_train)
        if self.jitter > 0.0:
            K_reg[np.diag_indices(N)] += self.jitter
        K_sym = 0.5 * (K_reg + K_reg.T)
        del K_reg

        s, U = np.linalg.eigh(K_sym)
        s = np.maximum(s, 0.0)
        del K_sym

        # 3) Solve per graph mode in the joint eigenbasis and transform back.
        T_tilde = T_arr @ Q
        UT_T = U.T @ T_tilde
        scales = 1.0 + self.beta * lam[None, :]
        denom = s[:, None] * scales + self.alpha
        Psi_tilde = U @ (UT_T / denom)

        self.dual_weights = Psi_tilde @ Q.T
        return self.dual_weights