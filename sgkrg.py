"""Online Kernel Regression on Graphs with stochastic gradient descent (SGKRG).

Implements the stochastic-gradient KRG of Elias et al. (ICASSP 2021),
Section 4.1, Eq. (13)-(16), in the Random Fourier Features space, together
with the sufficient step-size condition of Eq. (24) and test NMSE logging
(Eq. 25). Reuses the RFF mapping, prediction, and serialization utilities of
:class:`learning.BatchRffKrg`.
"""

from __future__ import annotations

from pathlib import Path
import warnings
import numpy as np

from gsp import GraphSignalProcessor
from learning import BatchRffKrg


def _nmse_ratio(Y: np.ndarray, T: np.ndarray) -> float:
    """Compute the linear NMSE ratio ``||Y - T||_F^2 / ||T||_F^2`` of Eq. (25).

    Parameters
    ----------
    Y : np.ndarray
        Estimated target matrix of shape ``(N, K)``.
    T : np.ndarray
        True (noise-free) target matrix of shape ``(N, K)``.

    Returns
    -------
    float
        Linear error ratio. Average it over independent runs before taking
        ``10 * log10`` to obtain the NMSE in dB as in Eq. (25).
    """
    Y_arr = np.asarray(Y, dtype=np.float64)
    T_arr = np.asarray(T, dtype=np.float64)
    return float(np.sum((Y_arr - T_arr) ** 2) / np.sum(T_arr ** 2))


class SgKrg(BatchRffKrg):
    """Stochastic-gradient Kernel Regression on Graphs in RFF space (Eq. 13-16).

    Inherits RFF sampling, :meth:`transform`, :meth:`predict`, and ``.npz``
    persistence from :class:`BatchRffKrg`, overriding :meth:`fit` with the
    online update ``H <- H + mu (z (e^T - beta y^T L) - alpha H)``. With the
    same ``seed`` and inputs, the RFF mapping matches :class:`BatchRffKrg`.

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
        L2 Tikhonov regularization weight on ``H``. Applied per sample, so it
        is not on the same scale as the batch ``alpha`` (``alpha_batch`` is
        roughly ``N * alpha``).
    beta : float, default=0.0
        Graph Laplacian smoothness regularization weight.
    mu : float, default=0.1
        Step size of the stochastic-gradient update (must be positive).
    seed : int or None, default=None
        Seed for the NumPy ``Generator`` used to sample RFF weights and phases.

    Attributes
    ----------
    mu : float
        Step size used by :meth:`fit`.
    mu_bound : float or None
        Eq. (24) step-size upper bound computed on the training data in
        :meth:`fit`.
    iterations : np.ndarray or None
        Iteration indices of shape ``(P,)`` at which the test NMSE was logged.
        ``0`` corresponds to the initial ``H_o = 0``.
    nmse_ratios : np.ndarray or None
        Linear test NMSE ratios of shape ``(P,)`` matching :attr:`iterations`.
    H_o : np.ndarray or None
        Final RFF regression coefficient matrix of shape ``(D, K)``.

    Raises
    ------
    ValueError
        If ``dimension <= 0``, ``sigma <= 0.0``, or ``mu <= 0.0``.
    """

    def __init__(
        self,
        gsp_processor: GraphSignalProcessor | None,
        dimension: int,
        sigma: float,
        alpha: float = 0.0,
        beta: float = 0.0,
        mu: float = 0.1,
        seed: int | None = None,
    ) -> None:
        super().__init__(gsp_processor, dimension, sigma, alpha, beta, seed)
        if mu <= 0.0:
            raise ValueError("mu must be positive.")

        self.mu = float(mu)
        self.mu_bound: float | None = None
        self.iterations: np.ndarray | None = None
        self.nmse_ratios: np.ndarray | None = None

    def calc_mu_bound(self, Z: np.ndarray) -> float:
        """Compute the sufficient step-size upper bound of Eq. (24).

        ``0 < mu < 2 / (rho(R_z) + alpha + beta * rho(L) * rho(R_z))``, where
        ``rho`` is the spectral radius and ``R_z = E[z z^T]`` is estimated as
        ``Z^T Z / N``.

        Parameters
        ----------
        Z : np.ndarray
            RFF-mapped training matrix of shape ``(N, D)``.

        Returns
        -------
        float
            Upper bound on ``mu``.

        Raises
        ------
        RuntimeError
            If ``self.gsp`` is ``None``.
        ValueError
            If ``Z`` is not 2D with ``D`` columns.

        Notes
        -----
        The bound only guarantees convergence in the mean (of ``E[H_n]``).
        A single run can still diverge for ``mu`` well below it, because each
        update scales with ``||z_n||^2`` (``E[||z_n||^2] = tr(R_z) ~ 1``),
        which is usually much larger than ``rho(R_z)``.
        """
        if self.gsp is None:
            raise RuntimeError("GraphSignalProcessor is required for calc_mu_bound.")

        Z_arr = np.asarray(Z, dtype=np.float64)
        if Z_arr.ndim != 2 or Z_arr.shape[1] != self.dimension:
            raise ValueError(
                f"Expected 2D Z of shape (N, {self.dimension}), got {Z_arr.shape}."
            )

        # R_z and L are symmetric PSD, so the spectral radius is the top eigenvalue.
        L = np.asarray(self.gsp.laplacian, dtype=np.float64)
        R_z = (Z_arr.T @ Z_arr) / Z_arr.shape[0]
        rho_rz = float(np.max(np.abs(np.linalg.eigvalsh(R_z))))
        rho_l = float(np.max(np.abs(np.linalg.eigvalsh(L))))
        return 2.0 / (rho_rz + self.alpha + self.beta * rho_l * rho_rz)

    def _sgd_step(self, z: np.ndarray, t: np.ndarray, L: np.ndarray) -> np.ndarray:
        """Apply one stochastic-gradient update of ``H_o`` (Eq. 13-16).

        Parameters
        ----------
        z : np.ndarray
            RFF-mapped input sample of shape ``(D,)``.
        t : np.ndarray
            Target graph signal of shape ``(K,)``.
        L : np.ndarray
            Graph Laplacian of shape ``(K, K)`` in ``np.float64``.

        Returns
        -------
        np.ndarray
            Prediction error ``e = t - y`` of shape ``(K,)`` before the update.
        """
        y = self.H_o.T @ z
        e = t - y
        # Eq. (16) as an outer product; the factor 2 of the gradient (Eq. 15) is absorbed into mu.
        self.H_o += self.mu * (np.outer(z, e - self.beta * (L.T @ y)) - self.alpha * self.H_o)
        return e

    def fit(
        self,
        X: np.ndarray,
        T: np.ndarray,
        X_test: np.ndarray | None = None,
        T_test: np.ndarray | None = None,
        log_every: int = 1,
        check_mu: bool = True,
    ) -> np.ndarray:
        """Run SGKRG over the training samples in order and log the test NMSE.

        Parameters
        ----------
        X : np.ndarray
            Reference input matrix of shape ``(N, d)``.
        T : np.ndarray
            Target graph signal matrix of shape ``(N, K)``.
        X_test : np.ndarray or None, default=None
            Test input matrix of shape ``(N_test, d)``, mapped with the same
            RFF parameters as ``X``.
        T_test : np.ndarray or None, default=None
            Noise-free test targets of shape ``(N_test, K)``. The NMSE is
            logged only when both ``X_test`` and ``T_test`` are given.
        log_every : int, default=1
            Logging period in iterations. The last iteration is always logged.
        check_mu : bool, default=True
            Warn when ``mu`` is not below the Eq. (24) bound.

        Returns
        -------
        np.ndarray
            Final RFF coefficient matrix ``H_o`` of shape ``(D, K)``.

        Raises
        ------
        RuntimeError
            If ``self.gsp`` is ``None``.
        ValueError
            If ``log_every <= 0`` or the shapes of ``T``, ``T_test``, or the
            Laplacian are incompatible.

        Notes
        -----
        Samples are processed in the given order, so shuffle ``X`` and ``T``
        beforehand if needed. Step-size problems raise warnings instead of
        errors so that unstable ``mu`` values can still be run on purpose;
        training stops early if ``H_o`` becomes non-finite.
        """
        if self.gsp is None:
            raise RuntimeError("GraphSignalProcessor is required for fit.")
        if log_every <= 0:
            raise ValueError("log_every must be a positive integer.")

        Z = self.fit_transform(X)
        T_arr = np.asarray(T, dtype=np.float64)
        if T_arr.ndim != 2 or T_arr.shape[0] != Z.shape[0]:
            raise ValueError("T must be 2D with the same number of rows as X.")

        N, K = T_arr.shape
        D = self.dimension
        L = np.asarray(self.gsp.laplacian, dtype=np.float64)
        if L.shape != (K, K):
            raise ValueError(f"Laplacian shape {L.shape} does not match target dim ({K}, {K}).")

        self.mu_bound = self.calc_mu_bound(Z)
        if check_mu and self.mu >= self.mu_bound:
            warnings.warn(
                f"mu={self.mu} is not below the Eq. (24) bound {self.mu_bound:.4f}; "
                "convergence in the mean is not guaranteed."
            )

        log_enabled = X_test is not None and T_test is not None
        if log_enabled:
            Z_test = self.transform(X_test)
            T_test_arr = np.asarray(T_test, dtype=np.float64)
            if T_test_arr.shape != (Z_test.shape[0], K):
                raise ValueError(
                    f"T_test must have shape ({Z_test.shape[0]}, {K}), got {T_test_arr.shape}."
                )

        # Start from H = 0, so the first logged NMSE ratio is 1 (0 dB).
        self.H_o = np.zeros((D, K), dtype=np.float64)
        iterations = []
        ratios = []
        if log_enabled:
            iterations.append(0)
            ratios.append(_nmse_ratio(Z_test @ self.H_o, T_test_arr))

        for n in range(N):
            self._sgd_step(Z[n], T_arr[n], L)
            # Stop early if a too large mu made H_o overflow.
            if not np.all(np.isfinite(self.H_o)):
                warnings.warn(
                    f"H_o became non-finite at iteration {n + 1}; "
                    "SGKRG diverged (mu is probably too large)."
                )
                break
            if log_enabled and ((n + 1) % log_every == 0 or n == N - 1):
                iterations.append(n + 1)
                ratios.append(_nmse_ratio(Z_test @ self.H_o, T_test_arr))

        self.iterations = np.asarray(iterations, dtype=np.int64)
        self.nmse_ratios = np.asarray(ratios, dtype=np.float64)
        return self.H_o

    def save_model(self, file_path: str | Path) -> None:
        """Save ``H_o``, RFF parameters (``V``, ``b``), hyperparameters, and ``mu`` to ``.npz``.

        Parameters
        ----------
        file_path : str or pathlib.Path
            Destination path (with or without ``.npz`` suffix). Parent
            directories are created automatically if needed.

        Raises
        ------
        RuntimeError
            If the model is not fitted.

        Notes
        -----
        Same archive layout as :meth:`BatchRffKrg.save_model`, extended with ``mu``.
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
            mu=np.array([self.mu], dtype=np.float64),
        )

    def load_model(self, file_path: str | Path) -> None:
        """Load ``H_o``, RFF parameters, hyperparameters, and ``mu`` from ``.npz``.

        Parameters
        ----------
        file_path : str or pathlib.Path
            Source archive path (with or without ``.npz`` suffix).

        Notes
        -----
        Archives saved by :meth:`BatchRffKrg.save_model` also load; ``mu``
        then keeps its current value.
        """
        super().load_model(file_path)

        path = Path(file_path)
        if not path.exists() and Path(f"{path}.npz").exists():
            path = Path(f"{path}.npz")

        with np.load(path) as data:
            if "mu" in data.files:
                self.mu = float(data["mu"][0])
