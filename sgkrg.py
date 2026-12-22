from __future__ import annotations

from pathlib import Path
import warnings
import numpy as np

from gsp import GraphSignalProcessor
from learning import BatchRffKrg


def _nmse_ratio(Y: np.ndarray, T: np.ndarray) -> float:
    Y_arr = np.asarray(Y, dtype=np.float64)
    T_arr = np.asarray(T, dtype=np.float64)
    return float(np.sum((Y_arr - T_arr) ** 2) / np.sum(T_arr ** 2))


class SgKrg(BatchRffKrg):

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
        if self.gsp is None:
            raise RuntimeError("GraphSignalProcessor is required for calc_mu_bound.")

        Z_arr = np.asarray(Z, dtype=np.float64)
        if Z_arr.ndim != 2 or Z_arr.shape[1] != self.dimension:
            raise ValueError(
                f"Expected 2D Z of shape (N, {self.dimension}), got {Z_arr.shape}."
            )

        L = np.asarray(self.gsp.laplacian, dtype=np.float64)
        R_z = (Z_arr.T @ Z_arr) / Z_arr.shape[0]
        rho_rz = float(np.max(np.abs(np.linalg.eigvalsh(R_z))))
        rho_l = float(np.max(np.abs(np.linalg.eigvalsh(L))))
        return 2.0 / (rho_rz + self.alpha + self.beta * rho_l * rho_rz)

    def _sgd_step(self, z: np.ndarray, t: np.ndarray, L: np.ndarray) -> np.ndarray:
        y = self.H_o.T @ z
        e = t - y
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

        self.H_o = np.zeros((D, K), dtype=np.float64)
        iterations = []
        ratios = []
        if log_enabled:
            iterations.append(0)
            ratios.append(_nmse_ratio(Z_test @ self.H_o, T_test_arr))

        for n in range(N):
            self._sgd_step(Z[n], T_arr[n], L)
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
        super().load_model(file_path)

        path = Path(file_path)
        if not path.exists() and Path(f"{path}.npz").exists():
            path = Path(f"{path}.npz")

        with np.load(path) as data:
            if "mu" in data.files:
                self.mu = float(data["mu"][0])
