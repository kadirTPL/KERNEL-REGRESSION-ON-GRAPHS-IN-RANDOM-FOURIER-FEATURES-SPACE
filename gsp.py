"""Graph Signal Processing utilities for unweighted, undirected graphs."""

from __future__ import annotations

import numpy as np

try:
    from scipy.sparse import csr_matrix
except ImportError:  # pragma: no cover
    csr_matrix = None  # type: ignore[assignment]


class GraphSignalProcessor:
    """Computes degree, Laplacian, and smoothness metrics for a graph."""

    def __init__(self, adjacency_matrix: np.ndarray) -> None:
        adj = np.asarray(adjacency_matrix, dtype=np.float64)
        if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
            raise ValueError(f"Expected square adjacency matrix, got {adj.shape}.")

        self.adjacency_matrix = adj
        self.degree_matrix = self._calc_degree_matrix()
        self.laplacian = self._calc_laplacian()
        self._laplacian_csr = csr_matrix(self.laplacian) if csr_matrix is not None else None

    def _calc_degree_matrix(self) -> np.ndarray:
        degrees = self.adjacency_matrix.sum(axis=1)
        return np.diag(degrees)

    def _calc_laplacian(self) -> np.ndarray:
        return self.degree_matrix - self.adjacency_matrix

    @property
    def laplacian_sparse(self):
        """Returns cached CSR Laplacian if SciPy is available, else None."""
        return self._laplacian_csr

    def calc_variation_metric(self, s: np.ndarray) -> float:
        """Computes graph variation s^T L s without mutating input signal s."""
        signal = np.asarray(s, dtype=np.float64)
        if self._laplacian_csr is not None:
            return float(signal.T @ (self._laplacian_csr @ signal))
        return float(signal.T @ self.laplacian @ signal)