"""Graph Signal Processing utilities for unweighted, undirected graphs.

Provides cached degree, Laplacian, sparse CSR Laplacian, and quadratic
variation metrics for graph-regularized kernel regression workflows.
"""

from __future__ import annotations

import numpy as np

try:
    from scipy.sparse import csr_matrix
except ImportError:  # pragma: no cover
    csr_matrix = None  # type: ignore[assignment]


class GraphSignalProcessor:
    """Computes degree, Laplacian, and smoothness metrics for a graph.

    Parameters
    ----------
    adjacency_matrix : np.ndarray
        Square adjacency matrix of shape ``(K, K)`` representing an
        unweighted, undirected graph. Converted to ``np.float64``.

    Attributes
    ----------
    adjacency_matrix : np.ndarray
        Symmetric adjacency matrix of shape ``(K, K)`` in ``np.float64``.
    degree_matrix : np.ndarray
        Diagonal degree matrix of shape ``(K, K)`` in ``np.float64``.
    laplacian : np.ndarray
        Combinatorial graph Laplacian ``D - A`` of shape ``(K, K)`` in
        ``np.float64``.
    _laplacian_csr : scipy.sparse.csr_matrix or None
        Cached CSR representation of :attr:`laplacian` when SciPy is
        available, otherwise ``None``.

    Raises
    ------
    ValueError
        If ``adjacency_matrix`` is not a 2D square matrix.
    """

    def __init__(self, adjacency_matrix: np.ndarray) -> None:
        # Enforce float64 and square shape upfront for lossless downstream algebra.
        adj = np.asarray(adjacency_matrix, dtype=np.float64)
        if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
            raise ValueError(f"Expected square adjacency matrix, got {adj.shape}.")

        self.adjacency_matrix = adj
        self.degree_matrix = self._calc_degree_matrix()
        self.laplacian = self._calc_laplacian()
        self._laplacian_csr = csr_matrix(self.laplacian) if csr_matrix is not None else None

    def _calc_degree_matrix(self) -> np.ndarray:
        """Compute the diagonal node-degree matrix from adjacency sums.

        Returns
        -------
        np.ndarray
            Diagonal degree matrix of shape ``(K, K)`` in ``np.float64``.
        """
        degrees = self.adjacency_matrix.sum(axis=1)
        return np.diag(degrees)

    def _calc_laplacian(self) -> np.ndarray:
        """Compute the combinatorial graph Laplacian ``L = D - A``.

        Returns
        -------
        np.ndarray
            Graph Laplacian matrix of shape ``(K, K)`` in ``np.float64``.
        """
        return self.degree_matrix - self.adjacency_matrix

    @property
    def laplacian_sparse(self):
        """Return cached CSR Laplacian if SciPy is available, else ``None``.

        Returns
        -------
        scipy.sparse.csr_matrix or None
            Sparse CSR matrix of shape ``(K, K)`` or ``None``.
        """
        return self._laplacian_csr

    def calc_variation_metric(self, s: np.ndarray) -> float:
        """Compute the quadratic graph variation ``s^T L s`` without mutating ``s``.

        Parameters
        ----------
        s : np.ndarray
            Graph signal vector of shape ``(K,)`` or compatible 1D array.

        Returns
        -------
        float
            Non-negative smoothness/variation scalar ``s^T L s``.
        """
        signal = np.asarray(s, dtype=np.float64)
        # Prefer cached CSR matrix-vector product when SciPy is installed.
        if self._laplacian_csr is not None:
            return float(signal.T @ (self._laplacian_csr @ signal))
        return float(signal.T @ self.laplacian @ signal)