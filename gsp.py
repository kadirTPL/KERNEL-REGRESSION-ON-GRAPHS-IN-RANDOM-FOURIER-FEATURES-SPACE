# gsp.py
import numpy as np


class GraphSignalProcessor:
    def __init__(self, adjacency_matrix: np.ndarray) -> None:
        self.adjacency_matrix = np.asarray(adjacency_matrix, dtype=np.float64)
        self.degree_matrix = self._calc_degree_matrix()
        self.laplacian = self._calc_laplacian()

    def _calc_degree_matrix(self) -> np.ndarray:
        degrees = self.adjacency_matrix.sum(axis=1)
        return np.diag(degrees)

    def _calc_laplacian(self) -> np.ndarray:
        return self.degree_matrix - self.adjacency_matrix

    def calc_variation_metric(self, s: np.ndarray) -> float:
        return float(s.T @ self.laplacian @ s)