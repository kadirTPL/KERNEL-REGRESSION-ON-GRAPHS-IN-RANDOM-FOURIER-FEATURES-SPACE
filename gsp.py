import numpy as np
class gsp():
    def __init__(self,adjacency_matrix:np.ndarray):
            self.adjacency_matrix=adjacency_matrix
            self.degree_matrix=self.calc_degree_matrix()
            self.laplacian=self.calc_laplacian()
    def calc_degree_matrix(self):
        degrees=self.adjacency_matrix.sum(axis=1)
        degree_matrix=np.diag(degrees)
        return degree_matrix 
    def calc_laplacian(self):
        laplacian=self.degree_matrix-self.adjacency_matrix
        return laplacian
    def calc_variation_metric(self,s:np.ndarray):
        variation=s.T@self.laplacian@s
        return variation