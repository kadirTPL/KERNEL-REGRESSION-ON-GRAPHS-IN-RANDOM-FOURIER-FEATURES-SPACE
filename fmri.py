import numpy as np
import matplotlib.pyplot as plt
import scipy.io
import scipy.sparse as sp
import os

"""
Class and code for the real data.
"""

class FMRI():

    def __init__(self):
        pass

    def get_data(self, path: str = r"..\kergraphcodes\kergraphcodes", file: str = r"Cere_partition.mat"):

        """
        Acquires the cerebellum data from the FMRI dataset.

        path: The folder path in which the FMRI data is located.

        file: Name of the .mat file used for the project.

        Returns

        keys: Keys inside the dataset to comprehend which column to choose.

        data: The entire data.
        """

        file_path = os.path.join(path, file)
        mat_data = scipy.io.loadmat(file_path)

        return mat_data.keys(), mat_data

    def get_adjacency_matrix(self):

        """
        Gets the adjacency matrix from the dataset and turns into a matrix.

        Returns

        A: The adjacency matrix.
        """

        _, data = self.get_data(file = "A_cerebellum.mat")

        A = data['A']

        self.A = A

    def get_graph_signals(self):

        """
        Gets the graph signals from the dataset.

        Returns

        graph_signals
        """

        _, data = self.get_data(file = "signal_Set_cerebellum.mat")

        graph_signals = data['F2']

        self.graph_signals = graph_signals

    def get_partition_indices(self):

        """
        Gets the data indices of the partition of total data into test and training set used in experiments.
        
        Returns

        train_indices: The train indices of the partition of total data.

        test_indices: The test indices of the partition of total data.
        """

        _, data = self.get_data(file = "Cere_partition.mat")

        train_indices = data['Ntrain']
        test_indices = data['Ntest']

        self.train_indices = train_indices.flatten().astype(int) - 1
        self.test_indices = test_indices.flatten().astype(int) - 1

    def prepare_data(self):

        """
        Replicates the get_dataset.m file for the data preparation.

        Returns

        A: The adjacency matrix of the connectivity of the cerebellum graph.

        L: The Graph Laplacian of the cerebellum graph.

        T0: The raw graph signals.

        T: The normalized graph signals.

        D: The transposed normalized graph signals.

        Ntrain: The train indices of the partition of total data.

        Ntest: The test indices of the partition of total data.

        city_ip: The indices of the active nodes in the cerebellum graph.

        city_op: The indices of the inactive nodes in the cerebellum graph.

        m: The number of active nodes in the cerebellum graph.

        ns: The number of samples/time points in the cerebellum graph.

        """

        self.get_adjacency_matrix()
        self.get_graph_signals()

        A = self.A
        T = self.graph_signals

        m = 100

        city_ip = np.arange(1, 11) #MATLAB: 1:10

        offset = 0

        city_op = np.setdiff1d(
            np.arange(1, m + 1),
            city_ip
        )

        m = len(city_op)

        city_op = city_op - 1

        A = A[np.ix_(city_op, city_op)]
        A = A.toarray() if sp.issparse(A) else np.asarray(A)

        L = np.diag(np.sum(A, axis=1)) - A

        ns = 290

        T0 = T.copy()
        T = T / np.max(np.abs(T))
        D = T.T

        self.get_partition_indices()

        self.A = A
        self.L = L
        self.T0 = T0
        self.T = T
        self.D = D
        self.m = m
        self.ns = ns
        self.city_ip = city_ip
        self.city_op = city_op

        return {
            "A": A,
            "L": L,
            "T0": T0,
            "T": T,
            "D": D,
            "Ntrain": self.train_indices,
            "Ntest": self.test_indices,
            "city_ip": city_ip,
            "city_op": city_op,
            "m": m,
            "ns": ns
        }