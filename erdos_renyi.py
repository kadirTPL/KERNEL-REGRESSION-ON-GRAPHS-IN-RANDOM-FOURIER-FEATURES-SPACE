import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import scipy.linalg
from scipy.stats import invwishart
from sklearn.model_selection import KFold
from types import SimpleNamespace
from learning import BatchRffKrg, ClassicalBatchKrg, SpectralClassicalBatchKrg
from sgkrg import SgKrg

"""
Class and code for the first experiment: using Erdos Renyi graph with artificially generated data.
"""

class ErdosRenyi():

    def __init__(self):
        pass

    def generate_graph(self, K=50, edge_prob=0.1, seed=42):

        """
        Generates an Erdos Renyi graph with given parameters:
        
        K: Number of nodes in the Erdos Renyi graph.
        
        edge_prob: Edge-probability.

        seed
        """

        G = nx.erdos_renyi_graph(n=K, p=edge_prob, seed=seed) #Seed is optional, may change later.

        return G

    def get_adjacency_matrix(self, K=50, edge_prob=0.1, G=None):

        """
        Generates the adjacency matrix of a generated or already existing Erdos-Renyi graph.

        G: Erdos-Renyi graph, defaulted as None.

        K: Number of nodes in the Erdos Renyi graph.
        
        edge_prob: Edge-probability.

        Returns:

        A: An adjacency matrix equivalent to the number of nodes in the Erdos-Renyi graph.
        """

        if G is None:
            G = nx.erdos_renyi_graph(n=K, p=edge_prob)

        A = nx.to_numpy_array(G)

        return A

    def draw_graph(self, G):

        """
        Draws an Erdos Renyi graph:

        G: Erdos-Renyi graph.
        """

        nx.draw(G, with_labels=True)
        plt.show()

    def generate_samples(self, K=50, S=20000, seed=42, G=None):

        """
        Generates of a total of S K-dimensional data samples for the synthetised data used in the paper.
        
        K: Number of nodes in the Erdos Renyi graph, and the dimension of the signals.
        
        S: The total number of signals to be produced.

        seed: The random seed for different data at different instances of the function.

        G: Erdos-Renyi graph to be used if it is passed.

        Returns:

        gaussian_samples: Obtained signals (x_n).
        
        target_samples: Target signals (t_n).
        
        G: Erdos-Renyi graph accompanying the samples.
        
        L: The Graph Laplacian of the Erdos-Renyi graph.
        """

        #Using inverse Wishart distribution, returns a covariance matrix. Check whether S or K would be used for the hyperparameter matrix and the Gaussian mean.

        """
        hyperparameter_matrix = np.identity(S)
        df = S

        wishart_sample = invwishart.rvs(df=df, scale=hyperparameter_matrix, random_state=seed) #The covariance matrix to be used.

        print("Covariance matrix is drawn from the inverse Wishart distribution.")
        print(f"Covariance Matrix: {wishart_sample.shape}")

        gaussian_samples = rng.multivariate_normal(mean=np.zeros(S), cov=wishart_sample, size=K)

        #Gaussian distribution for K independent vector realisations."""

        rng = np.random.default_rng(seed=seed)

        rng = np.random.default_rng(seed)
        M = rng.standard_normal((S, S))
        Z = rng.standard_normal((S, K))

        gaussian_samples = scipy.linalg.solve(M.T, Z, overwrite_a=True)

        print("K-dimensional vector realisations are drawn from the covariance matrix")
        print(f"Vectors: {gaussian_samples.shape}")

        #Creating the graph and taking its Graph Laplacian.

        if G is None:
            G = self.generate_graph(K=K, edge_prob=0.1, seed=seed)
        A = nx.to_numpy_array(G) #Adjacency matrix: the function returns an adjacency matrix from the graph.
        D = np.diag(A.sum(axis=1))
        L = D-A

        #Denoting the obtained signals and their corresponding target vectors.

        I = np.identity(K)

        target_samples = np.linalg.solve(I + L, gaussian_samples.T).T

        return gaussian_samples, target_samples, G, L

    def add_awgn(self, signals, snr):

        """
        Adds additive white Gaussian noise (AWGN) with a target signal-to-noise ratio (in dB.

        signals: Target signal to add the noise to.
        
        snr: The signal-to-noise ratio (in dB).
        """

        signal_power = np.mean(signals ** 2)
        
        snr_linear = 10 ** (snr / 10.0)
        noise_variance = signal_power / snr_linear
        noise_std = np.sqrt(noise_variance)

        noise = np.random.normal(loc=0.0, scale=noise_std, size=signals.shape)

        return signals + noise

    def nmse(self, y, t):

        """
        Calculates the NMSE in decibel (dB) scale for a given estimated matrix and a target matrix.

        y: Estimated matrix.

        t: True target matrix.
        """

        numerator = np.sum(np.abs(y - t) ** 2, axis=(-2, -1))
        denominator = np.sum(np.abs(t) ** 2, axis=(-2, -1))

        return 10 * np.log10(np.mean(numerator/denominator))

    def train_test_split(self, G, K=50, S=20000, test_num=1000, snr=5, seed=42):

        """
        Splits the signal samples (20000) to train (19000) and test (1000). Target data in the training dataset
        are corrupted with additive white Gaussian noise (AWSN).

        K: Number of nodes in the Erdos Renyi graph, and the dimension of the signals.
               
        S: The total number of signals to be produced.

        test_num: The number of test samples to have.

        snr: The signal-to-noise ratio (in dB).

        Returns:

        x_train: The training data for the signal samples.
        
        x_test: The test data for the signal samples.
        
        t_train: The training data for the signal samples, with white Gaussian noise (AWSN) added.
        
        t_test: The test data for the target samples.
        
        G: Erdos-Renyi graph accompanying the samples.
        
        L: The Graph Laplacian of the Erdos-Renyi graph.
        """

        x, t, G, L = self.generate_samples(K=K, S=S, seed=seed, G=G)

        #Defining the split between the training and test samples.

        train_size = S - test_num

        x_train, x_test = x[:train_size], x[train_size:]
        t_train, t_test = t[:train_size], t[train_size:]

        #Add white Gaussian Noise (AWGN) to the target data in the training dataset.

        t_train = self.add_awgn(t_train, snr)
        
        return x_train, x_test, t_train, t_test, G, L

    def model(self, x_train, t_train, x_val, L, alpha, beta, D=32, seed=0, krg_type=0):

        """
        The model for the kernel regression graphs utilised in the learning.py file.

        x_train: The training data of the input value.

        t_train: The training data of the target value.

        x_val: The validation data of the input value.

        L: The Graph Laplacian.
        
        alpha: One of the two hyperparameters.

        beta: One of the two hyperparameters.

        D: The fixed size of the model.

        seed: The randomising seed.

        krg_type: The kernel regression graph to be selected for the model, can be 0, 1 or 2.

        Returns:

        The prediction value of the regression model.
        """

        x = x_train[:1000]
        sq = np.sum(x**2, axis=1)
        
        d2 = sq[:, None] + sq[None, :] - 2 * x @ x.T
        sigma = np.sqrt(np.median(d2[np.triu_indices_from(d2, k=1)]))

        gsp = SimpleNamespace(laplacian=L)
        params = dict(sigma=sigma, alpha=alpha, beta=beta)

        if krg_type == 0:
            krg = BatchRffKrg(gsp, dimension=D, seed=seed, **params)
        elif krg_type == 1:
            krg = ClassicalBatchKrg(gsp, **params)
        elif krg_type == 2:
            krg = SpectralClassicalBatchKrg(gsp, **params)
        else:
            raise ValueError("krg_type must be 0, 1 or 2.")

        krg.fit(x_train, t_train)
        return krg.predict(x_val)

    def estimate_alpha_beta_cv(self, G, L, alphas, betas, K=50, D=32,
                               S=20000, snr=5, n_splits=5, cv_seed=99, krg=0):

        """
        Estimates the optimal alpha and beta parameters for the experiment
        via cross-validation with grid-search and minimisation of NMSE on a
        separate dataset without the additive white Gaussian noise (AWSN).

        G: Erdos Renyi graph.
        
        L: Graph Laplacian.

        alpha: Parameters to be estimated, in the form of {a1, a2, ...}.

        beta: Parameters to be estimated, in the form of {b1, b2, ...}.

        Best seems to be: Alpha: 1.0, Beta: 0.0

        K: Number of nodes in the Erdos Renyi graph, and the dimension of the signals.

        D: Fixed size of the model.

        S: The total number of signals.

        snr: Signal-to-noise ratio.

        n_splits: The number of splits for the k-fold cross-validation.

        cv_seed: The random seed.

        krg: The kernel regression graph method for the model, between 0, 1 and 2.

        Returns:

        best_alpha: Best hyperparameter for the alpha.

        best_beta: Best hyperparameter for the beta.

        best_nmse: Best NMSE.

        results_grid: Results of the alpha and beta hyperparameters.
        """

        #Generating a separate dataset from the same graph.
        x_cv, t_cv, _, _ = self.generate_samples(K=K, S=S, seed=cv_seed, G=G)

        kf = KFold(n_splits=n_splits, shuffle=True, random_state=cv_seed)

        best_nmse = float("inf")
        best_alpha = None
        best_beta = None
        results_grid = {}

        for alpha in alphas:
            for beta in betas:

                fold_nmses = []

                for train_idx, val_idx in kf.split(x_cv):
                    
                    x_fold_train, x_fold_val = x_cv[train_idx], x_cv[val_idx]
                    t_fold_train, t_fold_val = t_cv[train_idx], t_cv[val_idx]

                    #Corrupt training targets with AWGN to match the experiment.
                    t_fold_train_noisy = self.add_awgn(t_fold_train, snr)

                    y_val_est = self.model(
                        x_fold_train,
                        t_fold_train_noisy,
                        x_fold_val,
                        L,
                        alpha,
                        beta,
                        D,
                        0,
                        krg
                    )

                    #Compute NMSE against the ground truth.
                    fold_nmse = self.nmse(y_val_est, t_fold_val)
                    fold_nmses.append(fold_nmse)

                #Average NMSE across the folds.
                mean_nmse = np.mean(fold_nmses)
                results_grid[(alpha, beta)] = mean_nmse

                print(
                    f'Alpha: {alpha}, Beta: {beta} -> Mean CV NMSE:'
                    f' {mean_nmse:.4f} dB'
                )

                #Update parameters if a lower NMSE is found

                if mean_nmse < best_nmse:
                    best_nmse = mean_nmse
                    best_alpha = alpha
                    best_beta = beta

        print(
            f'\nOptimal Parameters -> Alpha: {best_alpha}, Beta: {best_beta}'
            f' (Best NMSE: {best_nmse:.4f} dB)'
        )

        #Save the best alpha and beta hyperparameters as a class attribute.
        self.alpha = best_alpha
        self.beta = best_beta

        return best_alpha, best_beta, best_nmse, results_grid