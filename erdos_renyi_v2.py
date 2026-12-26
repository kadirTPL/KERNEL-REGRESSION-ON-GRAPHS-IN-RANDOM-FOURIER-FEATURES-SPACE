"""Synthetic Erdős–Rényi experiment of Elias et al. (ICASSP 2021), Section 6.1.

Corrected, self-contained version of ``erdos_renyi.py`` and the experiment
cells of ``train.ipynb``. Generates the graph and the graph signals, selects
``sigma``, ``alpha``, and ``beta`` on separate datasets (5-fold
cross-validation for the batch models, the NMSE at the end of learning for
SGKRG), and runs the batch (Fig. 1a) and online (Fig. 1b) experiments over
independent runs.

Run ``python erdos_renyi_v2.py --runs 2 --samples 4000`` for a quick check,
``python erdos_renyi_v2.py --workers 6`` for the full experiment on six
processes, and ``python erdos_renyi_v2.py --merge-only`` to merge the saved
runs and plot them again.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable, Sequence
from multiprocessing import get_context
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_triangular

from gsp import GraphSignalProcessor
from learning import BatchRffKrg, SpectralClassicalBatchKrg
from sgkrg import SgKrg

MODEL_NAMES = ("rff16", "rff32", "krg")
SIGMA_SCALES = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)
ALPHAS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
BETAS = (0.0, 1e-3, 1e-2, 1e-1)
BATCH_SIZES = (10, 20, 50) + tuple(range(100, 3001, 100))
STEP_SIZES = (0.2, 0.15, 0.04)
CV_SEED_OFFSET = 10 ** 6
THREAD_ENV_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def nmse_ratio(Y: np.ndarray, T: np.ndarray) -> float:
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
        Linear error ratio. Average it over runs before converting to dB.
    """
    Y_arr = np.asarray(Y, dtype=np.float64)
    T_arr = np.asarray(T, dtype=np.float64)
    return float(np.sum((Y_arr - T_arr) ** 2) / np.sum(T_arr ** 2))


def to_db(ratio: float | np.ndarray) -> float | np.ndarray:
    """Convert linear NMSE ratios to dB with ``10 * log10``."""
    return 10.0 * np.log10(ratio)


def add_awgn(T: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise at a target SNR measured over the whole matrix.

    Parameters
    ----------
    T : np.ndarray
        Clean target matrix of shape ``(N, K)``.
    snr_db : float
        Signal-to-noise ratio in dB.
    rng : np.random.Generator
        Generator used to draw the noise.

    Returns
    -------
    np.ndarray
        Noisy target matrix of shape ``(N, K)``.
    """
    T_arr = np.asarray(T, dtype=np.float64)
    noise_var = np.mean(T_arr ** 2) / 10.0 ** (snr_db / 10.0)
    return T_arr + rng.normal(0.0, np.sqrt(noise_var), size=T_arr.shape)


def median_distance(X: np.ndarray, max_samples: int = 1000) -> float:
    """Median pairwise Euclidean distance between the first ``max_samples`` rows.

    Parameters
    ----------
    X : np.ndarray
        Input matrix of shape ``(N, d)``.
    max_samples : int, default=1000
        Number of rows used, to bound the ``O(N^2)`` cost.

    Returns
    -------
    float
        Median distance, used as the reference scale for ``sigma``.
    """
    X_arr = np.asarray(X, dtype=np.float64)[:max_samples]
    sq_norms = np.sum(X_arr ** 2, axis=1)
    sq_dist = np.maximum(sq_norms[:, None] + sq_norms[None, :] - 2.0 * X_arr @ X_arr.T, 0.0)
    return float(np.sqrt(np.median(sq_dist[np.triu_indices_from(sq_dist, k=1)])))


def k_fold_indices(
    num_samples: int, n_splits: int, rng: np.random.Generator
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Shuffle ``0..num_samples-1`` and split it into ``n_splits`` folds.

    Parameters
    ----------
    num_samples : int
        Number of samples to split.
    n_splits : int
        Number of folds (at least 2).
    rng : np.random.Generator
        Generator used for the shuffle.

    Returns
    -------
    list of tuple of np.ndarray
        ``(train_idx, val_idx)`` pairs, one per fold.

    Raises
    ------
    ValueError
        If ``n_splits < 2`` or ``n_splits > num_samples``.
    """
    if n_splits < 2 or n_splits > num_samples:
        raise ValueError("n_splits must be between 2 and num_samples.")

    folds = np.array_split(rng.permutation(num_samples), n_splits)
    return [
        (np.concatenate(folds[:i] + folds[i + 1:]), folds[i])
        for i in range(n_splits)
    ]


def make_model(
    name: str,
    gsp_processor: GraphSignalProcessor,
    sigma: float,
    alpha: float,
    beta: float,
    seed: int | None = None,
) -> BatchRffKrg | SpectralClassicalBatchKrg:
    """Build one of the batch models compared in Fig. 1a.

    Parameters
    ----------
    name : {"rff16", "rff32", "krg"}
        RFF-based KRG with ``D = 16`` or ``D = 32``, or the conventional KRG.
    gsp_processor : GraphSignalProcessor
        Graph signal processor holding the Laplacian.
    sigma : float
        Gaussian kernel bandwidth.
    alpha : float
        L2 regularization weight.
    beta : float
        Graph Laplacian smoothness regularization weight.
    seed : int or None, default=None
        Seed for the RFF parameters (ignored for ``"krg"``).

    Returns
    -------
    BatchRffKrg or SpectralClassicalBatchKrg
        Unfitted model.

    Raises
    ------
    ValueError
        If ``name`` is unknown.
    """
    if name == "rff16":
        return BatchRffKrg(gsp_processor, 16, sigma, alpha, beta, seed)
    if name == "rff32":
        return BatchRffKrg(gsp_processor, 32, sigma, alpha, beta, seed)
    if name == "krg":
        return SpectralClassicalBatchKrg(gsp_processor, sigma, alpha, beta)
    raise ValueError(f"Unknown model name {name!r}; expected one of {MODEL_NAMES}.")


class ErdosRenyi:
    """Erdős–Rényi graph with the synthetic graph signals of Section 6.1.

    The graph is drawn once in the constructor. Signals are drawn with the
    generator passed to :meth:`generate_samples`, so independent runs can
    share the graph while using independent data.

    Parameters
    ----------
    num_nodes : int, default=50
        Number of nodes ``K``.
    edge_prob : float, default=0.1
        Probability of each edge.
    seed : int or None, default=None
        Seed for the graph.

    Attributes
    ----------
    adjacency_matrix : np.ndarray
        Symmetric 0/1 adjacency matrix of shape ``(K, K)`` in ``np.float64``.
    gsp : GraphSignalProcessor
        Graph signal processor built from :attr:`adjacency_matrix`.

    Raises
    ------
    ValueError
        If ``num_nodes < 2`` or ``edge_prob`` is outside ``[0, 1]``.
    """

    def __init__(
        self,
        num_nodes: int = 50,
        edge_prob: float = 0.1,
        seed: int | None = None,
    ) -> None:
        if num_nodes < 2:
            raise ValueError("num_nodes must be at least 2.")
        if not 0.0 <= edge_prob <= 1.0:
            raise ValueError("edge_prob must be in [0, 1].")

        self.num_nodes = int(num_nodes)
        self.edge_prob = float(edge_prob)

        rng = np.random.default_rng(seed)
        upper = np.triu(rng.random((self.num_nodes, self.num_nodes)) < self.edge_prob, k=1)
        self.adjacency_matrix = (upper | upper.T).astype(np.float64)
        self.gsp = GraphSignalProcessor(self.adjacency_matrix)

    def generate_samples(
        self, num_samples: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw ``S`` input signals and their noise-free targets.

        ``C_S`` follows an inverse Wishart distribution with identity scale and
        ``S`` degrees of freedom, ``K`` vectors are drawn from ``N(0, C_S)``,
        and each target is ``t_n = argmin ||x_n - t||^2 + t^T L t = (I + L)^-1 x_n``.

        Parameters
        ----------
        num_samples : int
            Number of signals ``S``.
        rng : np.random.Generator
            Generator used for ``C_S`` and the Gaussian vectors.

        Returns
        -------
        X : np.ndarray
            Input signals of shape ``(S, K)``.
        T : np.ndarray
            Noise-free targets of shape ``(S, K)``.

        Notes
        -----
        Uses the Bartlett decomposition ``C_S^-1 = A A^T``, where ``A`` is
        lower triangular with ``A_ii^2 ~ chi2(S - i + 1)`` and standard normal
        entries below the diagonal. Then ``A^-T z ~ N(0, C_S)``, which needs a
        triangular solve (``O(S^2 K)``) instead of a full ``O(S^3)`` one. The
        upper triangle of ``A`` is never read. Memory is ``8 S^2`` bytes
        (3.2 GB for ``S = 20000``).
        """
        S = int(num_samples)
        K = self.num_nodes

        A = rng.standard_normal((S, S))
        A[np.diag_indices(S)] = np.sqrt(rng.chisquare(np.arange(S, 0, -1)))
        Z = rng.standard_normal((S, K))
        X = solve_triangular(A, Z, trans="T", lower=True, overwrite_b=True, check_finite=False)
        del A

        T = np.linalg.solve(np.eye(K) + self.gsp.laplacian, X.T).T
        return X, T

    def train_test_split(
        self,
        rng: np.random.Generator,
        num_samples: int = 20000,
        num_test: int = 1000,
        snr_db: float = 5.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate one dataset and split it into training and test parts.

        Parameters
        ----------
        rng : np.random.Generator
            Generator used for the data and the noise.
        num_samples : int, default=20000
            Total number of signals ``S``.
        num_test : int, default=1000
            Number of test samples (the last ``num_test`` signals).
        snr_db : float, default=5.0
            SNR of the noise added to the training targets.

        Returns
        -------
        X_train, X_test, T_train, T_test : np.ndarray
            Training targets are noisy; test targets are noise-free.

        Raises
        ------
        ValueError
            If ``num_test`` is not between 1 and ``num_samples - 1``.
        """
        if not 0 < num_test < num_samples:
            raise ValueError("num_test must be between 1 and num_samples - 1.")

        X, T = self.generate_samples(num_samples, rng)
        n_train = num_samples - num_test
        T_train = add_awgn(T[:n_train], snr_db, rng)
        return X[:n_train], X[n_train:], T_train, T[n_train:]


def cross_validate(
    gsp_processor: GraphSignalProcessor,
    X: np.ndarray,
    T_noisy: np.ndarray,
    T_clean: np.ndarray,
    model_name: str,
    sigma_scales: tuple[float, ...] = SIGMA_SCALES,
    alphas: tuple[float, ...] = ALPHAS,
    betas: tuple[float, ...] = BETAS,
    n_splits: int = 5,
    seed: int | list[int] | None = 0,
) -> tuple[dict[str, float], dict[tuple[float, float, float], float]]:
    """Select ``sigma``, ``alpha``, and ``beta`` by k-fold grid search.

    Models are trained on noisy fold targets and scored on the noise-free
    targets of the held-out fold. The score of a grid point is the mean fold
    NMSE ratio in dB. ``sigma`` is searched as a multiple of the median
    distance of the fold's training inputs, so the selected scale carries
    over to datasets of a different magnitude.

    Parameters
    ----------
    gsp_processor : GraphSignalProcessor
        Graph signal processor holding the Laplacian.
    X : np.ndarray
        Inputs of the separate CV dataset, shape ``(N, K)``.
    T_noisy : np.ndarray
        Noisy targets used for training, shape ``(N, K)``.
    T_clean : np.ndarray
        Noise-free targets used for scoring, shape ``(N, K)``.
    model_name : {"rff16", "rff32", "krg"}
        Model to tune.
    sigma_scales, alphas, betas : tuple of float
        Grid values. ``sigma = scale * median_distance``.
    n_splits : int, default=5
        Number of folds.
    seed : int, list of int, or None, default=0
        Seed for the fold split; the same seed gives the same folds.

    Returns
    -------
    best : dict
        ``sigma_scale``, ``alpha``, ``beta``, and ``nmse_db`` of the best point.
    grid : dict
        Mean CV NMSE in dB for every ``(sigma_scale, alpha, beta)``.
    """
    folds = k_fold_indices(len(X), n_splits, np.random.default_rng(seed))
    medians = [median_distance(X[train_idx]) for train_idx, _ in folds]

    grid = {}
    for scale in sigma_scales:
        for alpha in alphas:
            for beta in betas:
                ratios = []
                for (train_idx, val_idx), median in zip(folds, medians):
                    model = make_model(model_name, gsp_processor, scale * median, alpha, beta, 0)
                    model.fit(X[train_idx], T_noisy[train_idx])
                    ratios.append(nmse_ratio(model.predict(X[val_idx]), T_clean[val_idx]))
                grid[(scale, alpha, beta)] = float(to_db(np.mean(ratios)))

    best_key = min(grid, key=grid.get)
    best = dict(sigma_scale=best_key[0], alpha=best_key[1], beta=best_key[2],
                nmse_db=grid[best_key])
    return best, grid


def select_online_params(
    gsp_processor: GraphSignalProcessor,
    X_train: np.ndarray,
    T_train: np.ndarray,
    X_val: np.ndarray,
    T_val: np.ndarray,
    mu: float,
    sigma_scales: tuple[float, ...] = SIGMA_SCALES,
    alphas: tuple[float, ...] = ALPHAS,
    betas: tuple[float, ...] = BETAS,
    seed: int | None = 0,
) -> tuple[dict[str, float], dict[tuple[float, float, float], float]]:
    """Select SGKRG ``sigma``, ``alpha``, and ``beta`` by the NMSE at the end of learning.

    SGKRG runs once over the noisy training stream of a separate dataset for
    every grid point and is scored on the noise-free validation targets
    after the last iteration. Runs that diverge score ``inf``.

    Parameters
    ----------
    gsp_processor : GraphSignalProcessor
        Graph signal processor holding the Laplacian.
    X_train : np.ndarray
        Training stream inputs of shape ``(N, K)``.
    T_train : np.ndarray
        Noisy training stream targets of shape ``(N, K)``.
    X_val : np.ndarray
        Validation inputs of shape ``(N_val, K)``.
    T_val : np.ndarray
        Noise-free validation targets of shape ``(N_val, K)``.
    mu : float
        SGKRG step size.
    sigma_scales, alphas, betas : tuple of float
        Grid values. ``sigma = scale * median_distance(X_train)`` and
        ``alpha`` is in batch units, so SGKRG uses ``alpha / N``.
    seed : int or None, default=0
        Seed for the RFF parameters.

    Returns
    -------
    best : dict
        ``sigma_scale``, ``alpha`` (batch units), ``beta``, and ``nmse_db``.
    grid : dict
        Final validation NMSE in dB for every ``(sigma_scale, alpha, beta)``.
    """
    n_train = len(X_train)
    median = median_distance(X_train)

    grid = {}
    for scale in sigma_scales:
        for alpha in alphas:
            for beta in betas:
                sg = SgKrg(gsp_processor, 32, scale * median, alpha=alpha / n_train,
                           beta=beta, mu=mu, seed=seed)
                sg.fit(X_train, T_train, X_val, T_val, log_every=n_train, check_mu=False)
                finished = sg.iterations[-1] == n_train
                grid[(scale, alpha, beta)] = (float(to_db(sg.nmse_ratios[-1]))
                                              if finished else float("inf"))

    best_key = min(grid, key=grid.get)
    best = dict(sigma_scale=best_key[0], alpha=best_key[1], beta=best_key[2],
                nmse_db=grid[best_key])
    return best, grid


def run_synthetic_experiment(
    er: ErdosRenyi,
    params: dict[str, dict[str, float]],
    online_params: dict[float, dict[str, float]],
    runs: Sequence[int] = range(500),
    num_samples: int = 20000,
    num_test: int = 1000,
    snr_db: float = 5.0,
    batch_sizes: tuple[int, ...] = BATCH_SIZES,
    step_sizes: tuple[float, ...] = STEP_SIZES,
    log_every: int = 10,
    seed: int = 0,
    out_path: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, np.ndarray]:
    """Run the batch (Fig. 1a) and online (Fig. 1b) experiments.

    Every run draws a new dataset on the same graph. The batch models are
    trained on growing prefixes of a random training subset; SGKRG runs over
    the shuffled training samples followed by the test samples, as in the
    paper.

    Parameters
    ----------
    er : ErdosRenyi
        Graph and data generator.
    params : dict
        Output of :func:`cross_validate` for every name in ``MODEL_NAMES``.
    online_params : dict
        Output of :func:`select_online_params` for every step size.
    runs : sequence of int, default=range(500)
        Indices of the independent runs. Run ``r`` always draws the same
        data, so the runs can be split between processes.
    num_samples : int, default=20000
        Signals per run ``S``.
    num_test : int, default=1000
        Test samples per run.
    snr_db : float, default=5.0
        SNR of the noise on the training targets.
    batch_sizes : tuple of int
        Training set sizes ``N`` for Fig. 1a.
    step_sizes : tuple of float
        SGKRG step sizes ``mu`` for Fig. 1b.
    log_every : int, default=10
        SGKRG logging period.
    seed : int, default=0
        Base seed; run ``r`` uses the generator seeded with ``[seed, r]``.
    out_path : str, pathlib.Path, or None, default=None
        If given, results are saved to this ``.npz`` after every run.
    verbose : bool, default=True
        Print one line per run.

    Returns
    -------
    dict of np.ndarray
        Linear NMSE ratios per finished run, in the order of ``run_ids``:
        ``batch_<name>`` of shape ``(runs, len(batch_sizes))``,
        ``online_mu_<mu>`` of shape ``(runs, len(iterations))`` (``NaN``
        after a divergence), and ``batch_full`` (batch RFF ``D = 32`` on all
        training samples).

    Raises
    ------
    ValueError
        If the largest batch size exceeds the number of training samples.

    Notes
    -----
    ``sigma`` is ``sigma_scale * median_distance`` of each run's training
    inputs, because the data scale changes strongly between draws of
    ``C_S``. SGKRG uses ``alpha_SG = alpha / N_train``, since its ``alpha``
    acts once per sample and the SGKRG fixed point equals the batch solution
    with ``alpha_batch = N_train * alpha_SG``. The reference line of Fig. 1b
    is the batch RFF ``D = 32`` model with the ``rff32`` parameters.
    """
    n_train = num_samples - num_test
    if max(batch_sizes) > n_train:
        raise ValueError("The largest batch size exceeds the number of training samples.")

    run_ids = np.asarray(list(runs), dtype=np.int64)
    n_stream = num_samples
    iterations = np.unique(np.append(np.arange(0, n_stream + 1, log_every), n_stream))
    batch = {name: np.full((run_ids.size, len(batch_sizes)), np.nan) for name in MODEL_NAMES}
    online = {mu: np.full((run_ids.size, iterations.size), np.nan) for mu in step_sizes}
    batch_full = np.full(run_ids.size, np.nan)
    p_ref = params["rff32"]

    results: dict[str, np.ndarray] = {}
    for i, run in enumerate(run_ids.tolist()):
        rng = np.random.default_rng([seed, run])
        X_train, X_test, T_train, T_test = er.train_test_split(rng, num_samples, num_test, snr_db)
        median = median_distance(X_train)

        subset = rng.permutation(n_train)[:max(batch_sizes)]
        for j, size in enumerate(batch_sizes):
            for name in MODEL_NAMES:
                p = params[name]
                model = make_model(name, er.gsp, p["sigma_scale"] * median,
                                   p["alpha"], p["beta"], run)
                model.fit(X_train[subset[:size]], T_train[subset[:size]])
                batch[name][i, j] = nmse_ratio(model.predict(X_test), T_test)

        order = rng.permutation(n_train)
        X_stream = np.vstack([X_train[order], X_test])
        T_stream = np.vstack([T_train[order], add_awgn(T_test, snr_db, rng)])

        reference = BatchRffKrg(er.gsp, 32, p_ref["sigma_scale"] * median,
                                p_ref["alpha"], p_ref["beta"], run)
        reference.fit(X_train, T_train)
        batch_full[i] = nmse_ratio(reference.predict(X_test), T_test)

        for mu in step_sizes:
            p = online_params[mu]
            sg = SgKrg(er.gsp, 32, p["sigma_scale"] * median, alpha=p["alpha"] / n_train,
                       beta=p["beta"], mu=mu, seed=run)
            sg.fit(X_stream, T_stream, X_test, T_test, log_every=log_every)
            online[mu][i, :sg.nmse_ratios.size] = sg.nmse_ratios

        results = dict(
            batch_sizes=np.asarray(batch_sizes),
            iterations=iterations,
            step_sizes=np.asarray(step_sizes, dtype=np.float64),
            run_ids=run_ids[:i + 1],
            runs_done=np.asarray(i + 1),
            batch_full=batch_full[:i + 1],
            **{f"batch_{name}": batch[name][:i + 1] for name in MODEL_NAMES},
            **{f"online_mu_{mu}": online[mu][:i + 1] for mu in step_sizes},
            **{f"params_{name}": np.array([params[name]["sigma_scale"], params[name]["alpha"],
                                           params[name]["beta"]]) for name in MODEL_NAMES},
            **{f"params_online_mu_{mu}": np.array([online_params[mu]["sigma_scale"],
                                                   online_params[mu]["alpha"],
                                                   online_params[mu]["beta"]])
               for mu in step_sizes},
        )
        if out_path is not None:
            path = Path(out_path)
            if path.parent != Path("."):
                path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **results)
        if verbose:
            print(f"Run {run + 1} done ({i + 1}/{run_ids.size} in this process): "
                  f"N={batch_sizes[-1]} "
                  + ", ".join(f"{name} {to_db(batch[name][i, -1]):.2f} dB"
                              for name in MODEL_NAMES),
                  flush=True)

    return results


def plot_fig1(results: dict[str, np.ndarray], out_dir: str | Path) -> None:
    """Plot Fig. 1 (a: batch, b: online) from averaged NMSE ratios.

    Parameters
    ----------
    results : dict of np.ndarray
        Output of :func:`run_synthetic_experiment` or its saved ``.npz``.
    out_dir : str or pathlib.Path
        Directory for ``fig1.png`` and ``fig1.pdf``.
    """
    labels = {"rff16": "Batch RFF-based KRG D = 16",
              "rff32": "Batch RFF-based KRG D = 32",
              "krg": "Batch KRG"}
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 8))

    sizes = np.asarray(results["batch_sizes"])
    for name in MODEL_NAMES:
        curve = to_db(np.mean(results[f"batch_{name}"], axis=0))
        ax1.plot(np.r_[0, sizes], np.r_[0.0, curve], label=labels[name])
    ax1.set(xlabel="Number of training samples N", ylabel="NMSE (dB)",
            xlim=(0, sizes[-1]), title="(a) Batch-based solutions")

    iterations = np.asarray(results["iterations"])
    for mu in np.asarray(results["step_sizes"]):
        curve = to_db(np.nanmean(results[f"online_mu_{mu}"], axis=0))
        ax2.plot(iterations, curve, label=f"SGKRG \u03bc = {mu}")
    ax2.axhline(to_db(np.mean(results["batch_full"])), color="k", linestyle="--",
                label="Batch RFF-based KRG D = 32 (all training data)")
    ax2.set(xlabel="Iteration n", ylabel="NMSE (dB)", xlim=(0, iterations[-1]),
            title="(b) Online solution")

    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig1.png", dpi=300)
    fig.savefig(out / "fig1.pdf")
    plt.close(fig)


def merge_results(paths: Sequence[str | Path]) -> dict[str, np.ndarray]:
    """Merge result files of disjoint sets of runs, ordered by run index.

    Parameters
    ----------
    paths : sequence of str or pathlib.Path
        ``.npz`` files written by :func:`run_synthetic_experiment`.

    Returns
    -------
    dict of np.ndarray
        Results of all runs, in the same layout as a single result file.

    Raises
    ------
    ValueError
        If there is nothing to merge, the files were made with different
        settings, or a run index appears in more than one file.
    """
    parts = []
    for path in paths:
        with np.load(path) as data:
            parts.append({key: data[key] for key in data.files})
    if not parts:
        raise ValueError("No result files to merge.")

    shared = [key for key in parts[0]
              if key in ("batch_sizes", "iterations", "step_sizes") or key.startswith("params_")]
    per_run = [key for key in parts[0]
               if key.startswith(("batch_", "online_mu_")) and key != "batch_sizes"]
    for part in parts[1:]:
        if any(not np.array_equal(part[key], parts[0][key]) for key in shared):
            raise ValueError("Result files were made with different settings.")

    run_ids = np.concatenate([part["run_ids"] for part in parts])
    if np.unique(run_ids).size != run_ids.size:
        raise ValueError("A run index appears in more than one result file.")

    order = np.argsort(run_ids)
    merged = {key: parts[0][key] for key in shared}
    merged.update({key: np.concatenate([part[key] for part in parts])[order] for key in per_run})
    merged["run_ids"] = run_ids[order]
    merged["runs_done"] = np.asarray(run_ids.size)
    return merged


def save_params(
    file_path: str | Path,
    params: dict[str, dict[str, float]],
    online_params: dict[float, dict[str, float]],
) -> None:
    """Save the selected batch and SGKRG parameters to a JSON file.

    Parameters
    ----------
    file_path : str or pathlib.Path
        Destination ``.json`` path. Parent directories are created if needed.
    params : dict
        Batch parameters per model name.
    online_params : dict
        SGKRG parameters per step size.
    """
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"batch": params, "online": {str(mu): p for mu, p in online_params.items()}}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_params(
    file_path: str | Path,
) -> tuple[dict[str, dict[str, float]], dict[float, dict[str, float]]]:
    """Load parameters written by :func:`save_params`.

    Parameters
    ----------
    file_path : str or pathlib.Path
        Source ``.json`` path.

    Returns
    -------
    params : dict
        Batch parameters per model name.
    online_params : dict
        SGKRG parameters per step size.
    """
    data = json.loads(Path(file_path).read_text(encoding="utf-8"))
    return data["batch"], {float(mu): p for mu, p in data["online"].items()}


def parallel_map(func: Callable, tasks: Sequence, workers: int) -> list:
    """Apply ``func`` to every task on up to ``workers`` processes.

    Parameters
    ----------
    func : callable
        Module-level function taking one task.
    tasks : sequence
        Picklable task arguments.
    workers : int
        Maximum number of processes. With one process the tasks run here.

    Returns
    -------
    list
        Results in the order of ``tasks``.

    Notes
    -----
    Each process gets an equal share of the CPU threads for NumPy's linear
    algebra, so the processes do not compete for the same cores. The
    ``spawn`` start method is used on every platform, so the thread limits
    take effect before NumPy is imported in the new processes.
    """
    processes = min(workers, len(tasks))
    if processes <= 1:
        return [func(task) for task in tasks]

    threads = str(max(1, (os.cpu_count() or 1) // processes))
    for var in THREAD_ENV_VARS:
        os.environ[var] = threads
    with get_context("spawn").Pool(processes) as pool:
        return pool.map(func, tasks, chunksize=1)


def _cross_validate_task(task: tuple) -> dict[str, float]:
    """Run :func:`cross_validate` for one model inside :func:`parallel_map`."""
    gsp_processor, X, T_noisy, T_clean, name, seed = task
    return cross_validate(gsp_processor, X, T_noisy, T_clean, name, seed=seed)[0]


def _select_online_task(task: tuple) -> dict[str, float]:
    """Run :func:`select_online_params` for one step size inside :func:`parallel_map`."""
    gsp_processor, X_train, T_train, X_val, T_val, mu = task
    return select_online_params(gsp_processor, X_train, T_train, X_val, T_val, mu)[0]


def _run_chunk_task(task: tuple) -> Path:
    """Run one block of runs inside :func:`parallel_map` and return its result file."""
    er, params, online_params, runs, num_samples, num_test, snr_db, seed, out_path = task
    run_synthetic_experiment(er, params, online_params, runs=runs, num_samples=num_samples,
                             num_test=num_test, snr_db=snr_db, seed=seed, out_path=out_path)
    return Path(out_path)


def select_parameters(
    er: ErdosRenyi,
    cv_samples: int = 2000,
    num_samples: int = 20000,
    num_test: int = 1000,
    snr_db: float = 5.0,
    seed: int = 0,
    workers: int = 1,
) -> tuple[dict[str, dict[str, float]], dict[float, dict[str, float]]]:
    """Select the batch and SGKRG parameters on two separate datasets.

    Parameters
    ----------
    er : ErdosRenyi
        Graph and data generator.
    cv_samples : int, default=2000
        Size of the cross-validation dataset for the batch models.
    num_samples : int, default=20000
        Size of the SGKRG selection dataset (same as one run).
    num_test : int, default=1000
        Validation samples of the SGKRG selection dataset.
    snr_db : float, default=5.0
        SNR of the noise on the training targets.
    seed : int, default=0
        Base seed; the datasets never coincide with a run's data.
    workers : int, default=1
        Maximum number of processes.

    Returns
    -------
    params : dict
        Output of :func:`cross_validate` per model name.
    online_params : dict
        Output of :func:`select_online_params` per step size.
    """
    cv_rng = np.random.default_rng([seed, CV_SEED_OFFSET])
    X_cv, T_cv = er.generate_samples(cv_samples, cv_rng)
    T_cv_noisy = add_awgn(T_cv, snr_db, cv_rng)
    cv_tasks = [(er.gsp, X_cv, T_cv_noisy, T_cv, name, [seed, CV_SEED_OFFSET + 1])
                for name in MODEL_NAMES]
    params = dict(zip(MODEL_NAMES, parallel_map(_cross_validate_task, cv_tasks, workers)))

    sg_rng = np.random.default_rng([seed, CV_SEED_OFFSET + 2])
    X_sg, X_sg_val, T_sg, T_sg_val = er.train_test_split(sg_rng, num_samples, num_test, snr_db)
    sg_tasks = [(er.gsp, X_sg, T_sg, X_sg_val, T_sg_val, mu) for mu in STEP_SIZES]
    online_params = dict(zip(STEP_SIZES, parallel_map(_select_online_task, sg_tasks, workers)))
    return params, online_params


def main() -> None:
    """Select the parameters, run the Fig. 1 experiments, and plot them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=500, help="independent runs")
    parser.add_argument("--samples", type=int, default=20000, help="signals per run (S)")
    parser.add_argument("--test", type=int, default=1000, help="test samples per run")
    parser.add_argument("--cv-samples", type=int, default=2000, help="size of the CV dataset")
    parser.add_argument("--seed", type=int, default=0, help="base seed")
    parser.add_argument("--out", default="artifacts", help="output directory")
    parser.add_argument("--workers", type=int, default=1,
                        help="parallel processes (about 3.5 GB of RAM each for S=20000)")
    parser.add_argument("--params", default=None,
                        help="reuse a params.json instead of selecting the parameters again")
    parser.add_argument("--merge-only", action="store_true",
                        help="only merge the result files in <out>/parts and plot them")
    args = parser.parse_args()

    snr_db = 5.0
    out_dir = Path(args.out)
    parts_dir = out_dir / "parts"

    if args.merge_only:
        results = merge_results(sorted(parts_dir.glob("runs_*.npz")))
    else:
        er = ErdosRenyi(num_nodes=50, edge_prob=0.1, seed=args.seed)
        if args.params is not None:
            params, online_params = load_params(args.params)
        else:
            params, online_params = select_parameters(
                er, args.cv_samples, args.samples, args.test, snr_db, args.seed, args.workers)
            save_params(out_dir / "params.json", params, online_params)

        for name, p in params.items():
            print(f"CV {name}: sigma = {p['sigma_scale']} x median distance, "
                  f"alpha = {p['alpha']}, beta = {p['beta']} ({p['nmse_db']:.2f} dB)", flush=True)
        for mu, p in online_params.items():
            print(f"SGKRG mu = {mu}: sigma = {p['sigma_scale']} x median distance, "
                  f"alpha = {p['alpha']} / N, beta = {p['beta']} ({p['nmse_db']:.2f} dB)",
                  flush=True)

        chunks = [chunk for chunk in np.array_split(np.arange(args.runs), max(1, args.workers))
                  if chunk.size]
        tasks = [(er, params, online_params, chunk.tolist(), args.samples, args.test, snr_db,
                  args.seed, parts_dir / f"runs_{chunk[0]:04d}_{chunk[-1]:04d}.npz")
                 for chunk in chunks]
        results = merge_results(parallel_map(_run_chunk_task, tasks, args.workers))

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "fig1_results.npz", **results)
    plot_fig1(results, out_dir)


if __name__ == "__main__":
    start = time.time()
    main()
    end = time.time()

    elapsed = end - start

    print(f"Total time for the experiment: {elapsed / 60:.2f} minutes")
