import numpy as np

from gsp import GraphSignalProcessor
from sgkrg import SgKrg

gsp = GraphSignalProcessor(A_train)

# 1) Online SGKRG with test NMSE logging
sg = SgKrg(gsp, dimension=32, sigma=1.0, alpha=1e-4, beta=1e-2, mu=0.04, seed=42)
sg.fit(X_train, T_train, X_test, T_test, log_every=10)
mu_bound = sg.mu_bound
nmse_db = 10 * np.log10(sg.nmse_ratios)
sg.save_model("artifacts/sgkrg.npz")

sg_loaded = SgKrg(None, dimension=32, sigma=1.0)
sg_loaded.load_model("artifacts/sgkrg.npz")
y_sg = sg_loaded.predict(X_test)
