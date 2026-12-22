import numpy as np

from gsp import GraphSignalProcessor
from sgkrg import SgKrg

gsp = GraphSignalProcessor(A_train)

sg = SgKrg(gsp, dimension=32, sigma=1.0, alpha=1e-4, beta=1e-2, mu=0.04, seed=42)
sg.fit(X_train, T_train, X_test, T_test, log_every=10)
print(f"mu = {sg.mu}, Eq. (24) upper bound = {sg.mu_bound:.4f}")

nmse_db = 10 * np.log10(sg.nmse_ratios)
print(f"final test NMSE: {nmse_db[-1]:.2f} dB after {sg.iterations[-1]} iterations")
sg.save_model("artifacts/sgkrg.npz")

sg_loaded = SgKrg(None, dimension=32, sigma=1.0)
sg_loaded.load_model("artifacts/sgkrg.npz")
y_sg = sg_loaded.predict(X_test)
