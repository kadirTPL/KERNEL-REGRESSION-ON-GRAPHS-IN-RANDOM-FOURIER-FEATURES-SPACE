from gsp import GraphSignalProcessor
from learning import BatchRffKrg, ClassicalBatchKrg

gsp = GraphSignalProcessor(A_train)

# 1) Batch RFF KRG
rff = BatchRffKrg(gsp, dimension=32, sigma=1.0, alpha=1e-2, beta=1e-2, seed=42)
rff.fit(X_train, T_train)
rff.save_model("artifacts/rff_krg.npz")

rff_loaded = BatchRffKrg(None, dimension=32, sigma=1.0)
rff_loaded.load_model("artifacts/rff_krg.npz")
y_rff = rff_loaded.predict(X_test)

# 2) Classical Batch KRG (baseline)
cls_krg = ClassicalBatchKrg(gsp, sigma=1.0, alpha=1e-2, beta=1e-2, jitter=1e-8)
cls_krg.fit(X_train, T_train)
cls_krg.save_model("artifacts/classical_krg.npz")

cls_loaded = ClassicalBatchKrg(None, sigma=1.0)
cls_loaded.load_model("artifacts/classical_krg.npz")
y_cls = cls_loaded.predict(X_test, batch_size=256)