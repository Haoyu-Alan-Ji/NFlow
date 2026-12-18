"""Joint test-set projection for describing an already fitted prediction."""
import numpy as np


def project(L, D, signal, pred):
    """Estimate the intercept and five (product, residual) coefficient pairs.

    Both responses use exactly the same rows and all ten regressors at once.
    Population orthogonality does not imply sample orthogonality.
    """
    L, D, signal, pred = (np.asarray(a, dtype=np.float64) for a in (L, D, signal, pred))
    if L.ndim != 2 or L.shape[1] != 5 or D.shape != L.shape:
        raise ValueError("L and D must both have shape (n, 5)")
    if signal.shape != (len(L),) or pred.shape != signal.shape:
        raise ValueError("Expected one truth and prediction per basis row")
    X = np.column_stack((np.ones(len(L)), L, D))
    Y = np.column_stack((signal, pred))
    if not (np.isfinite(X).all() and np.isfinite(Y).all()):
        raise ValueError("Nonfinite test rows in projection")
    beta, _, rank, _ = np.linalg.lstsq(X, Y, rcond=None)
    if rank != X.shape[1]:
        raise ValueError("Projection coefficients are not identifiable")
    return dict(truth_coef=beta[1:, 0].reshape(2, 5).T,
                pred_coef=beta[1:, 1].reshape(2, 5).T,
                truth_intercept=float(beta[0, 0]), pred_intercept=float(beta[0, 1]))
