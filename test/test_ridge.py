import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from src.ridge_scratch import RidgeScratch

def test_matches_sklearn():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 5))
    X = StandardScaler().fit_transform(X)
    y = 3*X[:,0] - 2*X[:,1] + 1.5*X[:,2] + rng.normal(0,.5,200)
    for alpha in (0.01, 1.0, 100.0):
        ours = RidgeScratch(alpha=alpha).fit(X,y)
        theirs = Ridge(alpha=alpha).fit(X,y)
        np.testing.assert_allclose(ours.coef_, theirs.coef_, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(ours.intercept_, theirs.intercept_, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(ours.predict(X), theirs.predict(X), rtol=1e-10, atol=1e-10)
