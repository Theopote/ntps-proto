import numpy as np
from ntps.symbolic import SINDy, polynomial_trig_library, stlsq
from ntps.symbolic.conservation import discover_conserved


def test_stlsq_recovers_sparse_system():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2))
    y = 3.0 * X[:, 0] - 2.0 * X[:, 1] ** 2
    lib = polynomial_trig_library(["a", "b"], degree=2, trig=True)
    m = SINDy(lib, threshold=0.1).fit(X, y)
    assert set(m.support()) == {"a", "b*b"}
    assert abs(m.coef_[lib.names.index("a"), 0] - 3.0) < 1e-6


def test_nullspace_finds_planted_law():
    rng = np.random.default_rng(1)
    blocks = []
    for _ in range(20):
        a = rng.normal(size=(5, 3)); a[:, 2] = (2 * a[:, 0] - a[:, 1]) + rng.normal()  # 每回合常数不同
        blocks.append(a)
    res = discover_conserved([b[:, :2] for b in blocks] and blocks, rel_tol=1e-6)
    # 第3列 = 2*col0 - col1 + 回合常数 → 守恒组合 (2,-1,-1)
    assert res.n_conserved == 1
    v = res.null_basis[0] / res.null_basis[0][0]
    assert np.allclose(v, [1, -0.5, -0.5], atol=1e-6)
