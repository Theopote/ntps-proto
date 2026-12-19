"""M4：成对相互作用律的发现（两体，中心力 + 线性阻尼）。

观测模型（像素单位；γ 以 1/s 计，与像素尺度无关）：
    a_i = s_i · f(r) · d̂ − γ v_i ,   d = x1 − x2,  r = |d|,  s_1 = +1, s_2 = −1
f(r)>0 表示斥力；两物体的 f 之比给出质量比（牛顿第三定律）：f_1/f_2 = m_2/m_1。

两种发现方法（可比较的共同输出：径向力曲线 f(r) 与阻尼 γ）：
* ``fit_power_library``：**参数化**——函数库 {d/r^p, p∈powers} + 阻尼项，相对阈值 STLSQ；
* ``fit_nonparametric``：**无函数库**——等频分箱径向中位数 + 阻尼的交替（backfitting）估计，
  只使用“中心力”这一结构假设。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ntps.perception.kinematics import sg_derivative

POWERS = (0, 1, 2, 3, 4, 5)       # 项 d / r^p：径向幅值 r^(1−p)


@dataclass
class PairSamples:
    d: np.ndarray            # (S,2) x1 − x2（像素）
    r: np.ndarray            # (S,)
    v: np.ndarray            # (S,2,2) [样本, 物体, xy]，像素/秒
    a: np.ndarray            # (S,2,2) 像素/秒²
    ep: np.ndarray = None    # (S,) 回合编号（交叉验证按回合划分）

    def subset(self, mask: np.ndarray) -> "PairSamples":
        return PairSamples(self.d[mask], self.r[mask], self.v[mask], self.a[mask],
                           None if self.ep is None else self.ep[mask])


def pair_samples(trajs, window: int = 15, polyorder: int = 3) -> PairSamples:
    """多个回合 -> 样本（Savitzky–Golay 求速度/加速度，裁掉两端 window//2 帧）。"""
    D, V, A, E = [], [], [], []
    h = window // 2
    for ei, tr in enumerate(trajs):
        pos = tr.interpolate_missing().pos          # (T,2,2)
        v = np.empty_like(pos); a = np.empty_like(pos)
        for b in range(2):
            for c in range(2):
                v[:, b, c] = sg_derivative(pos[:, b, c], tr.dt, 1, window, polyorder)
                a[:, b, c] = sg_derivative(pos[:, b, c], tr.dt, 2, window, polyorder)
        sl = slice(h, len(pos) - h)
        D.append((pos[:, 0] - pos[:, 1])[sl]); V.append(v[sl]); A.append(a[sl]); E.append(np.full(len(D[-1]), ei))
    d = np.concatenate(D)
    return PairSamples(d, np.linalg.norm(d, axis=1), np.concatenate(V), np.concatenate(A), np.concatenate(E))


def stlsq_relative(Theta: np.ndarray, y: np.ndarray, rel_thr: float = 0.02, max_iter: int = 20) -> np.ndarray:
    """相对贡献阈值的 STLSQ：列归一化后，|系数|/‖y‖ < rel_thr 的项被剔除（不受各列量纲影响）。"""
    norms = np.linalg.norm(Theta, axis=0)
    norms[norms == 0] = 1.0
    A = Theta / norms
    ynorm = max(np.linalg.norm(y), 1e-300)
    active = np.ones(Theta.shape[1], dtype=bool)
    c = np.zeros(Theta.shape[1])
    for _ in range(max_iter):
        c = np.zeros(Theta.shape[1])
        c[active] = np.linalg.lstsq(A[:, active], y, rcond=None)[0]
        new = active & (np.abs(c) / ynorm >= rel_thr)
        if not new.any():
            new = np.zeros_like(active); new[np.argmax(np.abs(c))] = True
        if np.array_equal(new, active):
            break
        active = new
    c = np.where(active, c, 0.0)
    return c / norms


# ------------------------------------------------------------------ 模型
@dataclass
class RadialLawModel:
    """统一接口：``f_signed(r, body)`` 给出沿 +d̂ 的径向加速度（带符号），``gamma[body]`` 为阻尼。"""
    name: str
    gamma: np.ndarray                       # (2,)
    _f: list = field(default_factory=list)  # 每个物体一个 callable(r)
    info: dict = field(default_factory=dict)

    def f_signed(self, r: np.ndarray, body: int) -> np.ndarray:
        return self._f[body](np.asarray(r, float))

    def f1(self, r):                         # 物体 1 的斥力曲线（>0 为斥力）
        return self.f_signed(r, 0)

    def f2(self, r):
        return -self.f_signed(r, 1)

    def predict_a(self, s: PairSamples) -> np.ndarray:
        dh = s.d / s.r[:, None]
        out = np.empty_like(s.a)
        for b in range(2):
            out[:, b] = self.f_signed(s.r, b)[:, None] * dh - self.gamma[b] * s.v[:, b]
        return out


def fit_power_library(s: PairSamples, powers=POWERS, rel_thr: float = 0.02) -> RadialLawModel:
    terms = np.stack([s.d / (s.r ** p)[:, None] for p in powers], axis=-1)      # (S,2,K)
    coefs, gammas, supports = [], [], []
    for b in range(2):
        y = s.a[:, b].reshape(-1)
        Theta = np.column_stack([s.v[:, b].reshape(-1)] + [terms[..., k].reshape(-1) for k in range(len(powers))])
        c = stlsq_relative(Theta, y, rel_thr)
        gammas.append(-c[0]); coefs.append(c[1:]); supports.append([p for p, ck in zip(powers, c[1:]) if ck != 0.0])
    pw = np.array(powers, float)

    def mk(ck):
        return lambda r: (np.asarray(r, float)[..., None] ** (1.0 - pw) * ck).sum(-1)

    return RadialLawModel("power_library", np.array(gammas), [mk(coefs[0]), mk(coefs[1])],
                          {"support_body1": supports[0], "support_body2": supports[1], "coef": coefs})


def fit_nonparametric(s: PairSamples, n_bins: int = 20, n_iter: int = 15) -> RadialLawModel:
    r, dh = s.r, s.d / s.r[:, None]
    edges = np.quantile(r, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(edges, r, side="right") - 1, 0, n_bins - 1)
    centers = np.array([np.median(r[idx == k]) for k in range(n_bins)])
    fs, gammas = [], []
    for b in range(2):
        a, v = s.a[:, b], s.v[:, b]
        g = 0.0
        prof = np.zeros(n_bins)
        for _ in range(n_iter):
            rad = ((a + g * v) * dh).sum(1)                           # 去掉阻尼后的径向分量
            prof = np.array([np.median(rad[idx == k]) for k in range(n_bins)])
            f = np.interp(r, centers, prof)
            g = -float((((a - f[:, None] * dh) * v).sum(1)).sum() / (v ** 2).sum())
        fs.append(prof); gammas.append(g)
    mk = lambda prof: (lambda rr: np.interp(np.asarray(rr, float), centers, prof))
    return RadialLawModel("nonparametric", np.array(gammas), [mk(fs[0]), mk(fs[1])],
                          {"centers": centers, "profiles": fs})


def _terms(s: PairSamples, powers):
    return np.stack([s.d / (s.r ** p)[:, None] for p in powers], axis=-1)       # (S,2,K)


def fit_power_library_subset(s: PairSamples, powers=POWERS, n_folds: int = 4, tol: float = 1.05,
                             max_terms: int = 3) -> RadialLawModel:
    """**穷举最优子集**的稀疏回归（库只有 6 项，63 个子集）+ 按回合的交叉验证：
    在支持集大小 ≤ max_terms 的子集里，取 CV 误差 ≤ tol × 最小 CV 误差中**最小**的子集（再按 CV 误差打破平局）。
    阻尼项始终保留。不使用任何真值。（共线的幂函数库上阈值法剪不动，见 DESIGN §8.4。）"""
    from itertools import combinations
    K = len(powers)
    terms = _terms(s, powers)
    eps = np.unique(s.ep)
    folds = np.array_split(np.random.default_rng(0).permutation(eps), n_folds)
    fold_masks = [np.isin(s.ep, f) for f in folds]
    subsets = [c for k in range(1, max_terms + 1) for c in combinations(range(K), k)]
    coefs, gammas, supports = [], [], []
    for b in range(2):
        y = s.a[:, b].reshape(-1)
        drag = s.v[:, b].reshape(-1)
        cols = [terms[:, :, k].reshape(-1) for k in range(K)]
        rows_fold = [np.repeat(m, 2) for m in fold_masks]          # 每个样本 2 个分量

        def design(sub):
            return np.column_stack([drag] + [cols[k] for k in sub])

        cvs = []
        for sub in subsets:
            X = design(sub)
            err = 0.0
            for rm in rows_fold:
                w = np.linalg.lstsq(X[~rm], y[~rm], rcond=None)[0]
                err += ((y[rm] - X[rm] @ w) ** 2).sum()
            cvs.append(err)
        cvs = np.array(cvs)
        ok = [i for i, c in enumerate(cvs) if c <= tol * cvs.min()]
        best = min(ok, key=lambda i: (len(subsets[i]), cvs[i]))
        sub = subsets[best]
        w = np.linalg.lstsq(design(sub), y, rcond=None)[0]
        full = np.zeros(K)
        for k, wk in zip(sub, w[1:]):
            full[k] = wk
        gammas.append(-w[0]); coefs.append(full); supports.append([powers[k] for k in sub])
    pw = np.array(powers, float)
    mk = lambda ck: (lambda r: (np.asarray(r, float)[..., None] ** (1.0 - pw) * ck).sum(-1))
    return RadialLawModel("power_library_subset", np.array(gammas), [mk(coefs[0]), mk(coefs[1])],
                          {"support_body1": supports[0], "support_body2": supports[1], "coef": coefs})


# ====================================================================== 扩展基线（M4-b）
def expanded_basis(r_ref: float):
    """径向力基函数 g(r)（沿 +d̂ 的幅值），尺度参数相对数据中位半径 r_ref（因此与像素标定无关）。
    L1 幂律 r^{1−p}；L2 + 汤川型屏蔽 e^{−r/λ}(1/r²+1/(λr))；L3 + 高斯力 r·e^{−r²/2w²}。"""
    basis = [(f"r^{1 - p}", (lambda r, p=p: r ** (1.0 - p))) for p in POWERS]
    for k in (0.25, 0.5, 1.0, 2.0):
        lam = k * r_ref
        basis.append((f"yukawa(lam={k}r~)", lambda r, lam=lam: np.exp(-r / lam) * (1.0 / r ** 2 + 1.0 / (lam * r))))
    for k in (0.4, 0.6, 0.8, 1.0, 1.4):
        w = k * r_ref
        basis.append((f"gauss(w={k}r~)", lambda r, w=w: r * np.exp(-r ** 2 / (2 * w * w))))
    return basis


def fit_basis_subset(s: PairSamples, basis, n_folds: int = 4, tol: float = 1.05, max_terms: int = 3,
                     name: str = "basis_subset") -> RadialLawModel:
    """通用基函数库上的穷举最优子集 + 按回合交叉验证（与 fit_power_library_subset 同一选择规则）。"""
    from itertools import combinations
    K = len(basis)
    dh = s.d / s.r[:, None]
    G = np.stack([(g(s.r)[:, None] * dh) for _, g in basis], axis=-1)           # (S,2,K)
    scale = np.sqrt((G ** 2).sum(axis=(0, 1)))
    scale[scale == 0] = 1.0
    Gn = G / scale
    eps = np.unique(s.ep)
    folds = np.array_split(np.random.default_rng(0).permutation(eps), n_folds)
    rows_fold = [np.repeat(np.isin(s.ep, f), 2) for f in folds]
    subsets = [c for k in range(1, max_terms + 1) for c in combinations(range(K), k)]
    coefs, gammas, supports = [], [], []
    for b in range(2):
        y = s.a[:, b].reshape(-1)
        drag = s.v[:, b].reshape(-1)
        dn = np.linalg.norm(drag)
        cols = [Gn[:, :, k].reshape(-1) for k in range(K)]
        design = lambda sub: np.column_stack([drag / dn] + [cols[k] for k in sub])
        cvs = np.empty(len(subsets))
        for i, sub in enumerate(subsets):
            X = design(sub)
            err = 0.0
            for rm in rows_fold:
                w = np.linalg.lstsq(X[~rm], y[~rm], rcond=None)[0]
                err += ((y[rm] - X[rm] @ w) ** 2).sum()
            cvs[i] = err
        ok = np.where(cvs <= tol * cvs.min())[0]
        best = min(ok, key=lambda i: (len(subsets[i]), cvs[i]))
        sub = subsets[best]
        w = np.linalg.lstsq(design(sub), y, rcond=None)[0]
        full = np.zeros(K)
        for k, wk in zip(sub, w[1:]):
            full[k] = wk / scale[k]
        gammas.append(-w[0] / dn); coefs.append(full); supports.append([basis[k][0] for k in sub])
    fs = [(lambda r, c=c: sum(ck * g(np.asarray(r, float)) for ck, (_, g) in zip(c, basis) if ck != 0.0)) for c in coefs]
    return RadialLawModel(name, np.array(gammas), fs, {"support_body1": supports[0], "support_body2": supports[1]})


def fit_expanded_subset(s: PairSamples, **kw) -> RadialLawModel:
    return fit_basis_subset(s, expanded_basis(float(np.median(s.r))), name="expanded_subset", **kw)


def fit_odd_linear(s: PairSamples, n_bins: int = 20, n_iter: int = 15, n_fit: int = 3) -> RadialLawModel:
    """物理结构先验：规则势 ⇒ 力是奇函数，f(r) = r·h(r²)。
    数据范围内用非参数曲线；范围内侧（r < 最小分箱中心）用 h 对 u=r² 的**线性外推**（取最内 n_fit 个分箱做直线拟合），
    而不是像 np.interp 那样取常数。外侧仍取常数。"""
    base = fit_nonparametric(s, n_bins, n_iter)
    c = base.info["centers"]
    funcs = []
    for prof, f0 in zip(base.info["profiles"], base._f):
        h = prof / c
        beta, alpha = np.polyfit(c[:n_fit] ** 2, h[:n_fit], 1)
        funcs.append(lambda r, f0=f0, a=alpha, b=beta: np.where(np.asarray(r, float) < c[0],
                                                                 np.asarray(r, float) * (a + b * np.asarray(r, float) ** 2),
                                                                 f0(r)))
    return RadialLawModel("odd_linear", base.gamma, funcs, dict(base.info))
