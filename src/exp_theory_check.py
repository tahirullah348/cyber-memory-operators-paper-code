"""Check the SNR-optimal anchor weight g* = (G0 V + s2 b_n)/(V + s2) on a stationary-level model."""
import sys, numpy as np, json
sys.path.insert(0, '.'); import fro
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(7)
gamma, n = 0.7, 100; N, ncal = 6000, 2000; A, P = 3.0, 20; tau_c = 20 * n
b = fro.gl_weights(gamma, n); G0 = b.sum(); bn = b[n]
lams = np.concatenate([[0.0], np.logspace(-4, 0.5, 28), [np.inf]])
gs = np.array([fro.anchor_coef(gamma, n, l) for l in lams])
ratios = np.logspace(-2, 2, 9); ntr = 60
res = []
for Vr in ratios:
    auc = np.zeros((ntr, len(lams)))
    for tr in range(ntr):
        phi = np.exp(-1 / tau_c); lev = np.zeros(N); lev[0] = rng.normal() * np.sqrt(Vr)
        e = rng.normal(size=N) * np.sqrt(Vr * (1 - phi ** 2))
        for t in range(1, N): lev[t] = phi * lev[t - 1] + e[t]
        q = lev + rng.normal(size=N)
        lab = np.zeros(N, bool)
        for s in rng.choice(np.arange(ncal + n, N - P, 4 * n), 8, replace=False):
            q[s:s + P] += A; lab[s:s + P] = True
        base = fro._conv_valid(q, b)
        for j, g in enumerate(gs):
            y = base.copy(); y[n:] -= g * q[:N - n]
            mu, sd = np.nanmean(y[n:ncal]), np.nanstd(y[n:ncal])
            sc = np.abs((y - mu) / sd)
            auc[tr, j] = roc_auc_score(lab[ncal:], sc[ncal:])
    m = auc.mean(0); se = auc.std(0) / np.sqrt(ntr)
    jb = int(np.argmax(m))
    gstar = (G0 * Vr + bn) / (Vr + 1)
    lam_star = float(fro.lam_from_ratio(gamma, n, (gstar - bn) / (G0 - bn)))
    # AUC at theoretical g*
    res.append(dict(V=Vr, lam_best=float(lams[jb]), auc_best=float(m[jb]), auc0=float(m[0]), aucinf=float(m[-1]),
                    lam_star=lam_star, g_star=gstar, g_best=float(gs[jb]), auc_curve=m.tolist(), se=se.tolist()))
    print(f"V/s2={Vr:8.3f} best lam={lams[jb]:.4g} (AUC {m[jb]:.3f}) lam*={lam_star:.4g}  AUC0={m[0]:.3f} AUCinf={m[-1]:.3f}")
json.dump(dict(lams=[float(x) if np.isfinite(x) else 1e9 for x in lams], gs=gs.tolist(), G0=G0, bn=bn, res=res), open('../out/theory_check.json', 'w'))
