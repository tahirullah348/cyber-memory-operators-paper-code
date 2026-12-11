"""Proposition 13: optimal anchor weight with and without the covariance term C (AR(1) design of Fig. 15)."""
import sys, json, numpy as np
sys.path.insert(0, '.')
import fro
T = json.load(open('../out/theory_check.json'))
g, n = 0.7, 100; b = fro.gl_weights(g, n); G0, bn = b.sum(), b[n]; rho = np.exp(-1 / (20 * n)); k = np.arange(n + 1)
print('G0 = %.2f, C/V = %.3f' % (G0, np.sum(b * (rho ** (n - k) - 1))))
for r in T['res']:
    V = r['V']; C = V * np.sum(b * (rho ** (n - k) - 1))
    gC = np.clip((G0 * V + bn + C) / (V + 1), bn, G0)
    lamC = float(fro.lam_from_ratio(g, n, (gC - bn) / (G0 - bn)))
    print(f"V/s2={V:8.3f}  empirical best={r['lam_best']:.4g}  lambda*(C=0)={r['lam_star']:.4g}  lambda*(with C)={lamC:.4g}")
