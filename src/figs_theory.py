import sys, json, numpy as np
sys.path.insert(0, '.')
from style import *
import fro
from ml import E1b
from scipy.special import gamma as G
from scipy.integrate import quad
from mpl_toolkits.mplot3d import Axes3D  # noqa
OUT = '../figures/'
rng = np.random.default_rng(3)
def GL(x, gam, dt):
    b = fro.gl_weights(gam, len(x) - 1); return dt ** gam * np.convolve(x, b)[:len(x)]
def Gl(L, g, lam): return L ** g * (E1b(-lam * L, g + 1) if lam > 0 else 1 / G(g + 1))
def ar1(n, phi, s):
    e = rng.normal(size=n) * s; x = np.zeros(n)
    for i in range(1, n): x[i] = phi * x[i - 1] + e[i]
    return x

# ---- Fig 1: cold start (synthetic) ----
dt = 0.02; t = np.arange(0, 20 + dt, dt); true = 10 + 1.2 * np.sin(0.8 * t) + 0.6 * np.sin(2.1 * t) + ar1(len(t), 0.98, 0.08)
obs = true.copy(); eps = 6.0; obs[0] += eps
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
ax[0].plot(t, true, color=GRAY, lw=1.0, label='underlying signal')
ax[0].plot(t, obs, color=NAVY, lw=1.0, label='observed signal')
ax[0].plot([0], [obs[0]], 'o', color=BRICK, ms=4, label='corrupted anchor sample')
ax[0].set_xlabel('time $w$'); ax[0].set_ylabel('$q(w)$'); ax[0].legend(loc='upper right'); tag(ax[0], 'a')
ax[1].plot(t, obs, color=GRAY, lw=1.0, label='raw state $q(w)$ (classical operator)')
for lam, c in [(0.0, BRICK), (0.2, BLUE), (0.6, NAVY)]:
    dc = obs - np.exp(-lam * t) * obs[0]; dcl = true - np.exp(-lam * t) * true[0]
    ax[1].plot(t, dc, color=c, lw=1.2, label=f'$\\Delta^{{\\psi,\\lambda}}q$, $\\lambda={lam:g}$, corrupted anchor')
    ax[1].plot(t, dcl, color=c, lw=0.9, ls=':')
ax[1].plot([], [], color=INK2, ls=':', lw=0.9, label='same, clean anchor')
ax[1].set_xlabel('time $w$'); ax[1].set_ylabel('deviation'); tag(ax[1], 'b')
h, l = ax[1].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=3, fontsize=6.8, bbox_to_anchor=(0.5, -0.12))
ax[0].legend(loc='upper right', fontsize=6.8)
plt.tight_layout(); plt.savefig(OUT + 'fig01_coldstart.pdf'); plt.close()

# ---- Fig 2: drift (corrected) ----
dt = 1.0; t = np.arange(0, 400); base = 0.06 * t + 3 * np.sin(2 * np.pi * t / 400)
q = base + rng.normal(size=len(t)) * 0.6; q[300:312] += 6
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
ax[0].plot(t, q, color=NAVY, lw=0.9, label='observed signal'); ax[0].plot(t, base, color=GRAY, lw=1.2, ls='--', label='legitimate drifting baseline')
ax[0].axvspan(300, 312, color=SHADE, lw=0, label='true anomaly'); ax[0].set_xlabel('time'); ax[0].set_ylabel('$q(t)$'); ax[0].legend(loc='upper left'); tag(ax[0], 'a')
g, n = 0.7, 40
for lam, c, lb in [(0.0, BRICK, 'single anchor, $\\lambda=0$'), (0.05, BLUE, 'single anchor, $\\lambda=0.05$')]:
    y = GL(q - np.exp(-lam * t) * q[0], g, 1.0); ax[1].plot(t, y / np.std(y[:200]), color=c, lw=1.1, label=lb)
y = fro.fro_sliding(q, g, n, 0.0); z = (y - np.nanmean(y[n:200])) / np.nanstd(y[n:200])
ax[1].plot(t, z, color=NAVY, lw=1.1, label=f'sliding anchor ($n={n}$), $\\lambda=0$')
ax[1].axvspan(300, 312, color=SHADE, lw=0); ax[1].set_xlabel('time'); ax[1].set_ylabel('standardised operator output'); ax[1].legend(loc='upper left'); tag(ax[1], 'b')
plt.tight_layout(); plt.savefig(OUT + 'fig02_drift.pdf'); plt.close()

# ---- Fig 3: anchor weight ----
fig, ax = plt.subplots(figsize=(4.2, 2.7)); u = np.linspace(0, 20, 300)
for i, l in enumerate([0.0, 0.05, 0.15, 0.4, 1.0]):
    ax.plot(u, np.exp(-l * u), color=(BRICK if l == 0 else SEQ[i + 1]), label=f'$\\lambda={l:g}$')
ax.set_xlabel('$\\psi(w)-\\psi(a)$'); ax.set_ylabel('anchor weight $e^{-\\lambda[\\psi(w)-\\psi(a)]}$'); ax.legend()
plt.savefig(OUT + 'fig03_weight.pdf'); plt.close()

# ---- Fig 5 & 6: ensemble-mean response, eq. (22) ----
dt = 0.02; t = np.arange(0, 20 + dt, dt); R = 300
Q = np.array([0.8 * np.cos(0.9 * t) + 0.25 * np.sin(2 * t) + ar1(len(t), 0.995, 0.03) for _ in range(R)])
def resp(lam):
    if lam == 'cl': D = Q
    else: D = Q - np.exp(-lam * t)[None, :] * Q[:, :1]
    return np.mean([GL(d, 0.7, dt) for d in D], 0)
fig, ax = plt.subplots(figsize=(5.6, 2.9))
ax.plot(t, resp('cl'), color=INK, ls='--', lw=1.3, label='classical ($\\lambda\\to\\infty$)')
ax.plot(t, resp(0.0), color=BRICK, label='reference-anchored ($\\lambda=0$)')
ax.plot(t, resp(0.15), color=BLUE, label='exponentially weighted, $\\lambda=0.15$')
ax.plot(t, resp(0.4), color=NAVY, label='exponentially weighted, $\\lambda=0.4$')
ax.set_xlabel('time $\\tau$'); ax.set_ylabel('ensemble-mean response'); ax.legend(loc='lower left', fontsize=7)
plt.savefig(OUT + 'fig05_response.pdf'); plt.close()
lams = np.concatenate([[0], np.logspace(-2, np.log10(6), 26)])
Z = np.array([resp(l) for l in lams]); cl = resp('cl')
fig = plt.figure(figsize=(6.2, 4.2)); ax = fig.add_subplot(111, projection='3d')
T, Lm = np.meshgrid(t[::10], np.log10(np.maximum(lams, 5e-3)))
ax.plot_surface(T, Lm, Z[:, ::10], cmap='PuBu_r', edgecolor='none', alpha=0.92, rstride=1, cstride=1, linewidth=0, antialiased=True)
ax.plot(t[::10], np.full(len(t[::10]), np.log10(6) + 0.15), cl[::10], color=INK, ls='--', lw=1.3, label='classical limit')
ax.set_xlabel('time $\\tau$', labelpad=4); ax.set_ylabel('$\\lambda$ (log scale)', labelpad=4); ax.set_zlabel('mean response', labelpad=3)
ax.set_yticks([np.log10(5e-3), -1, 0, np.log10(6)]); ax.set_yticklabels(['0', '0.1', '1', '6'])
ax.view_init(elev=24, azim=-58); ax.legend(loc='upper left', bbox_to_anchor=(0.05, 0.92))
for a in (ax.xaxis, ax.yaxis, ax.zaxis): a.pane.set_facecolor('#f7f7f7'); a.pane.set_edgecolor('#d0d0d0')
plt.savefig(OUT + 'fig06_surface.pdf'); plt.close()

# ---- Fig 7: convergence (exact closed form, bound, numerical GL) ----
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
gam, tau = 0.7, 2.0; dtn = 1e-3; tt = np.arange(0, tau + dtn / 2, dtn); qa = 1.0
lv = np.logspace(-1.3, 2, 30)
num = [abs(GL(-np.exp(-l * tt) * qa, gam, dtn)[-1]) for l in lv]
ex = [Gl(tau, gam, l) for l in lv]; bd = [((tau / 2) ** (gam - 1) / l + np.exp(-l * tau / 2) * (tau / 2) ** gam / gam) / G(gam) for l in lv]
ax[0].loglog(lv, bd, color=SLATE, lw=1.2, label='upper bound of Proposition 9')
ax[0].loglog(lv, ex, color=NAVY, lw=1.4, label='exact value $\\|q(a)\\|G_{\\lambda,\\gamma}(L)$')
ax[0].loglog(lv, num, 'o', color=BLUE, ms=3, mfc='white', mew=0.9, label='Grünwald–Letnikov, $\\Delta t=10^{-3}$')
ax[0].loglog(lv, tau ** (gam - 1) / G(gam) / lv, color=GRAY, ls='--', lw=1, label='asymptote $L^{\\gamma-1}/(\\lambda\\Gamma(\\gamma))$')
ax[0].set_xlabel('$\\lambda$'); ax[0].set_ylabel('error at fixed $\\tau$'); ax[0].legend(fontsize=6.6, loc='lower left'); tag(ax[0], 'a')
lv = np.logspace(0, 3.5, 25); Ls = np.concatenate([np.logspace(-5, -1, 60), np.linspace(0.1, 1, 60)])
for i, (g, c, m) in enumerate([(0.3, STEEL, 'o'), (0.7, BLUE, 's'), (1.0, NAVY, '^'), (1.5, SLATE, 'D')]):
    sup = [max(Gl(L, g, l) for L in Ls) for l in lv]
    ax[1].loglog(lv, sup, color=c, marker=m, ms=2.8, lw=1.1, label=f'$\\gamma={g:g}$, slope $-{min(g,1):g}$')
ax[1].set_xlabel('$\\lambda$'); ax[1].set_ylabel('maximum error over $\\tau\\in(a,b]$'); ax[1].legend(fontsize=6.6, loc='lower left'); tag(ax[1], 'b')
plt.tight_layout(); plt.savefig(OUT + 'fig07_convergence.pdf'); plt.close()

# ---- Fig 8: closed-form coefficient (3D) and derivative interpolation ----
fig = plt.figure(figsize=(7.4, 3.3))
ax = fig.add_subplot(121, projection='3d')
xg = np.linspace(-2, 3, 40); gg = np.linspace(0.2, 2.0, 30); X, Gm = np.meshgrid(xg, gg)
Zr = np.array([[G(g + 1) * E1b(-10 ** x, g + 1) for x in xg] for g in gg])
ax.plot_surface(X, Gm, Zr, cmap='PuBu', edgecolor='none', alpha=0.95, linewidth=0)
ax.set_xlabel('$\\log_{10}(\\lambda L)$', labelpad=2); ax.set_ylabel('$\\gamma$', labelpad=2); ax.set_zlabel('$r_{\\lambda}$', labelpad=1)
ax.view_init(elev=26, azim=-130); tag3d(ax, 'a')
for a in (ax.xaxis, ax.yaxis, ax.zaxis): a.pane.set_facecolor('#f7f7f7'); a.pane.set_edgecolor('#d0d0d0')
ax2 = fig.add_subplot(122); a0, th, q0 = 0.0, 0.5, 1.3
def capu(tq): return quad(lambda w: 3 * np.cos(3 * w), a0, tq, weight='alg', wvar=(0, -th), limit=200)[0] / G(1 - th) if False else quad(lambda w: (tq - w) ** (-th) * 3 * np.cos(3 * w), a0, tq, limit=300)[0] / G(1 - th)
tq = np.linspace(0.05, 3, 70); cv = np.array([capu(x) for x in tq])
ax2.plot(tq, cv, color=BRICK, label='$\\psi$-Caputo ($\\lambda=0$)')
for i, l in enumerate([0.5, 2.0, 8.0]):
    ax2.plot(tq, cv + l * q0 * tq ** (1 - th) * np.array([E1b(-l * x, 2 - th) for x in tq]), color=SEQ[i + 2], label=f'$\\lambda={l:g}$')
ax2.plot(tq, cv + q0 * tq ** (-th) / G(1 - th), color=INK, ls='--', lw=1.2, label='$\\psi$-Riemann–Liouville ($\\lambda\\to\\infty$)')
ax2.set_ylim(-6.5, 5); ax2.set_xlabel('$\\tau$'); ax2.set_ylabel('${}^{\\psi,\\lambda}\\mathcal{D}^{0.5}_{0+}q(\\tau)$'); ax2.legend(fontsize=6.4, loc='lower center', ncol=2); tag(ax2, 'b')
plt.tight_layout(); plt.savefig(OUT + 'fig08_closedform.pdf'); plt.close()

# ---- trade-off figure ----
T = json.load(open('../out/theory_check.json')); lams = np.array(T['lams']); res = T['res']
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7)); xl = np.where(lams == 0, 3e-5, np.where(lams > 1e8, 10, lams))
for i, k in enumerate([0, 2, 4, 6, 8]):
    r = res[k]; ax[0].semilogx(xl, r['auc_curve'], color=SEQ[i + 1], marker='o', ms=2.0, lw=1.1, label=f'$V/\\sigma^2={r["V"]:.2g}$')
    ax[0].axvline(r['lam_star'], color=SEQ[i + 1], ls=':', lw=0.9)
ax[0].set_xticks([3e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10]); ax[0].set_xticklabels(['0', '$10^{-4}$', '$10^{-3}$', '$10^{-2}$', '$10^{-1}$', '1', '$\\infty$'])
ax[0].set_xlabel('$\\lambda$ (per sample)'); ax[0].set_ylabel('AUC-ROC'); ax[0].legend(fontsize=6.6); tag(ax[0], 'a')
V = [r['V'] for r in res]
ax[1].loglog(V, [r['lam_star'] for r in res], color=NAVY, label='$\\lambda^*$ from Proposition 13')
ax[1].loglog(V, [max(r['lam_best'], 1e-4) for r in res], ls='none', marker='s', ms=4.5, color=OCHRE, label='empirical optimum on grid')
ax[1].set_xlabel('$V/\\sigma^2$'); ax[1].set_ylabel('optimal $\\lambda$'); ax[1].legend(); tag(ax[1], 'b')
plt.tight_layout(); plt.savefig(OUT + 'fig_tradeoff.pdf'); plt.close()
print('ok')
