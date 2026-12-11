import sys, json, numpy as np
sys.path.insert(0, '.')
from style import *
import fro, nab_load
OUT = '../figures/'
# ---- anchoring study (values computed in figures.py -> anchoring.json) + trace
A = json.load(open('../out/anchoring.json')); Lg = A['Lg']
from bench import prep, score_from
S = [s for s in nab_load.load_all() if len(s['wins']) > 0]
mt = [s for s in S if 'machine_temperature' in s['name']][0]; q, ncal, calmask = prep(mt); L = 288
yb, _ = score_from(fro.fro_block(q, 0.7, L, 0.01), calmask, 0); ys, _ = score_from(fro.fro_sliding(q, 0.7, L, 0.01), calmask, L)
fig = plt.figure(figsize=(7.0, 4.6)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.45)
a0 = fig.add_subplot(gs[0, :]); r = slice(3000, 9000); t = np.arange(len(q))[r]
a0.fill_between(t, 0, 9.5, where=mt['lab'][r], color=SHADE, lw=0, label='labelled anomaly window')
a0.plot(t, yb[r], color=OCHRE, lw=0.8, label='block anchoring ($L=288$)'); a0.plot(t, ys[r], color=NAVY, lw=0.8, label='sliding anchor ($n=288$)')
a0.set_ylim(0, 9.5); a0.set_xlabel('sample index (5-min steps)'); a0.set_ylabel('$|z|$ score'); a0.legend(ncol=3, loc='upper right', fontsize=6.8); tag(a0, 'a', -0.07)
a1 = fig.add_subplot(gs[1, 0]); a2 = fig.add_subplot(gs[1, 1])
mk = {'block': ('o', OCHRE, 'block anchoring'), 'block+pos': ('s', SLATE, 'block + position normalisation'), 'overlap4': ('^', TEAL, 'four overlapping block grids'), 'sliding': ('D', NAVY, 'sliding anchor')}
from matplotlib.ticker import NullLocator
for k, (m_, c_, lb) in mk.items():
    a1.plot(Lg, A['art'][k], marker=m_, color=c_, ms=3.5, label=lb); a2.plot(Lg, A['aucs'][k], marker=m_, color=c_, ms=3.5, label=lb)
for a_ in (a1, a2): a_.set_xscale('log'); a_.xaxis.set_minor_locator(NullLocator()); a_.set_xticks(Lg); a_.set_xticklabels(Lg); a_.set_xlabel('block length or window $L$ (samples)')
a1.set_ylabel('artefact index $\\eta^2$'); a2.set_ylabel('mean AUC-ROC (31 series)'); tag(a1, 'b', -0.27); tag(a2, 'c', -0.27)
h, l = a1.get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=4, fontsize=6.8, bbox_to_anchor=(0.5, -0.04))
plt.savefig(OUT + 'fig13_anchoring.pdf'); plt.close()
# ---- benchmark
B = json.load(open('../out/bench.json')); R = B['res']
order = ['CUSUM', 'Isolation forest', 'FRO-sliding, lam=0 (anchored)', 'FRO-sliding (interior lam)', 'FRO-sliding, plug-in lam(t)', 'FRO-block (original)',
         'EWMA residual', 'Tempered fractional integral', 'FRO-sliding, lam=inf (RL)', 'EWMA', 'Raw z-score', 'Rolling z-score']
lbl = {'FRO-sliding, lam=0 (anchored)': 'operator, sliding, $\\lambda=0$', 'FRO-sliding (interior lam)': 'operator, sliding, tuned $\\lambda$',
       'FRO-sliding, plug-in lam(t)': 'operator, sliding, plug-in $\\lambda(t)$', 'FRO-block (original)': 'operator, block (original)',
       'FRO-sliding, lam=inf (RL)': 'operator, sliding, $\\lambda\\to\\infty$', 'Tempered fractional integral': 'tempered fractional integral',
       'Raw z-score': 'raw $z$-score', 'Rolling z-score': 'rolling $z$-score', 'EWMA residual': 'EWMA residual', 'Isolation forest': 'isolation forest'}
Af = lambda m: np.array([p['auc'] if p['auc'] is not None else np.nan for p in R[m]['per']], float)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw=dict(width_ratios=[1.25, 1]))
data = [Af(m)[np.isfinite(Af(m))] for m in order]; isf = ['FRO' in m for m in order]
bp = ax[0].boxplot(data, vert=False, widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=1.0),
                   whiskerprops=dict(color=INK2, lw=0.8), capprops=dict(color=INK2, lw=0.8))
for p_, f in zip(bp['boxes'], isf): p_.set_facecolor(STEEL if f else '#e3e3e3'); p_.set_edgecolor(INK2); p_.set_linewidth(0.7)
rng = np.random.default_rng(0)
for i, d_ in enumerate(data): ax[0].scatter(d_, i + 1 + rng.uniform(-0.17, 0.17, len(d_)), s=2.5, color=INK2, alpha=0.6, lw=0)
ax[0].scatter([np.mean(d_) for d_ in data], np.arange(1, len(data) + 1), marker='D', s=12, color=NAVY, zorder=5, label='mean')
ax[0].set_yticks(range(1, len(order) + 1)); ax[0].set_yticklabels([lbl.get(m, m) for m in order]); ax[0].invert_yaxis()
ax[0].axvline(0.5, color=INK2, ls=':', lw=0.8); ax[0].set_xlabel('out-of-fold AUC-ROC per series'); ax[0].legend(loc='lower right'); tag(ax[0], 'a', -0.6)
ref = Af('FRO-sliding, lam=0 (anchored)'); comp = [m for m in order if m != 'FRO-sliding, lam=0 (anchored)']
dif = [ref - Af(m) for m in comp]; mean = [np.nanmean(d_) for d_ in dif]; se = [np.nanstd(d_) / np.sqrt(np.isfinite(d_).sum()) for d_ in dif]
yy = np.arange(len(comp))
ax[1].errorbar(mean, yy, xerr=1.96 * np.array(se), fmt='o', color=NAVY, ms=3.5, capsize=2, lw=1.0)
ax[1].axvline(0, color=INK2, lw=0.8); ax[1].set_yticks(yy); ax[1].set_yticklabels([lbl.get(m, m) for m in comp]); ax[1].invert_yaxis()
ax[1].set_xlabel('AUC difference to operator ($\\lambda=0$)'); tag(ax[1], 'b', -0.75)
plt.tight_layout(); plt.savefig(OUT + 'fig15_benchmark.pdf'); plt.close()
print('ok')
