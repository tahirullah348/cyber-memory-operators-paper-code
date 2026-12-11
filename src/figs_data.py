import sys, json, numpy as np, pandas as pd
sys.path.insert(0, '.')
from style import *
import fro, nab_load
from sklearn.metrics import roc_auc_score, roc_curve
OUT = '../figures/'
ROOT = '../NAB'; key = 'realKnownCause/machine_temperature_system_failure.csv'
df = pd.read_csv(f'{ROOT}/data/{key}', parse_dates=['timestamp']); q = df.value.values.astype(float); ts = df.timestamp.values
win = json.load(open(f'{ROOT}/labels/combined_windows.json'))[key]; lab = np.zeros(len(q), bool); W = []
for s, e in win:
    m = (ts >= np.datetime64(pd.Timestamp(s))) & (ts <= np.datetime64(pd.Timestamp(e))); lab |= m; i = np.where(m)[0]; W.append((i[0], i[-1]))
ncal = W[0][0] - 50; L = 288
def block_raw(q, g, L):
    b = fro.gl_weights(g, L); y = np.empty(len(q))
    for s in range(0, len(q), L):
        seg = q[s:s + L]; y[s:s + len(seg)] = np.convolve(seg, b[:len(seg)])[:len(seg)]
    return y
def score(y):
    mu, sd = y[:ncal].mean(), y[:ncal].std(); sc = np.abs((y - mu) / sd); return sc, np.percentile(sc[:ncal], 99.5)
lams = [0, 0.001, 0.005, 0.02, 0.1]
S = {l: score(fro.fro_block(q, 0.7, L, l)) for l in lams}; S['cl'] = score(block_raw(q, 0.7, L))
ev = np.arange(len(q)) >= ncal
res = {}
for k, (sc, thr) in S.items():
    det = [np.any(sc[a:b + 1] > thr) for a, b in W]
    res[k] = dict(auc=roc_auc_score(lab[ev], sc[ev]), rec=np.mean(det))
print(res)
# --- cold start on NAB
s0 = 1008; qc = q.copy(); qc[s0] += 30.0; u = np.arange(L)
fig, ax = plt.subplots(figsize=(5.6, 3.0))
ax.plot(u, q[s0:s0 + L], color=GRAY, lw=1.0, label='raw state $q(w)$')
for lam, c in [(0.0, BRICK), (0.002, SEQ[2]), (0.01, SEQ[3]), (0.05, NAVY)]:
    ax.plot(u, qc[s0:s0 + L] - np.exp(-lam * u) * qc[s0], color=c, lw=1.2, label=f'$\\lambda={lam:g}$, corrupted anchor')
ax.plot(u, q[s0:s0 + L] - q[s0], color=BRICK, lw=0.9, ls=':', label='$\\lambda=0$, clean anchor')
ax.axhline(0, color=INK2, lw=0.6); ax.set_xlabel('time since anchor $w-a$ (samples of 5 min)'); ax.set_ylabel('$\\Delta^{\\psi,\\lambda}q(w)$')
ax.legend(fontsize=6.8, loc='center left', bbox_to_anchor=(1.01, 0.5)); plt.savefig(OUT + 'fig10_nab_coldstart.pdf'); plt.close()
# --- score traces
fig, axs = plt.subplots(3, 1, figsize=(7.0, 4.2), sharex=True)
for ax, (k, c, lb) in zip(axs, [(0, BRICK, '$\\lambda=0$ (reference-anchored)'), (0.005, BLUE, '$\\lambda=0.005$'), ('cl', INK2, 'classical ($\\lambda\\to\\infty$)')]):
    sc, thr = S[k]; ax.plot(np.arange(len(q)), sc, color=c, lw=0.55)
    for a, b in W: ax.axvspan(a, b, color=SHADE, lw=0)
    ax.axhline(thr, color=OCHRE, lw=0.8, ls='--'); ax.set_ylabel('$s_\\lambda(t)$'); ax.text(0.995, 0.92, lb, transform=ax.transAxes, ha='right', va='top', fontsize=7.3)
    ax.set_ylim(0, 6.5)
axs[-1].set_xlabel('sample index (5-min steps)'); plt.tight_layout(h_pad=0.4); plt.savefig(OUT + 'fig11_nab_scores.pdf'); plt.close()
# --- ROC and AUC/recall vs lambda
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
for i, k in enumerate(lams + ['cl']):
    sc, _ = S[k]; f, tp, _ = roc_curve(lab[ev], sc[ev])
    ax[0].plot(f, tp, color=(INK if k == 'cl' else (BRICK if k == 0 else SEQ[i + 1])), ls='--' if k == 'cl' else '-', lw=1.1, label=('classical' if k == 'cl' else f'$\\lambda={k:g}$'))
ax[0].plot([0, 1], [0, 1], color=GRAY, lw=0.7, ls=':'); ax[0].set_xlabel('false-positive rate'); ax[0].set_ylabel('true-positive rate'); ax[0].legend(fontsize=6.3); tag(ax[0], 'a', -0.2)
xs = [1e-4] + lams[1:]; 
ax[1].semilogx(xs, [res[k]['auc'] for k in lams], 'o-', color=NAVY, ms=3.5); ax[1].axhline(res['cl']['auc'], color=INK, ls='--', lw=1, label='classical limit')
ax[2].semilogx(xs, [res[k]['rec'] for k in lams], 's-', color=TEAL, ms=3.5); ax[2].axhline(res['cl']['rec'], color=INK, ls='--', lw=1, label='classical limit')
for a, yl, t_ in [(ax[1], 'AUC-ROC', 'b'), (ax[2], 'event-wise recall', 'c')]:
    a.set_xticks(xs); a.set_xticklabels(['0', '$10^{-3}$', '', '0.02', '0.1']); a.set_xlabel('$\\lambda$'); a.set_ylabel(yl); a.legend(fontsize=6.5, loc='lower left'); tag(a, t_, -0.25)
ax[2].set_ylim(0, 1.08)
plt.tight_layout(); plt.savefig(OUT + 'fig12_nab_roc_lambda.pdf'); plt.close()
# --- CATS (values of Table 3)
cl_ = [0, 0.01, 0.05, 0.2, 1.0]; auc = [0.5314, 0.4718, 0.4657, 0.4642, 0.4639]; rec = [3 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9]
fig, ax = plt.subplots(1, 2, figsize=(6.0, 2.4)); xs = [1e-3] + cl_[1:]
ax[0].semilogx(xs, auc, 'o-', color=NAVY, ms=3.5); ax[0].axhline(0.4638, color=INK, ls='--', lw=1, label='classical limit')
ax[1].semilogx(xs, rec, 's-', color=TEAL, ms=3.5); ax[1].axhline(1 / 9, color=INK, ls='--', lw=1, label='classical limit')
for a, yl, t_ in [(ax[0], 'AUC-ROC', 'a'), (ax[1], 'event-wise recall', 'b')]:
    a.set_xticks(xs); a.set_xticklabels(['0', '0.01', '0.05', '0.2', '1']); a.set_xlabel('$\\lambda$'); a.set_ylabel(yl); a.legend(fontsize=6.8); tag(a, t_, -0.22)
plt.tight_layout(); plt.savefig(OUT + 'fig09_cats_lambda.pdf'); plt.close()
json.dump({str(k): v for k, v in res.items()}, open('../out/nab_orig.json', 'w'))
