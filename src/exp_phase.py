"""Synthetic drift x persistence phase diagram, corrected protocol: interior lam AND better extreme both chosen on the
selection half; held-out paired comparison; Bonferroni. Sliding vs block anchoring; plug-in lam(t) without selection."""
import sys, json, numpy as np
sys.path.insert(0, '.'); import fro
from bench import plugin_g
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(11)
gamma, n = 0.7, 500; N, ncal = 6500, 1500; A = 4.0
Ds = [0, 1, 2, 5, 10, 20]; Ps = [5, 20, 50, 150, 400]
lams = [0.0, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, np.inf]; ntr = 160
out = {}
for scheme in ['sliding', 'block']:
    for D in Ds:
        for P in Ps:
            auc = np.zeros((ntr, len(lams))); aucp = np.zeros(ntr)
            for tr in range(ntr):
                step = D / np.sqrt(n) if D > 0 else 0.0
                base = np.cumsum(rng.normal(size=N) * step)
                q = base + rng.normal(size=N); lab = np.zeros(N, bool)
                s0 = ncal + (N - ncal) // 2 - P // 2; q[s0:s0 + P] += A; lab[s0:s0 + P] = True
                calmask = np.zeros(N, bool); calmask[:ncal] = True
                for j, l in enumerate(lams):
                    y = fro.fro_sliding(q, gamma, n, l) if scheme == 'sliding' else fro.fro_block(q, gamma, n, l)
                    w = n if scheme == 'sliding' else 0
                    v = y[w:ncal]; sc = np.abs((y - v.mean()) / (v.std() + 1e-12)); sc[~np.isfinite(sc)] = 0
                    auc[tr, j] = roc_auc_score(lab[ncal:], sc[ncal:])
                if scheme == 'sliding':
                    gs, _ = plugin_g((q - q[:ncal].mean()) / q[:ncal].std(), gamma, n, calmask, ncal)
                    y = fro.fro_sliding_gseq(q, gamma, n, gs); v = y[n:ncal]
                    sc = np.abs((y - v.mean()) / (v.std() + 1e-12)); sc[~np.isfinite(sc)] = 0
                    aucp[tr] = roc_auc_score(lab[ncal:], sc[ncal:])
            sel, ev = np.arange(0, ntr, 2), np.arange(1, ntr, 2)
            ji = 1 + int(np.argmax(auc[sel, 1:-1].mean(0)))
            je = 0 if auc[sel, 0].mean() >= auc[sel, -1].mean() else len(lams) - 1
            dlt = auc[ev, ji] - auc[ev, je]; z = dlt.mean() / (dlt.std(ddof=1) / np.sqrt(len(ev)) + 1e-12)
            dp = aucp[ev] - auc[ev, je]; zp = dp.mean() / (dp.std(ddof=1) / np.sqrt(len(ev)) + 1e-12)
            out[f'{scheme}|{D}|{P}'] = dict(lam_int=lams[ji], ext='anchored' if je == 0 else 'classical', gain=float(dlt.mean()),
                se=float(dlt.std(ddof=1) / np.sqrt(len(ev))), z=float(z), auc_ext=float(auc[ev, je].mean()), auc_int=float(auc[ev, ji].mean()),
                auc_curve=auc[ev].mean(0).tolist(), plug_gain=float(dp.mean()) if scheme == 'sliding' else None,
                plug_z=float(zp) if scheme == 'sliding' else None, auc_plug=float(aucp[ev].mean()) if scheme == 'sliding' else None)
            o = out[f'{scheme}|{D}|{P}']
            print(scheme, D, P, f"int lam={o['lam_int']} gain={o['gain']:+.3f} z={o['z']:+.2f} ext={o['ext']} AUCext={o['auc_ext']:.3f}",
                  f"plug {o['plug_gain']:+.3f} z={o['plug_z']:+.2f}" if scheme == 'sliding' else '', flush=True)
json.dump(dict(Ds=Ds, Ps=Ps, lams=[1e9 if np.isinf(l) else l for l in lams], out=out), open('../out/phase500.json', 'w'))
