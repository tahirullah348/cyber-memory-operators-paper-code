"""Anchoring-scheme study (Section 4.9, Fig. 13): block, block + position normalisation,
four overlapping block grids and sliding anchor; writes ../out/anchoring.json."""
import sys, json, numpy as np
sys.path.insert(0, '.')
import fro, nab_load
from bench import prep, score_from
from sklearn.metrics import roc_auc_score
S = [s for s in nab_load.load_all() if len(s['wins']) > 0]
longS = [s for s in S if len(s['q']) >= 4000]
Lg = [24, 48, 96, 144, 288]; keys = ['block', 'block+pos', 'overlap4', 'sliding']
art = {k: [] for k in keys}; aucs = {k: [] for k in keys}
for L in Lg:
    ai = {k: [] for k in keys}; au = {k: [] for k in keys}
    for s in longS:
        q, ncal, calmask = prep(s); N = len(q); pos = fro.block_position(N, L); outs = {}
        outs['block'] = score_from(fro.fro_block(q, 0.7, L, 0.01), calmask, 0)[0]
        yb = fro.fro_block(q, 0.7, L, 0.01); z = np.zeros(N)
        for j in range(L):
            m = pos == j; c_ = m & calmask
            mu, sd = (yb[c_].mean(), yb[c_].std() + 1e-9) if c_.sum() > 2 else (0, 1); z[m] = (yb[m] - mu) / sd
        outs['block+pos'] = np.abs(z)
        outs['overlap4'] = score_from(np.mean([fro.fro_block(q, 0.7, L, 0.01, offset=o) for o in [0, L // 4, L // 2, 3 * L // 4]], 0), calmask, L)[0]
        outs['sliding'] = score_from(fro.fro_sliding(q, 0.7, L, 0.01), calmask, L)[0]
        norm = ~s['lab']; norm[:L] = False
        for k, sc in outs.items():
            v = sc[norm]; p = pos[norm]; mp = np.bincount(p, v, L) / np.maximum(np.bincount(p, None, L), 1)
            ai[k].append(np.var(mp[p]) / (np.var(v) + 1e-12))
            ev = np.arange(N) >= ncal; au[k].append(roc_auc_score(s['lab'][ev], sc[ev]))
    for k in keys: art[k].append(float(np.mean(ai[k]))); aucs[k].append(float(np.mean(au[k])))
json.dump(dict(Lg=Lg, art=art, aucs=aucs, nlong=len(longS)), open('../out/anchoring.json', 'w'))
print('artefact index', art); print('mean AUC', aucs)
