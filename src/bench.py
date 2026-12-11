"""Multi-series NAB benchmark: fading-reference operator (FRO) vs tuned baselines, 2-fold cross-series tuning."""
import sys, json, itertools, numpy as np, warnings
sys.path.insert(0, '.'); import fro, nab_load
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import IsolationForest
warnings.filterwarnings('ignore')
GAMMAS = [0.5, 0.7, 0.9]; WS = [6, 12, 24, 48, 96]
LAMS = [0.003, 0.01, 0.03, 0.1, 0.3]           # interior values (per sample)
ALPHAS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]

def prep(s):
    q = s['q']; N = len(q); ncal = int(0.15 * N)
    calmask = np.zeros(N, bool); calmask[:ncal] = True; calmask &= ~s['lab']
    mu, sd = q[calmask].mean(), q[calmask].std() + 1e-12
    return (q - mu) / sd, ncal, calmask

def score_from(y, calmask, warm):
    cm = calmask.copy(); cm[:warm] = False
    v = y[cm]; v = v[np.isfinite(v)]
    mu, sd = v.mean(), v.std() + 1e-12
    sc = np.abs((y - mu) / sd); sc[~np.isfinite(sc)] = 0.0
    return sc, np.percentile(sc[cm], 99.5)

def metrics(sc, thr, s, ncal):
    lab = s['lab']; ev = np.arange(len(lab)) >= ncal
    y, x = lab[ev], sc[ev]
    auc = roc_auc_score(y, x) if 0 < y.sum() < len(y) else np.nan
    ap = average_precision_score(y, x) if y.sum() > 0 else np.nan
    fpr = float(np.mean(x[~y] > thr))
    det = []
    for a, b in s['wins']:
        if b < ncal: continue
        det.append(bool(np.any(sc[max(a, ncal):b + 1] > thr)))
    thr1 = np.percentile(x[~y], 99.0); det1 = []
    for a, b in s['wins']:
        if b < ncal: continue
        det1.append(bool(np.any(sc[max(a, ncal):b + 1] > thr1)))
    return dict(auc=auc, ap=ap, fpr=fpr, nev=len(det), ndet=int(np.sum(det)), ndet1=int(np.sum(det1)))

def plugin_g(q, gamma, n, calmask, ncal, H=10):
    b = fro.gl_weights(gamma, n); G0, bn = b.sum(), b[n]
    d = np.diff(q[:ncal]); s2 = (1.4826 * np.median(np.abs(d - np.median(d)))) ** 2 / 2 + 1e-6
    m, _ = fro.rolling_mean_std(q, n)                    # local level over [t-n, t-1]
    mu = 0.0                                             # q already standardised on calibration
    a = 1 - 0.5 ** (1 / (H * n))
    V = np.zeros(len(q)); v = np.nanmean((m[n:ncal] - mu) ** 2) if ncal > n + 5 else 0.0
    for t in range(len(q)):
        if t >= n and np.isfinite(m[t]): v = (1 - a) * v + a * (m[t] - mu) ** 2
        V[t] = v
    r = V / (V + s2)
    return bn + r * (G0 - bn), r

def method_configs():
    C = {}
    C['FRO-sliding (interior lam)'] = [('fro', g, n, l) for g in GAMMAS for n in WS for l in LAMS]
    C['FRO-sliding, lam=0 (anchored)'] = [('fro', g, n, 0.0) for g in GAMMAS for n in WS]
    C['FRO-sliding, lam=inf (RL)'] = [('fro', g, n, np.inf) for g in GAMMAS for n in WS]
    C['FRO-sliding, plug-in lam(t)'] = [('plug', g, n) for g in GAMMAS for n in WS]
    C['FRO-block (original)'] = [('block', g, n, l) for g in GAMMAS for n in WS for l in [0.0] + LAMS]
    C['FRO-block + position norm.'] = [('blockpos', g, n, l) for g in GAMMAS for n in WS for l in [0.0] + LAMS]
    C['FRO-block, 4 overlapping grids'] = [('blockov', g, n, l) for g in GAMMAS for n in WS for l in [0.0] + LAMS]
    C['Tempered fractional integral'] = [('temp', g, n, l) for g in GAMMAS for n in WS for l in [0.0] + LAMS]
    C['EWMA'] = [('ewma', a) for a in ALPHAS]
    C['EWMA residual'] = [('ewmares', a) for a in ALPHAS]
    C['Rolling z-score'] = [('rollz', n) for n in WS]
    C['CUSUM'] = [('cusum', k, a) for k in [0.25, 0.5, 1.0, 2.0] for a in [0.02, 0.1]]
    C['Isolation forest'] = [('iforest', w) for w in [8, 16, 32]]
    C['Raw z-score'] = [('raw',)]
    return C

def run_config(cfg, s, cache):
    q, ncal, calmask = cache['prep']
    kind = cfg[0]
    if kind == 'fro':
        _, g, n, l = cfg; y = fro.fro_sliding(q, g, n, l); return score_from(y, calmask, n)
    if kind == 'plug':
        _, g, n = cfg; gs, _ = plugin_g(q, g, n, calmask, ncal); y = fro.fro_sliding_gseq(q, g, n, gs); return score_from(y, calmask, n)
    if kind in ('block', 'blockpos', 'blockov'):
        _, g, n, l = cfg
        if kind == 'blockov':
            ys = [fro.fro_block(q, g, n, l, offset=o) for o in [0, n // 4, n // 2, 3 * n // 4]]
            return score_from(np.mean(ys, 0), calmask, n)
        y = fro.fro_block(q, g, n, l)
        if kind == 'block': return score_from(y, calmask, 0)
        pos = fro.block_position(len(q), n); z = np.zeros_like(y)
        for j in range(n):
            m = pos == j; cm = m & calmask
            mu, sd = (y[cm].mean(), y[cm].std() + 1e-9) if cm.sum() > 2 else (0.0, 1.0)
            z[m] = (y[m] - mu) / sd
        cm = calmask; thr = np.percentile(np.abs(z[cm]), 99.5); return np.abs(z), thr
    if kind == 'temp':
        _, g, n, l = cfg; return score_from(fro.tempered(q, g, n, l), calmask, n)
    if kind == 'ewma':
        return score_from(fro.ewma(q, cfg[1]), calmask, 0)
    if kind == 'ewmares':
        e = fro.ewma(q, cfg[1]); r = np.empty_like(q); r[0] = 0; r[1:] = q[1:] - e[:-1]; return score_from(r, calmask, 1)
    if kind == 'rollz':
        n = cfg[1]; m, sd = fro.rolling_mean_std(q, n); return score_from((q - m) / sd, calmask, n)
    if kind == 'cusum':
        _, k, a = cfg; e = fro.ewma(q, a); r = np.zeros_like(q); r[1:] = q[1:] - e[:-1]
        cm = calmask.copy(); cm[0] = False; r = (r - r[cm].mean()) / (r[cm].std() + 1e-12)
        sp = np.zeros_like(r); sn = np.zeros_like(r)
        for t in range(1, len(r)):
            sp[t] = max(0, sp[t - 1] + r[t] - k); sn[t] = max(0, sn[t - 1] - r[t] - k)
        sc = np.maximum(sp, sn); return sc, np.percentile(sc[calmask], 99.5)
    if kind == 'iforest':
        w = cfg[1]; X = np.lib.stride_tricks.sliding_window_view(q, w); idx = np.arange(w - 1, len(q))
        tr = calmask[idx]
        clf = IsolationForest(n_estimators=100, random_state=0).fit(X[tr])
        sc = np.zeros(len(q)); sc[idx] = -clf.score_samples(X); sc[:w - 1] = sc[w - 1]
        return sc, np.percentile(sc[calmask], 99.5)
    if kind == 'raw':
        return score_from(q.copy(), calmask, 0)

def main():
    S = [s for s in nab_load.load_all() if len(s['wins']) > 0]
    C = method_configs()
    table = {}   # (method, cfg_idx, series) -> metrics
    for si, s in enumerate(S):
        cache = {'prep': prep(s)}; ncal = cache['prep'][1]
        for mname, cfgs in C.items():
            for ci, cfg in enumerate(cfgs):
                sc, thr = run_config(cfg, s, cache)
                table[(mname, ci, si)] = metrics(sc, thr, s, ncal)
        print(si, s['name'], flush=True)
    # 2-fold cross-series tuning, stratified by category
    folds = np.zeros(len(S), int); cnt = {}
    for i, s in enumerate(S): cnt[s['cat']] = cnt.get(s['cat'], -1) + 1; folds[i] = cnt[s['cat']] % 2
    res = {}
    for mname, cfgs in C.items():
        per = [None] * len(S); chosen = {}
        for f in [0, 1]:
            tune = [i for i in range(len(S)) if folds[i] != f]
            mean_auc = [np.nanmean([table[(mname, ci, i)]['auc'] for i in tune]) for ci in range(len(cfgs))]
            cb = int(np.nanargmax(mean_auc)); chosen[f] = [str(x) for x in cfgs[cb]]
            for i in range(len(S)):
                if folds[i] == f: per[i] = table[(mname, cb, i)]
        res[mname] = dict(per=per, chosen=chosen)
    out = dict(series=[s['name'] for s in S], cats=[s['cat'] for s in S], folds=folds.tolist(),
               res={m: dict(chosen=r['chosen'], per=[{k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in p.items()} for p in r['per']]) for m, r in res.items()})
    # also store full grid AUC for FRO sliding to plot lambda curves
    grid = {m: {str(ci): [table[(m, ci, i)]['auc'] for i in range(len(S))] for ci in range(len(C[m]))} for m in ['FRO-sliding (interior lam)', 'FRO-sliding, lam=0 (anchored)', 'FRO-sliding, lam=inf (RL)', 'FRO-block (original)']}
    out['grid'] = grid; out['cfgs'] = {m: [[str(x) for x in c] for c in C[m]] for m in grid}
    json.dump(out, open('../out/bench.json', 'w'), default=float)
if __name__ == "__main__":
    main()
