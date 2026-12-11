import json, numpy as np
from scipy.stats import wilcoxon
d = json.load(open('../out/bench.json')); R = d['res']
def arr(m,k): return np.array([p[k] if p[k] is not None else np.nan for p in R[m]['per']], float)
names = {'FRO-sliding, lam=0 (anchored)': 'FRO, sliding anchor, $\\lambda=0$',
 'FRO-sliding (interior lam)': 'FRO, sliding anchor, tuned $\\lambda\\in(0,\\infty)$',
 'FRO-sliding, plug-in lam(t)': 'FRO, sliding anchor, plug-in $\\lambda(t)$',
 'FRO-sliding, lam=inf (RL)': 'FRO, sliding anchor, $\\lambda\\to\\infty$ (RL)',
 'FRO-block (original)': 'FRO, block anchor (original)',
 'FRO-block + position norm.': 'FRO, block anchor + position normalisation',
 'FRO-block, 4 overlapping grids': 'FRO, block anchor, 4 overlapping grids',
 'Tempered fractional integral': 'Tempered fractional integral',
 'EWMA': 'EWMA chart', 'EWMA residual': 'EWMA residual', 'Rolling z-score': 'Rolling $z$-score',
 'CUSUM': 'CUSUM', 'Isolation forest': 'Isolation forest', 'Raw z-score': 'Raw $z$-score'}
ref = 'FRO-sliding, lam=0 (anchored)'
rows = []
for m in R:
    a = arr(m,'auc')
    p = np.nan
    if m != ref:
        x, y = arr(ref,'auc'), a; ok = np.isfinite(x)&np.isfinite(y); p = wilcoxon(x[ok], y[ok]).pvalue
    rows.append([m, np.nanmean(a), np.nanmedian(a), np.nanmean(arr(m,'ap')), int(np.nansum(arr(m,'ndet1'))), int(np.nansum(arr(m,'ndet'))), np.mean(arr(m,'fpr')), p])
idx = [i for i,r in enumerate(rows) if np.isfinite(r[7])]; order = sorted(idx, key=lambda i: rows[i][7]); k=len(order); run=0
for j,i in enumerate(order): run = max(run, min(1,(k-j)*rows[i][7])); rows[i].append(run)
for r in rows:
    if len(r) == 8: r.append(np.nan)
rows.sort(key=lambda r: -r[1])
nev = int(np.nansum(arr(ref,'nev')))
L = []
for r in rows:
    ps = '--' if not np.isfinite(r[8]) else (f'{r[8]:.3f}' if r[8] >= 0.001 else '$<$0.001')
    nm = names[r[0]]; 
    if r[0] == ref: nm = '\\textbf{' + nm + '}'
    L.append(f"{nm} & {r[1]:.3f} & {r[2]:.3f} & {r[3]:.3f} & {r[4]}/{nev} & {r[5]}/{nev} & {r[6]:.3f} & {ps} \\\\")
open('../out/tab_bench.tex','w').write('\n'.join(L)+'\n')
print('\n'.join(L))
# SI: chosen hyperparameters
H=[]
for m in R:
    c = R[m]['chosen']; H.append(f"{names[m]} & {', '.join(c['0'][1:]) or '--'} & {', '.join(c['1'][1:]) or '--'} \\\\")
open('../out/tab_hyper.tex','w').write('\n'.join(H).replace('inf','$\\infty$')+'\n')
# SI per-series
S = d['series']; ms = ['FRO-sliding, lam=0 (anchored)','FRO-sliding (interior lam)','FRO-sliding, lam=inf (RL)','EWMA','CUSUM','Isolation forest']
P=[]
for i,s in enumerate(S):
    vals = [R[m]['per'][i]['auc'] for m in ms]
    P.append(s.split('/')[0].replace('real','')+' & \\texttt{'+s.split('/')[1].replace('.csv','').replace('_','\\_')+'} & '+' & '.join(f'{v:.3f}' if v is not None else '--' for v in vals)+' \\\\')
open('../out/tab_perseries.tex','w').write('\n'.join(P)+'\n')
cats=np.array(d['cats']); C=[]
for c in ['realKnownCause','realAWSCloudwatch','realTraffic','realAdExchange','realTweets']:
    C.append(c.replace('real','')+f' ({(cats==c).sum()}) & '+' & '.join(f'{np.nanmean(arr(m,"auc")[cats==c]):.3f}' for m in ms)+' \\\\')
open('../out/tab_cat.tex','w').write('\n'.join(C)+'\n'); print('\n'.join(C)); print(nev)
