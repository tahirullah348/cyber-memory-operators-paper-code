import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'.'); import fro
from sklearn.metrics import roc_auc_score
ROOT='../NAB'; key='realKnownCause/machine_temperature_system_failure.csv'
df=pd.read_csv(f'{ROOT}/data/{key}',parse_dates=['timestamp']); q=df.value.values.astype(float); ts=df.timestamp.values
win=json.load(open(f'{ROOT}/labels/combined_windows.json'))[key]; labp=json.load(open(f'{ROOT}/labels/combined_labels.json'))[key]
lab=np.zeros(len(q),bool); W=[]
for s,e in win:
    m=(ts>=np.datetime64(pd.Timestamp(s)))&(ts<=np.datetime64(pd.Timestamp(e))); lab|=m; i=np.where(m)[0]; W.append((i[0],i[-1]))
print('windows',W,'points',[int(np.argmin(np.abs(ts-np.datetime64(pd.Timestamp(p))))) for p in labp])
ncal=W[0][0]-50; print('ncal',ncal)
def run(y,ncal):
    mu,sd=y[:ncal].mean(),y[:ncal].std(); sc=np.abs((y-mu)/sd); thr=np.percentile(sc[:ncal],99.5)
    ev=np.arange(len(q))>=ncal; auc=roc_auc_score(lab[ev],sc[ev]); fpr=np.mean(sc[ev][~lab[ev]]>thr)
    det=[];ttd=[]
    for a,b in W:
        hit=np.where(sc[a:b+1]>thr)[0]; det.append(len(hit)>0); 
        if len(hit): ttd.append(hit[0])
    return auc,sum(det),fpr,np.mean(ttd) if ttd else np.nan,thr
L=288
for lam in [0,0.001,0.005,0.02,0.1,np.inf]:
    y=fro.fro_block(q,0.7,L,lam) if np.isfinite(lam) else None
    if not np.isfinite(lam):
        # classical: GL on raw state, block restart
        y=fro.fro_block(q,0.7,L,np.inf); 
    print(lam, ['%.4f'%v if isinstance(v,float) else v for v in run(y,ncal)])
# classical without restart alternative
for a in [0.005,0.01,0.02,0.05,0.1,0.2]:
    print('ewma',a,['%.4f'%v if isinstance(v,float) else v for v in run(fro.ewma(q,a),ncal)])
print('--- classical, no anchor term at all')
def block_raw(q,g,L):
    b=fro.gl_weights(g,L); y=np.empty(len(q))
    for s in range(0,len(q),L):
        seg=q[s:s+L]; y[s:s+len(seg)]=np.convolve(seg,b[:len(seg)])[:len(seg)]
    return y
print(['%.4f'%v if isinstance(v,float) else v for v in run(block_raw(q,0.7,L),ncal)])
print('--- ewma one-sided (score=z)')
def run1(y,ncal,sign=1):
    mu,sd=y[:ncal].mean(),y[:ncal].std(); sc=sign*(y-mu)/sd; thr=np.percentile(sc[:ncal],99.5)
    ev=np.arange(len(q))>=ncal; auc=roc_auc_score(lab[ev],sc[ev]); fpr=np.mean(sc[ev][~lab[ev]]>thr)
    det=[np.any(sc[a:b+1]>thr) for a,b in W]; return auc,sum(det),fpr
for a in [0.005,0.01,0.02,0.05,0.1,0.2]:
    print('ewma',a,run1(fro.ewma(q,a),ncal),run1(fro.ewma(q,a),ncal,-1))
