import json, numpy as np, pandas as pd, os
ROOT = '../NAB'
CATS = ['realKnownCause', 'realAWSCloudwatch', 'realTraffic', 'realAdExchange', 'realTweets']
def load_all():
    win = json.load(open(f'{ROOT}/labels/combined_windows.json'))
    out = []
    for c in CATS:
        for f in sorted(os.listdir(f'{ROOT}/data/{c}')):
            key = f'{c}/{f}'
            df = pd.read_csv(f'{ROOT}/data/{key}', parse_dates=['timestamp'])
            ts = df.timestamp.values; v = df.value.values.astype(float)
            lab = np.zeros(len(v), bool); wins = []
            for s, e in win[key]:
                s = np.datetime64(pd.Timestamp(s)); e = np.datetime64(pd.Timestamp(e))
                m = (ts >= s) & (ts <= e); lab |= m
                idx = np.where(m)[0]
                if len(idx): wins.append((idx[0], idx[-1]))
            dt = np.median(np.diff(ts).astype('timedelta64[s]').astype(float))
            out.append(dict(name=key, cat=c, q=v, lab=lab, wins=wins, dt=dt, ts=ts))
    return out
if __name__ == '__main__':
    S = load_all()
    print(len(S), sum(len(s['wins']) for s in S))
    for s in S:
        N = len(s['q']); first = s['wins'][0][0] if s['wins'] else N
        print(f"{s['name'][:60]:60s} N={N:6d} dt={s['dt']/60:6.1f}min wins={len(s['wins'])} first={first/N:.2f} labfrac={s['lab'].mean():.2f}")
