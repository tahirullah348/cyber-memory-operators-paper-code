import sys, json, numpy as np
sys.path.insert(0, '.')
from style import *
P = json.load(open('../out/phase500.json')); o = P['out']; Ds, Ps = P['Ds'], P['Ps']
cols = [INK2, SEQ[1], SEQ[2], SEQ[3], SEQ[4], SEQ[5]]; mk = ['o', 's', '^', 'D', 'v', 'P']
fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.7), sharey=True)
for k, (sch, gk, zk, sek) in enumerate([('block', 'gain', 'z', 'se'), ('sliding', 'gain', 'z', 'se'), ('sliding', 'plug_gain', 'plug_z', None)]):
    for i, D in enumerate(Ds):
        g = np.array([o[f'{sch}|{D}|{p}'][gk] for p in Ps]); z = np.array([o[f'{sch}|{D}|{p}'][zk] for p in Ps])
        se = np.abs(g / np.where(z == 0, 1e-9, z)); x = np.arange(len(Ps)) + (i - 2.5) * 0.07
        ax[k].errorbar(x, g, yerr=1.96 * se, color=cols[i], lw=1.0, ms=0, capsize=0, elinewidth=0.6)
        sig = np.abs(z) > 3.14
        ax[k].plot(x[~sig], g[~sig], ls='none', marker=mk[i], ms=3.6, mfc='white', mec=cols[i], mew=0.9)
        ax[k].plot(x[sig], g[sig], ls='none', marker=mk[i], ms=3.8, color=cols[i], label=f'$D={D}$' if k == 0 else None)
        ax[k].plot(x, g, color=cols[i], lw=0.8)
    ax[k].axhline(0, color=INK2, lw=0.7); ax[k].set_xticks(range(len(Ps))); ax[k].set_xticklabels(Ps); ax[k].set_xlabel('anomaly persistence $P$')
    tag(ax[k], 'abc'[k], -0.12 if k else -0.2)
ax[0].set_ylabel('held-out AUC gain'); ax[0].set_ylim(-0.2, 0.2)
h = [plt.Line2D([], [], color=cols[i], marker=mk[i], ls='-', lw=0.8, ms=3.8, label=f'$D={D}$') for i, D in enumerate(Ds)]
fig.legend(handles=h, loc='lower center', ncol=6, bbox_to_anchor=(0.5, -0.07), fontsize=7)
plt.tight_layout(); plt.savefig('../figures/fig17_phase.pdf'); plt.close(); print('ok')
