"""对照论文表 2 及两种实测点口径，单位 cm。"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent/'outputs/comparison'
ref = 1.44
cols = ['script_cm','unique_xyz_cm','unique_distance_cm']


def metrics(pred, true):
    e = (pred-true)*100
    unique = np.concatenate([e[:,:,0], e[:,:,1,1:5], e[:,:,2,1:4]], axis=2)
    script = np.sqrt(np.mean(e**2, axis=(2,3,4)).sum(axis=1)/500)
    xyz = np.sqrt(np.mean(unique**2, axis=(1,2,3)))
    distance = np.sqrt(np.mean(np.sum(unique**2,axis=3),axis=(1,2)))
    return np.stack([script,xyz,distance],axis=1)


with np.load(out/'eval24.npz') as d:
    scores = pd.DataFrame(metrics(d['predicted'],d['true']),index=d['names'],columns=cols)
    scores.index.name = 'file'
    scores = scores.sort_values(cols[0])
    pooled = np.sqrt((scores**2).mean())
    np.testing.assert_allclose(pooled.iloc[0],d['score_cm'])
    selected, = [s for s in scores.index if 'track1244_block5_' in s]
    with np.load(out.parent/'stage3/rollout_498.npz') as original:
        np.testing.assert_array_equal(d['true'][list(d['names']).index(selected)], original['true'])
scores.to_csv(out/'trajectories.csv')
rows = {'pooled24':pooled, 'mean24':scores.mean(), 'sd24_ddof0':scores.std(ddof=0),
        'track1244_batch':scores.loc[selected]}
for t in (498,500):
    with np.load(out.parent/f'stage3/rollout_{t}.npz') as d:
        rows[f'track1244_single_{t}'] = metrics(d['predicted'][None],d['true'][None])[0]
summary = pd.DataFrame.from_dict({k:np.asarray(v) for k,v in rows.items()},orient='index',columns=cols)
summary.to_csv(out/'summary.csv')
print(summary.to_string())
print('范围',scores.script_cm.min(),scores.script_cm.max(),'排名',scores.index.get_loc(selected)+1)
print('合批相对差 (%)',100*(pooled.iloc[0]/ref-1),'逐条均值相对差 (%)',100*(scores.script_cm.mean()/ref-1))
plt.rcParams['font.family']='Noto Sans CJK JP'
fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
ax.bar(range(1,25),scores.script_cm,color=['#c85719' if s==selected else '#4979a7' for s in scores.index])
ax.axhline(ref,color='#81356b',ls='--',lw=2,label='论文表 2 均值  1.44 cm')
ax.axhline(pooled.iloc[0],color='#123649',lw=2,label=f'本机合批  {pooled.iloc[0]:.3f} cm')
ax.set(xticks=range(1,25),xlabel='评估轨迹按误差从小到大排序，橙色为阶段三所选样本（批量重算）',
       ylabel='官方脚本口径 RMSE（cm）',ylim=(0,scores.script_cm.max()*1.18))
ax.set_title('BDLO 1   /   两端抓取     ·     24 条轨迹，每条递推 498 步',loc='left',pad=14)
ax.legend(loc='upper left',frameon=False)
ax.spines[['top','right']].set_visible(False)
fig.savefig(out/'comparison.png', dpi=130)
