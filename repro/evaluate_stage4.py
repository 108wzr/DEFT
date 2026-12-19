"""从已核验的单条及全批数组计算误差。所有距离单位均为厘米。"""
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent/'outputs'
OUT = BASE/'stage4'
TIPS = {'tip1':(1,4), 'tip2':(2,3)}
SLICES = {'parent':(0,0,13), 'parent_free':(0,2,11), 'child1':(1,1,5),
          'child2':(2,1,4), 'child1_root_included':(1,0,5), 'child2_root_included':(2,0,4)}


def measures(err):
    # Input [trajectories, time, branch, node, xyz]. Pool squared components first.
    parts = {name:err[:,:,b,start:end] for name,(b,start,end) in SLICES.items()}
    parts['unique'] = np.concatenate([parts[k] for k in ('parent','child1','child2')],axis=2)
    result = {'slots_xyz_cm':np.sqrt((err**2).mean(axis=(2,3,4)))}
    for name,x in parts.items():
        result[name+'_xyz_cm'] = np.sqrt((x**2).mean(axis=(2,3)))
        result[name+'_3d_cm'] = np.sqrt((x**2).sum(axis=3).mean(axis=2))
    for name,(b,j) in TIPS.items():
        result[name+'_3d_cm'] = np.linalg.norm(err[:,:,b,j],axis=-1)
    return result


def summarize(label, err, start, stop):
    block = err[:,start:stop]
    m = measures(block)
    row = dict(sample=label,start_step=start+1,end_step=stop,n=len(block))
    row.update({k:np.sqrt(np.mean(v**2)) for k,v in m.items()})
    if start==0 and stop==err.shape[1]:
        row['script_cm'] = row['slots_xyz_cm']*np.sqrt(stop/500)
    for name,(b,j) in TIPS.items():
        distances = m[name+'_3d_cm']
        row.update({name+'_mean_cm':distances.mean(),name+'_p95_cm':np.percentile(distances,95),
                    name+'_max_cm':distances.max(),name+'_peak_step':start+1+np.argmax(distances)%distances.shape[1],
                    name+'_last_rms_cm':np.sqrt(np.mean(distances[:,-1]**2))})
    return row


def analyze(err,names,group):
    n,t = err.shape[:2]
    assert err.shape==(n,t,3,13,3) and np.isfinite(err).all()
    nodes = []
    for b,count in enumerate((13,5,4)):
        for j in range(count):
            x = err[:,:,b,j]
            dist = np.linalg.norm(x,axis=-1)
            nodes.append(dict(branch=b,node=j,clamped=int(b==0 and j in (0,1,11,12)),
                              xyz_cm=np.sqrt(np.mean(x**2)),rms3d_cm=np.sqrt(np.mean(dist**2)),
                              mean3d_cm=dist.mean(),p95_3d_cm=np.percentile(dist,95)))
    pd.DataFrame(nodes).to_csv(OUT/(group+'_nodes.csv'),index=False)
    m = measures(err)
    idx = np.arange(1,t+1)
    steps = pd.DataFrame(dict(sample=np.repeat(names,t),step=np.tile(idx,n),time_s=np.tile(idx/100,n)))
    for key,x in m.items():
        steps[key] = x.ravel()
    for key,(b,j) in TIPS.items():
        for a,axis in enumerate('xyz'):
            steps[key+'_d'+axis+'_cm'] = err[:,:,b,j,a].ravel()
    steps.to_csv(OUT/(group+'_steps.csv'),index=False)
    pooled = pd.DataFrame(dict(step=idx,time_s=idx/100))
    for key,x in m.items():
        pooled[key] = np.sqrt(np.mean(x**2,axis=0))
    if n>1:
        for key in ('tip1_3d_cm','tip2_3d_cm'):
            pooled[key+'_median'] = np.median(m[key],axis=0)
            pooled[key+'_p90'] = np.percentile(m[key],90,axis=0)
        pooled.to_csv(OUT/'batch_pooled_steps.csv',index=False)
        pd.DataFrame([summarize(name,err[i:i+1],0,t) for i,name in enumerate(names)]).to_csv(
            OUT/'batch_by_file.csv',index=False)
    return summarize(group,err,0,t), [summarize(group,err,i,min(t,i+100)) for i in range(0,t,100)]


def main():
    OUT.mkdir(exist_ok=True)
    with np.load(BASE/'stage3/rollout_500.npz') as d:
        single = (d['predicted']-d['true'])[None]*100
        np.testing.assert_array_equal(d['valid_mask'],np.arange(13)<np.array([13,5,4])[:,None])
        np.testing.assert_allclose(d['time_s'],np.arange(1,501)/100)
    with np.load(BASE/'comparison/eval24.npz') as d:
        batch = (d['predicted']-d['true'])*100
        names = d['names']
    assert single.shape[:2]==(1,500) and batch.shape[:2]==(24,498)
    one,w1 = analyze(single,['track1244'],'single')
    all24,w2 = analyze(batch,names,'batch')
    old = pd.read_csv(BASE/'comparison/summary.csv',index_col=0)
    for row,ref in [(one,'track1244_single_500'),(all24,'pooled24')]:
        np.testing.assert_allclose([row['script_cm'],row['unique_xyz_cm'],row['unique_3d_cm']],
                                   old.loc[ref].values,rtol=1e-10)
        np.testing.assert_allclose(row['unique_xyz_cm']**2,sum(row[k+'_xyz_cm']**2*w
                                   for k,w in zip(('parent','child1','child2'),(13,4,3)))/20)
    summary = pd.DataFrame([one,all24])
    windows = pd.DataFrame(w1+w2)
    summary.to_csv(OUT/'errors.csv',index=False)
    windows.to_csv(OUT/'windows.csv',index=False)
    print(summary.T.to_string())
    print(windows[['sample','end_step','parent_xyz_cm','child1_xyz_cm','child2_xyz_cm',
                   'tip1_3d_cm','tip2_3d_cm']].to_string(index=False))
    print('PASS 独立测点加权及前次对比表复核')


if __name__=='__main__':
    main()
