"""新进程内分开记录 Numba 编译、预热和连续单轨推理。"""
from time import perf_counter
from datetime import datetime
import runpy
import random
from predict_bdlo1 import ROOT, CKPT, DT, CLAMP, OUT, check_files, require
import torch
import numpy as np
import pandas as pd
import numba
from numba.core import event

DEST = OUT.parent / "stage4"


def main():
    DEST.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    numba.set_num_threads(1)
    print(datetime.now().isoformat(), 'torch',torch.__version__, 'numba',numba.__version__,
          'threads',torch.get_num_threads(),numba.get_num_threads())
    check_files()
    with np.load(OUT / 'rollout_500.npz') as data:
        x = torch.from_numpy(data['initial'])
        u = torch.from_numpy(data['controls'])
        expected = data['predicted']
    setup = runpy.run_path(str(ROOT/'tests/shape_matching.py'))['setup_deft_sim']
    rows = []
    for phase, steps in [('cold',8),('warmup',8),('warmup',500)] + [('steady',500)]*5:
        random.seed(1)
        np.random.seed(1)
        torch.manual_seed(1)
        model, _, p, c1, c2 = setup(load_checkpoint=str(CKPT))
        model.eval()
        sparse = x.new_zeros(1,steps,3,13,3)
        sparse[0,:,0,CLAMP] = u[:steps]
        args = (steps, x[1:2][None].clone(), x[:1][None].clone(), sparse, DT,p,c1,c2,True)
        timer = event.TimingListener()
        with torch.no_grad(), event.install_listener('numba:compile',timer):
            start = perf_counter()
            pos, vel = model.iterative_predict(*args)
            elapsed = perf_counter()-start
        jit = timer.duration if timer.done else 0.
        np.testing.assert_array_equal(pos[0].numpy(),expected[:steps])
        rows.append(dict(run=len(rows)+1,phase=phase,steps=steps,wall_s=elapsed,
                         numba_compile_s=jit,wall_ms_per_step=1000*elapsed/steps,hz=steps/elapsed))
        print(rows[-1])
        pd.DataFrame(rows).to_csv(DEST/'cpu_runs.csv',index=False)
        require(phase!='steady' or not timer.done,'稳态检测到额外编译，停止统计')
    require(rows[0]['numba_compile_s']>0,'未捕获冷启动编译事件')
    steady = pd.DataFrame(rows).query("phase=='steady'")
    total = steady.wall_s.sum()
    count = steady.steps.sum()
    info = dict(steps=count,seconds=total,ms_per_step=1000*total/count,hz=count/total,
                min_run_ms=steady.wall_ms_per_step.min(),max_run_ms=steady.wall_ms_per_step.max(),
                cold_compile_s=rows[0]['numba_compile_s'],cold_wall_s=rows[0]['wall_s'])
    print('PASS',info)
    pd.DataFrame([info]).to_csv(DEST/'cpu_summary.csv',index=False)


if __name__ == '__main__':
    main()
