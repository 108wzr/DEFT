"""按官方评估初始化及损失流程复核 BDLO1 的单权重结果。"""
from contextlib import chdir
from unittest.mock import patch
from pathlib import Path
import glob
import subprocess
from check_environment import ROOT, CKPT, BASELINE, check_files, require
import torch
import numpy as np
from scripts import DEFT_train as official

OUT = ROOT / 'repro/outputs/comparison'


def build_eval():
    # Stop immediately after constructing the eval model, before optimizer or training.
    class Ready(Exception):
        pass

    models, angles = [], []
    constructor, clamp = official.DEFT_sim, official.clamp_index

    def capture(**kwargs):
        models.append(constructor(**kwargs))
        if len(models) == 2:
            raise Ready
        return models[0]

    def indices(*args):
        result = clamp(*args)
        angles.append(result[1:])
        return result

    official.device = 'cpu'
    official.n_branch = 3
    official.clamp_parent, official.clamp_child1, official.clamp_child2 = True, False, False
    with patch.object(official, 'DEFT_sim', capture), patch.object(official, 'clamp_index', indices):
        try:
            official.train(32, 1, 500, 10, False, False, False, True, 'ends', True,
                           'full', True, True)
        except Ready:
            pass
    model = models[1]
    weights = torch.load(CKPT, map_location='cpu', weights_only=True)
    missing, extra = model.load_state_dict(weights, strict=False)
    require(missing == ['GNN_tree.adjacency_batch'] and not extra and model.batch == 24,
            '权重或批量不符')
    require(all(torch.equal(model.state_dict()[k], v) for k,v in weights.items()), '参数不符')
    return model.eval(), angles[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(['git','diff','--exit-code',BASELINE,'--','scripts/DEFT_train.py','deft'],
                   cwd=ROOT, check=True)
    check_files()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1)
    np.random.seed(1)
    model, angles = build_eval()
    with chdir(ROOT / 'scripts'):
        names = [Path(p).name for p in glob.glob('../dataset/BDLO1/eval/*')]
        dataset = official.Eval_DEFTData(1,13,(5,4),3,[4,8],24,500,498,'cpu')
    prev, cur, target = next(iter(torch.utils.data.DataLoader(dataset, batch_size=24)))
    # iterative_sim only reads first two states for dynamics. Later observations
    # are used in the loss. Collect positions without changing MSELoss.
    positions = []
    loss = torch.nn.MSELoss()
    def record(module, args, result):
        if len(positions) % 2 == 0:
            positions.append(args[1].reshape(24,3,13,3).detach().clone())
        else:
            positions.append(None)
        if len(positions) % 200 == 0:
            print('已完成步数',len(positions)//2)
    loss.register_forward_hook(record)
    with torch.no_grad():
        total, _ = model.iterative_sim(498,cur,prev,target,loss,0.01,*angles,False,vis_type='DEFT_1',vis=False)
    pred = torch.stack(positions[::2],1)
    require(pred.shape == target.shape and torch.isfinite(pred).all(),'输出异常')
    score = (total/500).sqrt().item()*100
    np.testing.assert_allclose(score, ((pred-target).square().mean()*498/500).sqrt().item()*100)
    print('24 条合批 RMSE (cm)',score)
    np.savez_compressed(OUT/'eval24.npz',names=names,true=target.numpy(),
                        predicted=pred.numpy(),score_cm=score)


if __name__ == '__main__':
    main()
