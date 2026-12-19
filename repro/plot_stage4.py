"""阶段四误差曲线、分支比较及 CPU 计时图。"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


OUT = Path(__file__).resolve().parent/'outputs/stage4'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.edgecolor':'#a2b3c1','axes.titleweight':'bold',
                     'axes.titlepad':10,'text.color':'#162940','axes.labelcolor':'#162940'})
blue,orange,green,gray = '#2453ad','#be4a09','#00806a','#47596c'


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dfe6ec')
    ax.set_ylim(bottom=0)


def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=145,bbox_inches='tight',pad_inches=.2)
    plt.close(fig)


def curves():
    fig,axs = plt.subplots(2,2,figsize=(13,7.5),sharex=True,sharey='row',layout='constrained')
    for i,(file,title) in enumerate([('single_steps','单条轨迹 1244  ·  500 步'),
                                     ('batch_pooled_steps','24 条评估轨迹合批  ·  498 步')]):
        d = pd.read_csv(OUT/(file+'.csv'))
        a,b = axs[:,i]
        a.set_title(title,loc='left')
        for key,label,color in [('parent','主干',blue),('child1','子支 1',orange),('child2','子支 2',green)]:
            a.plot(d.time_s,d[key+'_xyz_cm'],color=color,label=label,lw=1.7)
        for j,color in [(1,orange),(2,green)]:
            y = d[f'tip{j}_3d_cm']
            b.plot(d.time_s,y,color=color,label=f'子支 {j} 末端',lw=1.7)
            k = y.idxmax()
            b.scatter(d.time_s[k],y[k],s=35,color=color,zorder=5)
        for ax in (a,b):
            grid(ax)
            ax.set_xlim(0,5)
            ax.legend(loc='upper left',ncol=3,frameon=False,fontsize=10)
        b.set_xlabel('预测时域（s）')
    axs[0,0].set_ylabel('逐步坐标 RMSE（cm）')
    axs[1,0].set_ylabel('末端三维距离（cm）')
    for ax in axs[:,0]:
        ax.set_ylim(0,max(line.get_ydata().max() for a in ax.get_shared_y_axes().get_siblings(ax) for line in a.lines)*1.23)
    fig.supxlabel('左列为单轨实测对照，右列按同一步号跨轨迹取均方根。圆点标出各曲线峰值，曲线未平滑。',fontsize=10)
    save(fig,'time_errors')


def branches():
    d = pd.read_csv(OUT/'errors.csv')
    fig,axs = plt.subplots(1,2,figsize=(12.5,4.7),layout='constrained')
    for ax,keys,labels,title in [
        (axs[0],['parent_xyz_cm','parent_free_xyz_cm','child1_xyz_cm','child2_xyz_cm'],
         ['主干全部','主干自由点','子支 1','子支 2'],'分支坐标 RMSE（cm）'),
        (axs[1],['tip1_3d_cm','tip1_p95_cm','tip2_3d_cm','tip2_p95_cm'],
         ['末端 1 RMS','末端 1 P95','末端 2 RMS','末端 2 P95'],'末端三维距离（cm）')]:
        for i,(name,c) in enumerate([('单轨 500 步','#84b0d4'),('24 条合批',blue)]):
            bars=ax.bar(np.arange(4)+(i-.5)*.38,d.loc[i,keys].astype(float),width=.36,color=c,label=name)
            ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=10)
        ax.set_xticks(range(4),labels,fontsize=10)
        ax.set_title(title,loc='left')
        grid(ax)
        ax.set_ylim(0,ax.get_ylim()[1]*1.23)
        ax.legend(frameon=False,ncol=2,loc='upper left',fontsize=10)
    fig.supxlabel('子支不重复计入连接根。RMS 为距离均方根，P95 为全部轨迹和时间点中距离的第 95 百分位。',fontsize=10)
    save(fig,'branches')


def nodes():
    fig,axes = plt.subplots(1,3,figsize=(13,4.2),sharey=True,layout='constrained',
                            gridspec_kw={'width_ratios':[2,1,1]})
    for i,(name,label,col) in enumerate([('single','单轨 500 步',orange),('batch','24 条合批',blue)]):
        data = pd.read_csv(OUT/(name+'_nodes.csv'))
        for b,ax in enumerate(axes):
            d = data[data.branch==b]
            ax.plot(d.node,d.rms3d_cm,marker='o',ms=5,color=col,label=label)
            ax.set_xticks(d.node)
            ax.set_title(['主干','子支 1','子支 2'][b],loc='left')
            grid(ax)
    axes[0].set_ylabel('逐节点三维距离均方根（cm）')
    axes[0].legend(loc='upper left',frameon=False)
    axes[0].set_ylim(0,1.12*max(line.get_ydata().max() for ax in axes for line in ax.lines))
    fig.supxlabel('分支内节点编号  ·  主干 0、1、11、12 受控。两条子支均从连接根 0 开始，最右点为末端。',fontsize=10)
    save(fig,'nodes')


def cpu():
    d = pd.read_csv(OUT/'cpu_runs.csv')
    s = d.query("phase=='steady'")
    avg = 1000*s.wall_s.sum()/s.steps.sum()
    fig,(a,b) = plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
    cold,warm=d.iloc[:2].wall_s
    jit=d.iloc[0].numba_compile_s
    a.bar([0,1],[jit,0],color=orange,width=.53,label='Numba 编译')
    a.bar([0,1],[cold-jit,warm],bottom=[jit,0],color=blue,width=.53,label='其余时间')
    a.set_xticks([0,1],['首次 8 步','预热 8 步'])
    a.text(0,jit/2,f'编译 {jit:.3f} s',ha='center',color='white')
    for i,x in enumerate([cold,warm]):
        a.text(i,x+.25,f'{x:.3f} s',ha='center')
    a.set_title('首次调用与预热  ·  总耗时（s）',loc='left')
    a.legend(frameon=False,loc='upper right')
    a.set_ylim(0,cold*1.18)
    bars=b.bar(range(1,6),s.wall_ms_per_step,color=blue,width=.6)
    b.bar_label(bars,fmt='%.2f',padding=4)
    b.axhline(10,color=orange,ls='--',lw=2,label='100 Hz 对应 10 ms')
    b.set_ylim(0,max(10,s.wall_ms_per_step.max())*1.32)
    b.set_xticks(range(1,6))
    b.set_xlabel('稳态轮次（每轮 500 步）')
    b.legend(frameon=False,loc='upper left')
    b.set_title(f'每轮平均单步耗时（ms）  ·  总平均 {avg:.2f} ms',loc='left')
    for ax in (a,b):
        grid(ax)
    save(fig,'cpu')


if __name__=='__main__':
    curves()
    branches()
    nodes()
    cpu()
