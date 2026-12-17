"""Paired effects, patient distribution, and actual training loss histories."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

from . import cohort as c
from .cli import ARMS,SEEDS,EPOCHS
from .evaluate import OUT
from .train import run_path


def figures():
    fp = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    text_color = '#142f45'
    teal, blue, red, grey = '#008576','#346ab5','#c35531','#657b8e'
    plt.rcParams.update({'font.size':10, 'axes.spines.right':False,'axes.spines.top':False,
                         'text.color':text_color,'axes.labelcolor':text_color,
                         'axes.edgecolor':'#adc1ca','xtick.color':text_color,'ytick.color':text_color,
                         'axes.axisbelow':True,'axes.unicode_minus':False,'pdf.fonttype':42})
    names = {'pair':'两点几何与相位','geometry':'两点几何','points':'端点热图',
             'off':'无点','pair_phase1':'换用 Phase 1 预测点','pair_jitter2':'点位扰动 2 px'}
    summary = c.read(OUT/'summary.json')
    cmp = [r for r in summary['paired'] if r['series']=='all' and r['metric']=='body_dice' and r['reference']=='off']
    fig,ax = plt.subplots(1,2,figsize=(12,4.5),gridspec_kw={'width_ratios':[1,1.25]},layout='constrained')
    fig.suptitle('400_6  |  支架主体 Dice 的配对变化',fontproperties=fp,fontsize=17)
    a = ax[0]
    a.axvline(0,c='#a6bac6',ls='--')
    for i,arm in enumerate(('points','geometry','pair','pair_phase1','pair_jitter2')):
        r = next(x for x in cmp if x['arm']==arm)
        color = [blue,blue,teal,grey,grey][i]
        a.plot([100*r['lower'],100*r['upper']],[i,i],color=color,lw=2)
        a.scatter(100*r['delta'],i,color=color,s=50,zorder=3)
    a.set_yticks(range(5),[names[k] for k in ('points','geometry','pair','pair_phase1','pair_jitter2')],fontproperties=fp)
    a.set_ylim(4.5,-.5)
    a.set_xlabel('相对无点组的变化（百分点，95% 患者自助区间）',fontproperties=fp)
    a.grid(axis='x',alpha=.2)
    with (OUT/'patient.csv').open() as handle:
        pts = {(r['arm'],r['case']):r for r in csv.DictReader(handle)}
    ds = sorted((100*(float(r['body_dice'])-float(pts['off',k]['body_dice'])),r['series']) for (s,k),r in pts.items() if s=='pair')
    a = ax[1]
    a.axhline(0,c='#9eacb9')
    for family,color in [('stent5',blue),('w_stent',teal)]:
        ix = [i for i,(_,k) in enumerate(ds) if k==family]
        a.bar(ix,[ds[i][0] for i in ix],width=.86,label=family,color=color)
    a.set_xlabel('81 名患者，按完整提示相对无点的差值排序',fontproperties=fp)
    a.set_ylabel('变化（百分点）',fontproperties=fp)
    a.legend(frameon=False)
    a.grid(axis='y',alpha=.2)
    fig.savefig(OUT/'paired.png',dpi=180)
    fig.savefig(OUT/'paired.pdf')
    plt.close(fig)
    fig,a = plt.subplots(figsize=(8,4),layout='constrained')
    for arm,color in zip(ARMS,(grey,red,blue,teal)):
        curves = np.array([[c.read(run_path(arm,s)/'epochs'/f'{e:04d}.json')['loss']
                            for e in range(1,EPOCHS+1)] for s in SEEDS])
        xx = np.arange(1,EPOCHS+1)
        a.fill_between(xx,curves.min(0),curves.max(0),color=color,alpha=.1)
        a.plot(xx,curves.mean(0),color=color,lw=1.5,label=names[arm])
    a.legend(prop=fp,frameon=False)
    a.grid(alpha=.2)
    a.set_xlabel('训练轮次',fontproperties=fp)
    a.set_ylabel('训练损失',fontproperties=fp)
    a.set_title('每轮随机抽取 858 张投影，曲线为三个种子的均值',fontproperties=fp,size=13)
    fig.savefig(OUT/'loss.png',dpi=180)
    plt.close(fig)


def example(arm_name='pair'):
    """Pre-specified first patient and angle. Plot arrays without model-side interpolation."""
    import tifffile
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    fp = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    r = c.rows('test')[0]
    y = tifffile.imread(r['mask']) > 0
    meta = c.read(OUT/'prediction_112_010_gt/prediction.json')
    assert meta['image']==r['image']
    x0,y0 = meta['origin']
    h,w = c.CROP
    sl = np.s_[y0:y0+h,x0:x0+w]
    gt = y[sl]
    fig,axes = plt.subplots(1,5,figsize=(12,5.05),layout='constrained')
    fig.suptitle('固定首例   |   CQ500-CT-112，10°，种子 4101',fontproperties=fp,size=15)
    bg = '#0c2132'
    cols = [bg,'#f6fafb','#f16b4e','#3acfd4']
    axes[0].imshow(gt,cmap=ListedColormap(cols[:2]),interpolation='nearest')
    for i,arm in enumerate(['off',arm_name],1):
        prob = np.load(OUT/'first_example'/(arm+'.npz'))['prob'][sl]
        pred = prob>=.5
        result = np.select([pred & gt, gt & ~pred, pred & ~gt],[1,2,3],0)
        axes[i].imshow(result,cmap=ListedColormap(cols),vmin=0,vmax=3,interpolation='nearest')
    root = c.PROJECT/'training_data/training/nnunet/phase2/Dataset505_Phase14002PredictedMarkers/depth'
    mm = tifffile.imread(root/r['case']/'010.tif')[sl]
    out = np.load(OUT/'first_example'/f'{arm_name}.npz')['mm'][sl]
    for ax,arr in zip(axes[3:],(mm,out)):
        heat = ax.imshow(arr,cmap='magma',vmin=0,vmax=1.5,interpolation='nearest')
    label = '两点几何与相位' if arm_name=='pair' else '双点几何'
    for ax,title in zip(axes,['原掩膜','无点',label,'参考交长',label+'预测交长']):
        ax.set_title(title,fontproperties=fp,size=12)
        ax.set_axis_off()
    cb = fig.colorbar(heat,ax=axes[3:],fraction=.05,shrink=.72)
    cb.set_label('mm')
    axes[1].legend(handles=[Patch(facecolor=col,label=label) for col,label in zip(cols[1:],('重合','漏检','误检'))],
                   prop=fp,frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.01))
    fig.savefig(OUT/('example.png' if arm_name=='pair' else 'geometry_example.png'),dpi=200)
    plt.close(fig)
