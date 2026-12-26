"""All figures use aggregate CSV values. No source images or predictions."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
out=Path(__file__).resolve().parents[2]/'results/evidence_review'
figdir=out/'figures';figdir.mkdir(exist_ok=True)
fontfile=Path(os.environ.get('CJK_FONT','C:/Windows/Fonts/msyh.ttc'))
font_manager.fontManager.addfont(str(fontfile))
D='#142F46';T='#007970';R='#BD562A';B='#376AA0';M='#637589';G='#DCE4EA'
mpl.rcParams.update({'font.family':font_manager.FontProperties(fname=fontfile).get_name(),'font.size':11,
    'text.color':D,'xtick.color':M,'ytick.color':D,'axes.labelcolor':D,'axes.titlecolor':D,'axes.titleweight':'bold',
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':G,
    'axes.unicode_minus':False,'axes.titlelocation':'left','axes.titlepad':11,'axes.labelpad':6,
    'xtick.major.size':0,'ytick.major.size':0,'legend.frameon':False,'axes.axisbelow':True})
names=['Burn','Crack','Dent','Material missing','Tears','Tip curl','corrosion']
def data(k):return pd.read_csv(out/(k+'.csv'))
def frame(h,title,sub,n=1,left=.12,bottom=.15,top=.76,space=.32):
    fig,axs=plt.subplots(1,n,figsize=(12,h),squeeze=False)
    fig.subplots_adjust(top=top,left=left,bottom=bottom,right=.969,wspace=space)
    fig.text(.032,1-.36/h,title,size=17,weight='bold')
    fig.text(.033,1-.69/h,sub,size=10.5,color=M)
    return fig,axs[0]
def done(fig,name,note):
    fig.text(.033,.035,note,color=M,size=9.4)
    fig.savefig(figdir/(name+'.png'),dpi=165,facecolor='white')
    plt.close(fig)
def paired():
    x=data('paired_ap')
    y=x[(x.domain=='mask')&(x.metric=='AP')&(x.label=='ALL')]
    fig,axes=frame(6.35,'相同对照在联合 Best 与末轮的差异','七类 Mask AP50–95 配对增量（pp）     线段为来源组重抽 95% 分位区间，圆点为两种子均值，竖线为零。',2,.146,.156,.77,.13)
    order=['Box-U','Poly-U','Poly-Box','S0-J0','S1-J0','S1-S0','P0-J0','A0-S1','A0-J0','SP-S1','SP-A0','SP-P0','SP-J0']
    pos=np.arange(len(order))+.55*(np.arange(len(order))>2)
    for a,span in zip(axes,['Best','200']):
        v=y[y.span==span].set_index('pair').loc[order]
        a.grid(axis='x',color=G,lw=.65)
        a.axvline(0,color=M,lw=1);a.axhline(2.75,color=G,lw=.8)
        for j,(k,z) in enumerate(v.iterrows()):
            c=T if z.value>=0 else R
            a.plot([z.lo,z.hi],[pos[j]]*2,color=c,lw=1.45)
            a.scatter(z.value,pos[j],color=c,s=30)
            a.text(6.78,pos[j],f'{z.value:+.3f}',va='center',ha='right',color=c,fontsize=10)
        a.set(yticks=pos,yticklabels=[w.replace('-',' − ') for w in order] if span=='Best' else ['']*len(order),xlim=(-5.4,6.9),xticks=[-4,-2,0,2,4])
        a.invert_yaxis();a.set_title('各自联合 Best' if span=='Best' else '共同 E200',fontsize=12)
    done(fig,'01_endpoints','上三行是 Phase 8 的 YOLO26 U32。下十行是 Phase 9 的 YOLO11-Opt。区间不含重训、重新选轮或多重比较校正。')
def morphology():
    t=data('train_distributions')
    fig,axs=frame(4.95,'裂纹的典型形状与类内差异','冻结 TRAIN 的 1,266 个 Polygon     点为中位数，粗线为四分位区间，细线为 P10 至 P90。',3,.159,.195,.704,.21)
    for i,(a,k,title) in enumerate(zip(axs,['fill','elong','keep80'],['框内填充率','旋转框长短边比','P3 多数格前景保留率'])):
        v=t[t.metric==k].set_index('label').loc[names]
        for j,(l,r) in enumerate(v.iterrows()):
            c=R if j==1 else B
            a.plot([r.p10,r.p90],[j,j],lw=1.2,color=c)
            a.plot([r.q1,r.q3],[j,j],lw=5,color=c,alpha=.58,solid_capstyle='round')
            a.scatter(r['median'],j,edgecolors='white',s=49,color=c,zorder=3)
        if k=='elong':
            a.set_xscale('log');a.set_xticks([1,2,4,8,16],labels=['1','2','4','8','16']);a.minorticks_off()
        else:a.set_xlim(0,1.01);a.set_xticks([0,.25,.5,.75,1])
        a.grid(axis='x',color=G,lw=.65)
        a.set_yticks(range(7),[f'{l}  {int(v.loc[l,"n"])}' for l in names] if not i else ['']*7)
        a.invert_yaxis();a.set_title(title,fontsize=12)
    done(fig,'02_geometry','以 640 输入模拟 80×80 网格，用单元前景比例 ≥0.5 二值化后回投。该指标衡量离散化损失，不代表网络真实响应。')
def crack():
    x=data('aligned_epochs');y=x[(x.domain=='mask')&(x.label=='Crack')]
    fig,axs=frame(5.15,'Crack 的增益能否跨评价时点重复','同轮比较的 Mask AP50–95 差值（pp）     所有预定评价点均保留，浅色范围为末六点。',2,.075,.19,.70,.19)
    for a,k,title in zip(axs,['A0-S1','SP-A0'],['原图局部监督  A0 − S1','改用同源差分  SP − A0']):
        a.axvspan(175,200,color='#E9F3F2');a.grid(axis='y',color=G,lw=.6);a.axhline(0,color=M,lw=.85)
        p=y[y.pair==k].pivot(index='epoch',columns='seed',values='ap').sort_index()
        for s,col,ls in [(42,B,'-'),(142,R,'--')]:
            a.plot(p.index,p[s],color=col,lw=1.45,label='Seed '+str(s),ls=ls)
        a.scatter(p.index[-6:],p.mean(axis=1).iloc[-6:],color=T,s=14,zorder=4)
        a.set(xticks=[5,50,100,150,200],xlim=(3,202),xlabel='Epoch');a.set_title(title,fontsize=12)
    yl=max(abs(v) for a in axs for v in a.get_ylim())
    for a in axs:a.set_ylim(-yl,yl)
    h,l=axs[0].get_legend_handles_labels()
    fig.legend(h,l,ncol=2,loc='upper right',bbox_to_anchor=(.982,.918))
    done(fig,'03_crack','绿色点为末六点的双种子均差。相邻轮次共享训练轨迹，不能视作独立重复。Crack 共 24 个实例，来自 11 个来源代理组。')
def quality():
    x=data('repair_features')
    fig,axs=frame(5.4,'与零参照相比，同源修复图带来的局部增量','Phase 7 已存 T05 解码器读出     横轴为逐例前景 AUROC 的平均差值，误差线按 TRAIN 接收组重抽。',2,.178,.17,.735,.52)
    z=x[(x.layer=='decoder')&(x.reference=='a_only')]
    for a,q,title in zip(axs,[z[z.grouping=='label'],z[z.grouping.isin(['overall','size','flag'])]],['按缺陷类别','按风险与尺度']):
        q=q.copy()
        q['level']=q.level.replace({'ALL':'全体','0':'无提示','1':'有提示'})
        for j,r in enumerate(q.itertuples()):
            c=T if r.mean>=0 else R
            a.plot([r.lo,r.hi],[j]*2,color=c,lw=1.6)
            a.scatter(r.mean,j,color=c,s=36,zorder=5)
        a.set_yticks(range(len(q)),[f'{r.level}  {r.n}' for r in q.itertuples()])
        a.grid(axis='x',color=G,lw=.65);a.axvline(0,color=M,lw=.8);a.set_xlim(-.044,.038);a.invert_yaxis()
        a.set_xticks([-.04,-.02,0,.02]);a.set_title(title,fontsize=12)
    done(fig,'04_reference','固定同一个 AN 解码器，仅在已知 ROI 上比较同源 N 与 N 特征置零。该对照不能代替独立训练的 A-only，也无法预测 VAL 增益。')
def strength():
    x=data('gradient_stages');y=data('gradient_frozen')
    fig,axs=frame(4.75,'标定强度与联训强度存在差距','加权辅助梯度与同域原生梯度的 L2 范数比中位数     仅统计可估的活跃位置。',2,.08,.218,.685,.2)
    for i,(a,dom,title,groups) in enumerate(zip(axs,['p3','proto'],['P3 · 区域项','Proto.cv2 · 空间项'],[[('S0','S0'),('S1','S1'),('SP','S1')],[('A0','A'),('P0','AN'),('SP','AN')]])):
        for j,(m,c) in enumerate(groups):
            g=x[(x.method==m)&(x.component==c)&(x.seed=='both')&(x.domain==dom)].set_index('window')
            cal=y[(y.domain==dom)&(y['mode']==c)&(y['sample']=='all')]['median'].iloc[0]
            v=[cal]+g.loc[['start','middle','late'],'median'].tolist()
            a.bar(np.arange(4)+.24*(j-1),v,width=.218,label=m,color=[M,B,T][j])
        a.set_xticks(range(4),['冻结标定','起始','中段','末段']);a.set_ylim(0,.31 if not i else 1.15)
        a.grid(axis='y',color=G,lw=.65);a.set_title(title,fontsize=12)
        a.legend(ncol=3,fontsize=9,handlelength=1,loc='upper right',columnspacing=1)
    done(fig,'05_gradients','起始 U1–106，中段 U1040、2001、3140，末段 U3665、4001、4200。标定和正式批次、辅助头状态不同。左右坐标范围不同。')
if __name__=='__main__':
    paired();morphology();crack();quality();strength()
