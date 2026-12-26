"""Paper and meeting figures from signed, closed-study CSV files. No image synthesis or model calls."""
from pathlib import Path
import numpy as np
from .study_index import CompletedStudy,PUBLIC,read_csv,CONTRASTS,METHODS
from .policy import OUT,private,read,require,sha256,seal

BLUE='#196299'
AMBER='#B95117'
INK='#172D41'
DIM='#43586A'
GREY='#AFBECA'
LIGHT='#E1E8EE'
ORDER=list(CONTRASTS)
PLOT=OUT/'figures'


def style():
    import matplotlib as mpl
    from matplotlib import font_manager as fm
    font=Path('C:/Windows/Fonts/msyh.ttc')
    fm.fontManager.addfont(font)
    family=fm.FontProperties(fname=font).get_name()
    mpl.rcParams.update({'font.family':family,'font.size':11,'text.color':INK,'axes.labelcolor':INK,
        'xtick.color':DIM,'ytick.color':DIM,'axes.edgecolor':GREY,'axes.labelsize':11,'axes.axisbelow':True,
        'xtick.major.size':0,'ytick.major.size':0,'axes.unicode_minus':False,'axes.titlecolor':INK,
        'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
        'figure.dpi':110,'savefig.facecolor':'white','pdf.fonttype':42,'pdf.compression':9})
    return sha256(font)


def label(r):
    name=r['contrast'].replace('legacy','历史').replace('-',' − ').replace('+',' + ')
    return f"{r['key']}    {name}"


def tables(study):
    data={}
    for book,prefix in [('METRICS',''),('REPLAY',''),('TRAINING','training/')]:
        meta=read(PUBLIC/(book+'.json'))
        require(meta['unblind']==study.pin,'study linkage')
        for name,pin in meta['files'].items():
            p=PUBLIC/prefix/(name+'.csv')
            require(sha256(p)==pin,'figure source '+name)
            if name in ('epochs','endpoints','source_groups','paired_recall','tiers','formal_strength'):
                data[name]=read_csv(p)
    return data


def save(figure,name):
    import matplotlib.pyplot as plt
    PLOT.mkdir(exist_ok=True)
    paper=private()/'figures'
    paper.mkdir(exist_ok=True)
    figure.savefig(PLOT/(name+'.png'),dpi=190,metadata={'Software':'Phase 9'})
    figure.savefig(paper/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None,'Creator':'Phase 9'})
    plt.close(figure)


def title(fig,main,foot):
    fig.text(.031,.952,main,ha='left',va='center',size=17,weight='bold')
    fig.text(.031,.039,foot,ha='left',va='center',size=10,color=DIM)


def group_rows(data):
    out={(r['key'],r['label']):r for r in data['source_groups'] if r['span']=='best' and r['seed']=='mean'
         and r['domain']=='mask' and r['metric']=='AP50_95'}
    tiers={r['key']:r for r in data['tiers'] if r['role']=='MASTER'}
    require(len(out)==99 and set(tiers)==set(ORDER) and
            all(abs(float(tiers[k]['best_pp'])-float(out[k,'macro7']['observed_pp']))<1e-8 for k in ORDER),
            'observed paired effects')
    return tiers,out


def effects(data):
    import matplotlib.pyplot as plt
    tiers,g=group_rows(data)
    fig,axes=plt.subplots(1,2,figsize=(12.5,7.4))
    fig.subplots_adjust(left=.184,bottom=.137,right=.97,top=.828,wspace=.16)
    title(fig,'联合 Best 的 Mask AP50–95 变化（百分点）',
          '右图按 89 个来源代理组配对重抽。2,000 次中 1,740 次覆盖七类，区间仅描述固定检查点对验证集构成的敏感性。')
    y=np.arange(len(ORDER))
    for j,ax in enumerate(axes):
        ax.set_ylim(len(y)-.45,-.55)
        ax.set_yticks(y,[label(tiers[k]) for k in ORDER] if not j else [])
        ax.axvline(0,c=INK,lw=.95,zorder=0)
        ax.grid(axis='x',lw=.65,color=LIGHT)
        for i in range(1,len(y),2):
            ax.axhspan(i-.5,i+.5,color='#F5F8FA',zorder=-5)
        ax.set_title(['同种子配对差值','双种子均值与来源组 95% 重抽区间'][j],loc='left',pad=14,weight='bold',size=12)
    a,b=axes
    for i,k in enumerate(ORDER):
        r=tiers[k]
        q=g[k,'macro7']
        a.plot([float(r['seed42_pp']),float(r['seed142_pp'])],[i,i],c=GREY,lw=2)
        b.plot([float(q['low_pp']),float(q['high_pp'])],[i,i],c='#6F8496',lw=2,solid_capstyle='round')
        b.scatter(float(r['best_pp']),i,c=INK,s=51,zorder=3,marker='D',edgecolor='white',linewidth=.75)
    for seed,mark,color,off in [('42','o',BLUE,-.045),('142','s',AMBER,.045)]:
        a.scatter([float(tiers[k]['seed'+seed+'_pp']) for k in ORDER],y+off,c=color,s=56,zorder=3,
                  marker=mark,label='Seed '+seed,linewidth=.85,edgecolor='white')
    a.legend(loc='center right',bbox_to_anchor=(1.01,1.072),ncol=2,frameon=False,columnspacing=.9,
             handletextpad=.1,fontsize=10)
    save(fig,'paired_effects')


def trends(data):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(12.5,7.3),sharex=True,sharey=True)
    fig.subplots_adjust(left=.064,bottom=.141,right=.982,top=.84,wspace=.105,hspace=.31)
    title(fig,'原生主权重的 40 次验证记录','各小图使用相同纵轴。菱形标出同一轮 Box 与 Mask AP50–95 之和最高的检查点，灰底覆盖末六次评价。')
    traces={(r['method'],r['seed'],int(r['epoch'])):100*float(r['mask_ap50_95']) for r in data['epochs']
            if r['role']=='MASTER' and r['mode']=='STANDARD'}
    chosen={(r['method'],r['seed']):int(r['epochs']) for r in data['endpoints']
            if r['role']=='MASTER' and r['span']=='best'}
    x=np.arange(5,201,5)
    for m,ax in zip(METHODS[1:],axes.flat,strict=True):
        ax.set_title(m,loc='left',weight='bold',size=12)
        ax.set_xticks([5,50,100,150,200])
        ax.set_xlim(0,205)
        ax.grid(axis='y',color=LIGHT,lw=.8)
        ax.axvspan(175,200,color='#EFF3F6')
        for s,c,ls in [('42',BLUE,'-'),('142',AMBER,'--')]:
            y=np.array([traces[m,s,e] for e in x])
            e=chosen[m,s]
            ax.plot(x,y,color=c,ls=ls,lw=1.55,label='Seed '+s)
            ax.scatter(e,traces[m,s,e],s=44,marker='D',edgecolor='white',linewidth=.9,c=c,zorder=3,clip_on=False)
    for ax in axes[:,0]:
        ax.set_ylabel('Mask AP50–95 (%)',size=10)
    for ax in axes[-1,:]:
        ax.set_xlabel('训练轮次',size=10)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.987,.984),
               frameon=False,ncol=2)
    save(fig,'training_curves')


def heat(ax,a,labels,ys,places=1):
    from matplotlib.colors import LinearSegmentedColormap
    colors=LinearSegmentedColormap.from_list('signed',['#A13B0A','#FFFDF9','#12588A'])
    # A shared linear scale within each panel. Never clip a point or change a sign.
    span=max(abs(a).max(),1.e-9)
    im=ax.imshow(a,cmap=colors,vmin=-span,vmax=span,aspect='auto',interpolation='nearest')
    for (i,j),v in np.ndenumerate(a):
        val=f'{v:+.{places}f}' if abs(v)>1.e-10 else '0'
        fill=im.cmap(im.norm(v))
        luma=sum(v*w for v,w in zip(fill[:3],(.2126,.7152,.0722)))
        ax.text(j,i,val,ha='center',va='center',size=10.7,color='white' if luma<.55 else INK)
    ax.set_xticks(np.arange(len(labels)),labels,fontsize=10)
    ax.tick_params(axis='x',top=True,bottom=False,labeltop=True,labelbottom=False,pad=8)
    ax.set_yticks(np.arange(len(a)),ys if ys else [])
    for i in range(1,len(a)):
        ax.axhline(i-.5,color='white',lw=1.25)
    for j in range(1,len(labels)):
        ax.axvline(j-.5,color='white',lw=1.25)


def classes(data):
    import matplotlib.pyplot as plt
    tiers,g=group_rows(data)
    fig,ax=plt.subplots(figsize=(12.3,7))
    fig.subplots_adjust(left=.192,bottom=.097,right=.98,top=.806)
    title(fig,'七类缺陷对各项干预的响应','各格为双种子联合 Best 的逐类 Mask AP50–95 差值，单位为百分点。蓝色为正，棕色为负。N 为验证集实例数。')
    local=read(OUT/'engineering/SAMPLING.json')
    names=local['class_order']
    labels=[f'{n}\nN = {v}' for n,v in zip(names,local['support'],strict=True)]
    body=np.array([[float(g[k,n]['observed_pp']) for n in names] for k in ORDER])
    heat(ax,body,labels,[label(tiers[k]) for k in ORDER],2)
    save(fig,'class_changes')


def sensitivity(data):
    import matplotlib.pyplot as plt
    tiers,_=group_rows(data)
    source={k:t for k,t in tiers.items()}
    point={(r['key'],r['stratum']):r for r in data['paired_recall'] if r['seed']=='mean' and r['span']=='best'}
    fields=['best_pp','last_pp','tail6_pp','macro6_pp']
    special=['tiny_burn','tiny_dent','large_corrosion']
    fig,axes=plt.subplots(1,3,figsize=(13.2,7.6),gridspec_kw={'width_ratios':[4,2,3]})
    fig.subplots_adjust(left=.172,right=.98,bottom=.094,top=.779,wspace=.09)
    title(fig,'选点、固定工作点与缺陷尺度','蓝色为正，棕色为负，各面板独立定标。误报列为正表示误报增加。工作点取同轮 Fixed，置信度 0.25，同类 Mask IoU ≥ 0.50。')
    ap=np.array([[float(source[k][f]) for f in fields] for k in ORDER])
    c=np.array([[float(source[k][i+'_change']) for i in ('tp','fp')] for k in ORDER])
    f=np.array([[float(point[k,s]['recall_pp']) for s in special] for k in ORDER])
    heat(axes[0],ap,['Best','E200','末六点','去 Tip'],[label(tiers[k]) for k in ORDER],2)
    heat(axes[1],c,['检出 TP','误报 FP'],None)
    focus=[f'{lab}\nN = {point["K9",key]["gt"]}' for lab,key in zip(['微小 Burn','微小 Dent','大腐蚀'],special,strict=True)]
    heat(axes[2],f,focus,None)
    for ax,t in zip(axes,('Mask AP50–95 变化（百分点）','平均数量变化','重点尺度召回变化（百分点）'),strict=True):
        ax.set_title(t,weight='bold',size=11.5,y=1.10)
    save(fig,'sensitivity')


def main():
    study=CompletedStudy()
    data=tables(study)
    font=style()
    for fn in (effects,trends,classes,sensitivity):
        fn(data)
    print('Rendered four figures',font)


if __name__=='__main__':
    main()
