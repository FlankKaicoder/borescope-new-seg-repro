"""Local-only qualitative companion. The original VAL photo is shown unmodified next to mask plots."""
from pathlib import Path
from urllib.parse import quote
from html import escape
import numpy as np
from .policy import PLAN,read,private,seal,sha256,require
from .study_index import CompletedStudy,PUBLIC
from .endpoint_replay import common
from .figures import style,INK

TITLES={'gain':'新增检出','loss':'新增漏检','opposite':'种子反向'}
STATUS={'repeated_gain':'两种子均增加检出','repeated_loss':'两种子均新增漏检',
        'single_gain':'仅一个种子增加检出','single_loss':'仅一个种子新增漏检','opposite':'两种子变化方向相反'}


def objects(study,sample,method):
    from scripts.pcss_phase6b.engine.evaluation import _unpack,FIELDS
    ev=study.evaluation(method['method'],method['seed'],method['epoch'])
    prefix=f"{method['image_index']:03}_"
    with np.load(ev.prediction,allow_pickle=False) as pack:
        d={k:pack[prefix+k] for k in FIELDS}
    require(str(d['image_id'])==sample['image'],'gallery membership')
    g,=np.flatnonzero(d['gt_ordinals']==sample['ordinal'])
    cls=int(d['target_cls'][g])
    require(sample['label']==common.LABELS[cls],'GT ordinal')
    t=_unpack(d,'gt',len(d['target_cls']))[g].astype(bool)
    all_masks=_unpack(d,'pred',len(d['pred_cls']))
    ids=np.flatnonzero(d['conf']>=PLAN['val']['conf'])
    pairs=common.b01.match(d,ids)
    hit=g in pairs
    require(int(hit)==method['hit'],'qualitative and quantitative hit differ')
    same=ids[d['pred_cls'][ids]==cls]
    # Misses show the highest-overlap same-class candidate, if it overlaps at all.
    chosen=pairs.get(g)
    if chosen is None and len(same)>0 and d['mask_iou'][g,same].max()>0:
        chosen=int(same[np.argmax(d['mask_iou'][g,same])])
    pred=np.zeros_like(t) if chosen is None else all_masks[chosen].astype(bool)
    mat=t.astype('uint8')+2*pred
    info=dict(**method,matched=bool(hit),candidate=chosen,
        iou=None if chosen is None else float(d['mask_iou'][g,chosen]),
        confidence=None if chosen is None else float(d['conf'][chosen]),source=ev.receipt)
    return mat,info


def panel(study,root,name,sample):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    mats,marks=zip(*(objects(study,sample,m) for m in sample['methods']),strict=True)
    require(all(np.array_equal(x%2,mats[0]%2) for x in mats),'case GT correspondence')
    y,x=np.nonzero(np.any(np.stack(mats),axis=0))
    require(len(y)>0,'empty GT and prediction')
    margin=5
    sx=slice(max(0,x.min()-margin),x.max()+margin+1)
    sy=slice(max(0,y.min()-margin),y.max()+margin+1)
    fig,axes=plt.subplots(1,4,figsize=(11.3,3.5))
    fig.subplots_adjust(top=.81,bottom=.19,left=.025,right=.975,wspace=.13)
    cmap=ListedColormap(['#F0F4F7','#C66A16','#428BCC','#12465B'])
    for ax,mat,m in zip(axes,mats,marks,strict=True):
        ax.imshow(mat[sy,sx],cmap=cmap,vmin=0,vmax=3,interpolation='nearest')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{m['method']}   Seed {m['seed']}   E{m['epoch']:03}",size=10)
        result='检出' if m['matched'] else '漏检'
        desc='无同类重叠' if m['iou'] is None else f"IoU {m['iou']:.3f}  ·  置信度 {m['confidence']:.2f}"
        ax.set_xlabel(result+'  '+desc,fontsize=9.5,color=INK)
    output=root/(name+'.png')
    fig.savefig(output,dpi=165,metadata={'Software':'Phase 9'})
    plt.close(fig)
    return dict(marks=list(marks),chart=sha256(output))


def main():
    study=CompletedStudy()
    style()
    meta=read(PUBLIC/'CASES.json')
    root=private()/'cases'
    index=read(root/'INSTANCES.json')
    src=read(root/'SOURCE.json')
    require(study.pin==meta['unblind']==index['study'] and
            meta['instances']==sha256(root/'INSTANCES.json') and
            meta['originals']==sha256(root/'PHOTOS.json') and
            sha256(root/'SOURCE.json')==read(root/'PHOTOS.json')['source'],'case index drift')
    blocks=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Phase 9 · 私有 VAL 案例</title>
    <style>body{font:17px/1.6 system-ui,"Microsoft YaHei",sans-serif;max-width:1300px;margin:3% auto;padding:0 2%;color:#172d41}
    h1,h2{line-height:1.35}section{border-top:1px solid #a9b9c2;padding:1em 0}
    .panels{display:grid;grid-template-columns:24% 75%;align-items:center;gap:1%}img{width:100%}
    .k{display:inline-block;width:15px;height:15px;margin-left:1em}
    @media(max-width:760px){.panels{display:block}.photo{width:50%}}
    @media print{section{break-inside:avoid}}</style><body>
    <h1>同一缺陷在两种子下的检出变化</h1>
    <p>仅供项目内部复核。左侧为未改动的 VAL 原图，右侧为同一实例在四次运行中的局部掩码。
    每对方法先列参照，再列干预。列标题标出方法、种子及各自的 MASTER 联合 Best 轮次。</p>
    <p>固定点使用同类一对一匹配，置信度 ≥ 0.25，Mask IoU ≥ 0.50。掩码取自 Standard 原始输出，
    只展示四次命中状态都与 Fixed 相符的实例。IoU 和置信度来自 Standard。
    漏检时显示与该目标重叠最多的同类候选，可能已匹配其他实例。图中不显示其他目标、错类和无重叠预测。</p>
    <p>每个对照优先展示两种子均能复现的得失，再按图像摘要与标注序号取首例。种子反向单列。
    面板取四组掩码的共同外接区域，保持原始栅格。案例用于核查，变化频数见公开汇总。</p>
    <p><i class="k" style="background:#C66A16"></i> 仅标注
    <i class="k" style="background:#428BCC"></i> 仅预测
    <i class="k" style="background:#12465B"></i> 重叠</p>''']
    out={}
    for name,sample in sorted(index['cases'].items(),key=lambda kv:(int(kv[0].split('_')[0][1:]),kv[0])):
        rel,pin,n=src['files'][sample['image']]
        f=root/'originals'/rel
        require(f.resolve()==f and f.is_relative_to(root/'originals/images/val') and
                f.stat().st_size==n and sha256(f)==pin,'VAL original')
        out[name]=panel(study,root,name,sample)
        key,kind=name.split('_')
        heading=escape(f"{key} · {TITLES[kind]} ｜ {sample['label']} · {sample['scale']} ｜ {STATUS[sample['kind']]}")
        blocks.append(f'<section id="{name}"><h2>{heading}</h2><div class="panels">'
                      f'<a href="originals/{quote(rel)}"><img class="photo" src="originals/{quote(rel)}" alt="原图"></a>'
                      f'<img src="{name}.png" alt="配对掩码"></div></section>')
    blocks.append('</body></html>')
    p=root/'index.html'
    p.write_text('\n'.join(blocks),encoding='utf-8',newline='\n')
    print(seal(root/'GALLERY.json',dict(unblind=study.pin,index=sha256(p),cases=out)))


if __name__=='__main__':
    main()
