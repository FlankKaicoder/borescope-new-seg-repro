"""Geometry of frozen annotations. No image or instance IDs go into the public tables."""
from common import *
import cv2 as cv
import pandas as pd
cv.setNumThreads(1)
def div(a,b):return a/b if b else np.nan
def mean(x):return float(x.mean()) if x.size else np.nan
def disk(r):return cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,2*r+1))
def mask(shape,pts):
    return cv.fillPoly(np.zeros(shape,np.uint8),[np.rint(pts).astype(np.int32)],1)
def field(f):
    return cv.imdecode(np.frombuffer(Path(f).read_bytes(),np.uint8),cv.IMREAD_COLOR)
def images(split):
    m=p6a/'identity/images.csv'
    need(sha(m)=='cb45e54c826dc16b46275ad9c33602c2deaa85738171c947904ec19b359d98fe','image inventory')
    for r in rows(m):
        if r['split']!=split:continue
        key=r['image_id'];need(key.isdigit() and split in ['train','val'],'split')
        stem=p6a/'inputs04'/split/key
        raw,ann,lbl=[stem.with_suffix(k) for k in [r['ext'],'.json','.txt']]
        need(all(sha(p)==r[k+'_sha256'] for p,k in [(raw,'image'),(ann,'json'),(lbl,'label')]),'digest')
        img=field(raw)
        gt=j(ann)['shapes'];lines=lbl.read_text().splitlines()
        h,w=img.shape[:2];pts=[]
        for s,line in zip(gt,lines,strict=True):
            v=line.split();cls=int(v[0])
            need(s['shape_type']=='polygon' and names[cls]==s['label'],'polygon')
            q=np.asarray(v[1:],float).reshape(-1,2)
            p=q*[w,h]
            need(np.isfinite(p).all() and cv.contourArea(p.astype('f'))>0,'geometry')
            pts.append((cls,p,q))
        yield key,r['group'],img,pts
def support(m,w,h):
    gain=640/max(w,h)
    nw,nh=round(w*gain),round(h*gain)
    x,y=(640-nw)//2,(640-nh)//2
    frac=np.zeros((640,640),'f')
    frac[y:y+nh,x:x+nw]=cv.resize(m.astype('f'),(nw,nh),interpolation=cv.INTER_AREA)
    ref=frac>=.5
    res={}
    for z in (640,160,80):
        r=640//z
        a=frac if r==1 else cv.resize(frac,(z,z),interpolation=cv.INTER_AREA)
        hard=(a>=.5).astype('uint8')
        if z==640:
            back=cv.resize(hard[y:y+nh,x:x+nw],(w,h),interpolation=cv.INTER_NEAREST_EXACT)
            original=m
        else:
            back=cv.resize(hard,(640,640),interpolation=cv.INTER_NEAREST)
            original=ref
        res.update({f'cells{z}':float(a.sum()),f'occupied{z}':int((a>1e-6).sum()),f'majority{z}':int(hard.sum()),
                    f'empty{z}':int(not hard.any()),f'peak{z}':float(a.max()),
                    f'keep{z}':div((original&back).sum(),original.sum()),
                    f'iou{z}':div((original&back).sum(),(original|back).sum()),
                    f'eff{z}':div(float(a.sum())**2,float((a*a).sum()))})
    return res
def geom(split):
    d=p6a/'distribution/instances.csv'
    need(sha(d)=='69a2eb10f44eede73d3ecbeba656ce5c53ee4ef21b427999ea4e5fc3068e879b','instance inventory')
    hist={(x['image_id'],int(x['polygon_ordinal'])):x for x in rows(d) if x['split']==split}
    output=[]
    for key,group,img,polys in images(split):
        h,w=img.shape[:2];scale=640/max(h,w)
        masks=[mask((h,w),p) for c,p,q in polys]
        count=np.sum(masks,axis=0,dtype='int16')
        lab=cv.cvtColor(img,cv.COLOR_BGR2LAB)
        y=cv.cvtColor(img,cv.COLOR_BGR2GRAY).astype('f')
        grad=cv.magnitude(cv.Sobel(y,cv.CV_32F,1,0),cv.Sobel(y,cv.CV_32F,0,1))/8
        tex=np.abs(cv.Laplacian(y,cv.CV_32F))
        for i,(c,p,q) in enumerate(polys):
            ref=hist[key,i]
            m=masks[i];m0=m>0
            historical=mask((h,w),q.astype('f')*[w-1,h-1])
            need(int(ref['mask_pixels'])==historical.sum() and int(ref['class_id'])==c,'historical raster')
            contour=p.astype('f')
            (_, (a,b_),_)=cv.minAreaRect(contour)
            lo,hi=sorted([a,b_]);ww,hh=np.ptp(p,axis=0)
            area=float(ref['area_px2'])
            length=cv.arcLength(contour,True)
            xb,yb,bw,bh=cv.boundingRect(np.rint(p).astype('int32'))
            sl=np.s_[max(yb,0):yb+bh,max(0,xb):xb+bw]
            other=(count-m)>0; size=m[sl].size
            halo= (cv.dilate(m,disk(max(3,min(32,round(np.sqrt(area)*.20)))))>0)&(count==0)
            fg=m0&~other
            de=np.linalg.norm((lab[fg].mean(0)-lab[halo].mean(0))*[100/255,1,1]) if fg.any() and halo.any() else np.nan
            contrast=abs(mean(y[fg])-mean(y[halo]))
            cnr=contrast/max(1,float(np.hypot(y[fg].std(),y[halo].std()))) if fg.any() and halo.any() else np.nan
            ring_bg=mean(tex[halo]);target_texture=mean(tex[fg])
            sub=dict(key=key,ordinal=i,group=group,cls=c,label=names[c],size=ref['size_bin'],area=area,
                pixels=int(historical.sum()),rel=float(ref['relative_mask_area']),area640=area*scale**2,
                width=ww,height=hh,box=ww*hh,obb=lo*hi,obb_short=lo,obb_long=hi,obb_short640=lo*scale,
                fill=area/(ww*hh),obb_fill=area/(hi*lo),elong=hi/lo,axis_aspect=max(ww,hh)/min(ww,hh),
                compact=4*np.pi*area/(length**2),complexity=length**2/(4*np.pi*area),
                perimeter=length,p_over_a=length/area,effective_width640=2*area*scale/length,
                fg_fraction=m[sl].sum()/size,bg_fraction=(count[sl]==0).sum()/size,
                foreign=(other[sl]&~m0[sl]).sum()/size,other_any=int(other[sl].any()),
                other_overlap=div((m0&other).sum(),m.sum()),color_dist=de,abs_luma=contrast,cnr=cnr,
                ring_count=int(halo.sum()),texture=target_texture,ring_texture=ring_bg,
                texture_gap=abs(target_texture-ring_bg),grad_gap=abs(mean(grad[fg])-mean(grad[halo])),
                **support(m,w,h))
            require_close(sub['fg_fraction']+sub['bg_fraction']+sub['foreign'],1)
            output.append(sub)
    t=pd.DataFrame(output)
    need((len(t),t.key.nunique(),t.group.nunique())==((1266,668,632) if split=='train' else (296,154,89)),
         (split,len(t),t.key.nunique(),t.group.nunique()))
    table(pr/f'geometry_{split}.csv',t)
    if split=='train':
        desc=[];central=[];cuts=[]
        for label,x in list(t.groupby('label'))+[('ALL',t)]:
            z=dict(label=label,n=len(x),groups=x.group.nunique(),images=x.key.nunique())
            stats=z.copy()
            for k in t.columns[6:]:
                y=x[k].dropna()
                q=y.quantile([.1,.25,.5,.75,.9])
                desc.append(dict(**z,metric=k,valid=len(y),mean=y.mean(),p10=q[.1],q1=q[.25],median=q[.5],q3=q[.75],p90=q[.9]))
                stats[k]=q[.5]
                if k in ('fill','elong','rel','effective_width640','area640','cnr'):
                    cuts.append(dict(label=label,metric=k,q25=q[.25],q50=q[.5],q75=q[.75]))
            for k in ['empty640','empty160','empty80','other_any','foreign','bg_fraction']:
                stats[k+'_mean']=x[k].mean()
            central.append(stats)
        public('train_distributions',desc);public('train_medians',central);public('train_cuts',cuts)
    print(split,len(t))
if __name__=='__main__':
    geom('train')
    geom('val')
