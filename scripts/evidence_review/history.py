"""Harmonise archived endpoint flags without optimising epoch or threshold."""
from common import *
import pandas as pd, gzip, tarfile
import subprocess
def git16(k):return subprocess.check_output(['git','show','2f1d3b8d1bc10d635099867fab4a935d6cdb88cb:'+k]).decode('utf-8-sig')
def e16(key):return list(csv.DictReader(io.StringIO(git16('results/exp16_j3_region_ce/val/'+key+'_by_seed.csv'))))
f=repo/'results'
g2=next((f/'pcss_phase2').rglob('val_overall_by_epoch.csv')).parent
g4=next((f/'pcss_phase4').rglob('val_overall_by_epoch.csv')).parent
g5=next((f/'pcss_phase5').rglob('val_overall_by_epoch.csv')).parent
g6=f/'pcss_phase6b/e00/evidence01'
g7=f/'pcss_phase7/d01/formal01'
g8=p8/'formal/A01/evaluation'
g9=f/'pcss_phase9/evaluation'
gv=f/'pcss_v04/continuation_h200_seed42_20261130'

support=np.array([81,24,37,32,10,3,109])
aps=['box_ap50','box_ap50_95','mask_ap50','mask_ap50_95']
prs=[a+'_'+b for a in ['box','mask'] for b in ['precision','recall']]
cts=[a+'_'+b for a in ['box','mask'] for b in ['tp','fp','fn']]
spans=['best','last','tail6']
allrows=[];cats=[]
def num(x):return float(x) if x not in (None,'','NA','None') else np.nan
def norm(d,c=None,prefix='',style=''):
    m={}
    for k in aps+prs:
        key=k.replace('_ap','_map') if style else k
        if style=='exp':key=key.replace('_map50_95','_map')
        m[k]=num(d.get(prefix+key))*100
    for k in cts:m[k]=num((c or {}).get(('fixed_' if prefix else '')+k))
    return m
def avg(rows):
    return {k:np.mean([x[k] for x in rows]) for k in rows[0]}
def span(ep,best,h):
    for k,a in zip(spans,[ep==best,ep==h,ep>h-30 and h>=50]):
        if a:yield k
def add(p,t,s,tag,ep,v,cs):
    key=dict(phase=p,task=t,seed=int(s),span=tag,epoch=ep if tag!='tail6' else None)
    if cs:
        need(set(cs)==set(names),key)
        for lab in names:
            cats.append(dict(**key,label=lab,gt=int(support[names.index(lab)]),**cs[lab]))
        for dom in aps:
            a=np.array([cs[l][dom] for l in names])
            if np.isfinite(a).all():
                if np.isfinite(v[dom]):require_close(np.mean(a),v[dom],1e-5)
                v[dom]=np.mean(a)
                v['noTip_'+dom]=np.delete(a,5).mean()
                v['weighted_'+dom]=np.average(a,weights=support)
    if np.isfinite(v.get('mask_tp',np.nan)):require_close(v['mask_tp']+v['mask_fn'],296)
    allrows.append(dict(**key,**v))
def rolled(p,t,s,best,h,w):
    for k in spans:
        if k=='best' and not best:continue
        which=[ep for ep in sorted(w) if k in span(ep,best,h)]
        need(len(which)==(6 if k=='tail6' else 1),(p,t,k,which))
        by=[w[ep][1] for ep in which]
        yy={y:avg([c[y] for c in by]) for y in names} if all(by) else None
        add(p,t,s,k,which[-1],avg([w[x][0] for x in which]),yy)

def early():
    vals=e16('overall_metrics')
    for v in rows(f/'exp15_je2_multiseed_val/overall_metrics_by_seed.csv'):
        ref=next(x for x in vals if x['seed']==v['seed'] and x['metric']==v['metric'])
        for a in ['j0','j1']:require_close(float(v[a]),float(ref[a]))
    for s,t in product([42,142,242],['j0','j1','j3']):
        fix={x['class']:x for x in e16('fixed_counts') if int(x['seed'])==s}
        vv={x['metric']:x[t] for x in vals if int(x['seed'])==s}
        mm={k:vv['metrics/'+k.split('_',1)[1].replace('ap50_95','mAP50-95').replace('ap50','mAP50')+'('+k[0].upper()+')'] for k in aps+prs}
        def at(v):return {k:v[k+'_'+t] for k in cts+aps+prs if k+'_'+t in v}
        cs={x['class']:norm(at(x),at(fix[x['class']])) for x in e16('class_metrics') if x['seed']==str(s)}
        add('E16' if t=='j3' else 'E15',t.upper(),s,'last',100,norm(mm,at(fix['overall'])),cs)

def fromjson(a,g):
    vv=norm(a,g['fixed_counts']['overall'],style='exp')
    fs=g['fixed_counts']['per_class']
    cc={x['class']:norm(x,fs[int(x['id'])]) for x in a['per_class']}
    return vv,cc
def console50(t,w):
    d=b/'formal-h200-seed42/run'
    with gzip.open(d/'files.csv.gz','rt',encoding='utf-8-sig') as g:
        entry,=[v for v in csv.DictReader(g) if '/worker_'+t+'_' in v['member'] and v['member'].endswith('.log')]
    with tarfile.open(d/'core.tar.gz','r|gz') as f0:
        for m in f0:
            if m.name==entry['member']:
                data=f0.extractfile(m).read()
                break
    need(sha(data)==entry['sha256'],'worker log')
    log=[z.split()[-8:] for z in data.decode('utf-8','replace').splitlines() if re.search(r'\ball\s+154\s+296\s',z)]
    need(len(log)==160,'4 jobs x 40')
    for epoch,fields in zip(range(5,201,5),log[::4],strict=True):
        x=w[epoch][0]
        for i,dom in enumerate(['box','mask']):
            for k,index in [('precision',0),('recall',1),('ap50_95',3)]:
                require_close(x[dom+'_'+k],float(fields[i*4+index])*100,.051)
            x[dom+'_ap50']=float(fields[i*4+2])*100

def early200():
    for t in ('j1','a1_true','a1_shuffled'):
        x=b/'formal-h200-seed42'/t
        with gzip.open(x/'files.csv.gz','rt',encoding='utf-8-sig') as z:
            sha0={r['member']:r['sha256'] for r in csv.DictReader(z)}
        snap=j(f/'exp18_gpu/formal_h200_seed42_20261128'/(t+'_E200.json'))
        vv={}
        with tarfile.open(x/'core.tar.gz','r|gz') as tar:
            for m in tar:
                g=re.search(r'/validation_(\d+)_MASTER_(STANDARD|FIXED).json$',m.name)
                if g:
                    q=tar.extractfile(m).read()
                    need(sha(q)==sha0[m.name],'exp18')
                    vv[int(g[1]),g[2]]=json.loads(q)['evaluation']
        need(len(vv)==80,t)
        w={i:fromjson(vv[i,'STANDARD'],vv[i,'FIXED']) for i in range(5,201,5)}
        require_close(w[200][0]['mask_ap50_95'],100*snap['E200']['MASTER_STANDARD']['mask_map'])
        if t=='j1':
            for r in rows(gv/'j1_and_a_e175_e200_metrics.csv')+rows(gv/'j1_and_a_best_and_last_e200.csv'):
                if r['arm']=='j1_h200' and r['job']=='MASTER_STANDARD':
                    v=w[int(r['epoch'])][0]
                    require_close(v['mask_ap50_95'],100*num(r['mask_map50_95']))
                    for k in ('box_ap50','mask_ap50'):v[k]=num(r[k.replace('_ap','_map')])*100
        else:console50(t,w)
        rolled('E18',t.upper(),42,int(snap['best']['MASTER']['epoch']),200,w)
    v0=rows(gv/'j1_and_a_best_and_last_e200.csv')
    c0=rows(gv/'j1_and_a_best_and_last_per_class_e200.csv')
    best=next(int(q['epoch']) for q in v0 if q['arm']=='pilot_a' and q['job']=='MASTER_STANDARD' and q['endpoint'].startswith('BEST'))
    def setup(rows):return {(int(q['epoch']),q['mode'],q.get('class','')):q for q in rows if q['arm']=='pilot_a' and q['role']=='MASTER'}
    a=setup(v0+rows(gv/'j1_and_a_e175_e200_metrics.csv'));c=setup(c0);w={}
    for e,m,l in a:
        if m!='STANDARD':continue
        cc={k:norm(c[e,m,k],c[e,'FIXED',k]) for k in names} if (e,m,names[0]) in c else {}
        w[e]=norm(a[e,m,l],a[e,'FIXED',l],style='pilot'),cc
    rolled('P1','pilot_A',42,best,200,w)
    d=j(gv.parent/'an_proto_cv2_fp32_e200_20261206/METRICS.json')
    vs={(q['epoch'],q['job']):q for q in d['val']}
    w={i:fromjson(vs[i,'MASTER_STANDARD'],vs[i,'MASTER_FIXED']) for i in range(175,201,5)}
    rolled('P1','pilot_AN',42,None,200,w)

def old():
    for g in (g2,g4,g5,g5/'pcss_lambda12'):
        is5=g in (g5,g5/'pcss_lambda12')
        def use(v):
            if v['role']!='MASTER':return False
            if g==g2:return v['arm'] in ('c3','c4')
            if g==g4:return True
            return v['architecture']=='yolo26' and (g==g5 or v['arm']=='pcss12')
        def kt(x):return int(x.get('seed',42)),x['arm']
        best={kt(q):int(q['epoch']) for q in rows(g/'val_best_and_last.csv') if use(q) and q['mode']=='STANDARD' and q['endpoint'].startswith('BEST')}
        co=(b/'pcss-phase5-yolo26-seed42-20261210/run-03/report-attempt-02/extracted/results' if g==g5 else g)/('val_classes_by_epoch.csv' if is5 else 'val_per_class_by_epoch.csv')
        def index(file):return {(kt(x),int(x['epoch']),x['mode'],x.get('class','')):x for x in rows(file) if use(x)}
        a=index(g/'val_overall_by_epoch.csv');c=index(co)
        for k,ep in best.items():
            s,t=k
            p='P5' if is5 else 'P4' if s==142 else 'P3' if t=='j0' else 'P2'
            def get(y,l,i):return norm(y[k,i,'STANDARD',l],y[k,i,'FIXED',l],'native_')
            w={i:(get(a,'',i),{l:get(c,l,i) for l in names}) for i in range(5,201,5)}
            rolled(p,t.upper(),s,ep,200,w)
def latest():
    for x in rows(g6/'endpoints.csv'):
        if x['role']=='MASTER':
            cs={q['label']:norm(q,q) for q in rows(g6/'per_class.csv') if all(q[k]==x[k] for k in ['task','role','span'])}
            add('P6',x['task'],x['seed'],x['span'].lower(),x['epoch'],norm(x,x),cs)
    for h in sorted((f/'pcss_phase7').glob('*/formal01/native.csv'))+[p8/'formal'/t/'evaluation/native.csv' for t in ('A01','A02','A03','A04','B01','B02','C01','C02')]:
        a={(int(x['epoch']),x['mode']):x for x in rows(h) if x['role']=='MASTER'}
        x=next(iter(a.values()))
        pp='P8' if h.is_relative_to(p8) else 'P7'
        cs={(int(z['epoch']),z['label'],z['domain']):z for z in rows(h.with_name('aps.csv')) if z['role']=='MASTER' and z['label'] in names}
        best,={k[0] for k,v in cs.items() if v['best']=='True'}
        def label(i,l):
            return norm({d+'_'+met:cs[i,l,d][met] for d in ['box','mask'] for met in ['ap50','ap50_95']})
        w={i:(norm(v,a[i,'FIXED']),{l:label(i,l) for l in names}) for (i,m),v in a.items() if m=='STANDARD'}
        rolled(pp,x['task'],x['seed'],best,max(w),w)
    cc={(r['method'],r['seed'],int(r['epoch']),r['mode'],r['label']):r for r in rows(g9/'classes.csv') if r['role']=='MASTER'}
    for x in rows(g9/'endpoints.csv'):
        if x['role']!='MASTER' or x['method']=='legacy':continue
        t,s,k=x['method'],x['seed'],x['span']
        ex=list(range(175,201,5)) if k=='tail6' else [int(x['epochs'])]
        cs={l:avg([norm(cc[t,s,e,'STANDARD',l],cc[t,s,e,'FIXED',l]) for e in ex]) for l in names}
        add('P9',t,s,k,ex[-1],norm(x,x),cs)

def desc(p,t):
    model='YOLO11n' if p in ['E15','E16','E18','P1','P2','P3','P4','P9'] else 'YOLO26n'
    init='COCO';rec='old';su='none';sp='none';s=0;a=0;aux='fixed';h=200
    if p in ('E15','E16'):h=100
    if p in ['E15','E16','E18','P1','P2','P3','P4','P5','P6'] and t not in ('J0','T01','T02','T03','T06'):
        su='Polygon-custom';s=8
    if t=='J3':su='Polygon-CE';s=160
    if p=='E18' and t!='J1':sp='P3-rank-'+t[3:];a=10.198122024536133
    if p=='P1':sp=t;a=24
    if p in ('P2','P4','P5','P6') and t in ('C1','C2','C3','C4','PCSS','PCSS12','T05','T08'):
        sp={'C1':'A','C3':'AN-Proto+P3','C4':'AN-capped'}.get(t,'AN')
        a={'PCSS12':12,'C3':'12+12','C4':'min(24,nYOLO/nAN)'}.get(t,24)
    if p=='P6':
        if t=='T01':rec='narrow'
        else:init='COCO+DINO-B05'
        if t=='T03':model+='-dense'
    if p=='P7':
        init='COCO+DINO-B05'
        if t=='B01':model+='-HP80'
        if t=='B03':init='COCO+DINO-B03P'
        if t=='B04':model='YOLO26s';init='COCO'
        if t=='B05':model+='-P2'
        if t in ('B02','R01'):rec='U32'
        if t=='R02':rec='Opt26'
        if t=='D01':su='Polygon-custom';s=8;sp='AN';a='24 E1-60 then linear to 0 E80'
        if t in ('D02A','R03'):init+='+A-pre2000'
        if t in ('D02N','R04'):init+='+AN-pre2000'
        if t=='D03':sp='N-local-negative';a=0.0511636163;aux='ramp105'
        if t[0] in 'SF':
            rec='F50-'+t[0];h=50
            init={'S01':'T02@175','S03':'T06@180','F01':'B02@170','F03':'R01@175'}[t[:2]+('1' if int(t[-1])<=2 else '3')]
            if t[-1] in '24':su='Polygon-custom';s=1.1145641293988857;aux='ramp105'
    if p=='P8':
        rec='U32'
        if t in ('A03','A04'):rec='F50-F';h=50;init='A01@170' if t=='A03' else 'A02@160'
        if t[0] in 'BC':su=('Polygon' if t[0]=='B' else 'Box')+'-custom';s=1.1262153102538146;aux='ramp105'
    if p=='P9':
        rec='Opt11'
        if t not in ('J0','P0'):su='Polygon-'+('plain' if t=='S0' else 'custom');s=8.461185825001134
        if t in ('A0','P0','SP'):sp='A' if t=='A0' else 'AN';a=46.65712946367829
    u=rec in ('U32','Opt11','Opt26')
    return dict(ap50_source='rounded_console' if p=='E18' else 'historical',model=model+'-seg',init=init,recipe=rec,images=668,input_hw=640,batch=32,epochs=h,optimizer='AdamW',
                lr_peak=0.0005 if h==50 else 0.000909 if u else 0.01,
                beta1=0.9 if u or rec=='F50-F' else 0.937,warm_steps=42 if h==50 else 63,
                bias_start=0.0001 if h==50 else 0 if u else 0.1,schedule='cosine' if h==50 else 'linear',
                mosaic_epochs=190 if rec=='U32' else 0,aug='U32' if rec=='U32' else 'scale0.2' if rec=='narrow' else 'old-scale0.5',
                region=su,region_level='P3' if s else '-',region_weight=s,spatial_or_other=sp,aux_weight=a,weight_rule=aux,
                original='last' if p not in ('P5','P6','P7','P8','P9') else 'best')
def compare(hist,classes):
    a=[];ac=[]
    def put(key,sub,ref,grade='paired',why='method'):
        for s in (42,142,242):
            def select(z):
                pp,t=z.split('.')
                return hist.loc[(hist.uid==pp+'.'+t)&(hist.seed==s)]
            y=select(sub);x=select(ref)
            if y.empty or x.empty:continue
            for w in spans:
                q=y[y.span==w];p=x[x.span==w]
                if q.empty or p.empty:continue
                i=q.iloc[0];o=p.iloc[0]
                r=dict(pair=key,seed=s,arm=sub,reference=ref,span=w,original_both=i.original==o.original==w,scope=grade,changes=why)
                a.append(dict(**r,**{k:i[k]-o[k] for k in metrics}))
                def cc(uid):
                    return classes[(classes.uid==uid)&(classes.seed==s)&(classes.span==w)].set_index('label')
                z=cc(sub);c=cc(ref)
                for l in z.index.intersection(c.index):
                    ac.append(dict(**r,label=l,**{k:z.loc[l,k]-c.loc[l,k] for k in aps+cts}))
    def same(p,keys,grade='paired',why='method'):
        for comp in keys.split():
            a,b=comp.split('-');put(p+':'+comp,p+'.'+a,p+'.'+b,grade,why)
    put('E15:J1-J0','E15.J1','E15.J0')
    for r in ('J0','J1'):put('E16:J3-'+r,'E16.J3','E15.'+r,'paired','CE package')
    same('E18','A1_TRUE-J1 A1_SHUFFLED-J1 A1_TRUE-A1_SHUFFLED')
    for t in ['pilot_A','pilot_AN']:put('P1:'+t+'-J1','P1.'+t,'E18.J1','conditional','pilot, precision path')
    same('P1','pilot_AN-pilot_A','conditional','precision changed on AN')
    for comp in 'C0-J0 C1-J0 C2-J0 C1-C0 C2-C0 C2-C1 C3-C2 C4-C2 C3-C0 C4-C0 C3-J0 C4-J0'.split():
        a0,b0=comp.split('-')
        for p in ('P2','P4'):
            put('P234:'+comp,p+'.'+a0,('P3' if b0=='J0' and p=='P2' else p)+'.'+b0)
    same('P5','J1-J0 PCSS-J1 PCSS-J0 PCSS12-J0 PCSS12-J1 PCSS12-PCSS')
    for t,r in zip(('T01','T02','T06'),('scale','prefix','prefix')):
        if t!='T06':put('P6:'+t+'-COCO','P6.'+t,'P5.J0','conditional',r)
    same('P6','T03-T02','conditional','dense topology')
    for x,y in [('T02','T04'),('T06','T07')]:
        z='T0'+str(int(y[-1])+1)
        for key,m,n in [('J1-J0',y,x),('AN-J1',z,y),('AN-J0',z,x)]:put('P6:'+key,'P6.'+m,'P6.'+n)
    for t,v,e in [('B01','T02','head+transfer'),('B02','T02','U32 package'),('R01','T06','U32 package'),('B03','T02','prefix'),('B04','J0','architecture+precision'),('B05','T02','P2'),('R02','T02','optimizer package'),('D01','T02','staged AN+SupCon'),('D01','T04','staged AN'),('D01','T05','window'),('D03','T02','local negative')]:
        put('P7:'+('U32-base' if e=='U32 package' else t+'-'+v),'P7.'+t,('P5' if t=='B04' else 'P6')+'.'+v,'conditional' if t.startswith('B') and t!='B02' else 'paired',e)
    for a0,n0,x in [('D02A','D02N','T02'),('R03','R04','T06')]:
        put('P7:preAN-A','P7.'+n0,'P7.'+a0,'paired','alternative upstream; one upstream seed')
        for k,z in [('preA',a0),('preAN',n0)]:put('P7:'+k+'-base','P7.'+z,'P6.'+x,'conditional','extra pretraining')
    same('P7','B02-R02','conditional','loop+aug')
    for p in 'SF':
        for i in [1,3]:
            put('P7:'+p+'-SupCon','P7.'+p+'0'+str(i+1),'P7.'+p+'0'+str(i))
    for i in (1,2):
        for k,m,n in [('Poly-U','B','A'),('Box-U','C','A'),('Poly-Box','B','C')]:put('P8:'+k,'P8.'+m+'0'+str(i),'P8.'+n+'0'+str(i))
        for k,t,n in [('U','B02' if i==1 else 'R01',i),('F','F01' if i==1 else 'F03',i+2)]:
            put('P8:DINO-COCO-'+k,'P7.'+t,'P8.A0'+str(n),'conditional' if k=='F' else 'paired','parent+F50' if k=='F' else 'initialization')
        put('P9:Opt-old','P9.J0',('P3' if i==1 else 'P4')+'.J0','conditional','optimizer bundle, original endpoints differ')
    same('P9','S0-J0 S1-J0 S1-S0 P0-J0 A0-S1 SP-S1 SP-A0 SP-P0 SP-J0 A0-J0')
    public('history_contrasts',pd.DataFrame(a))
    public('history_class_changes',pd.DataFrame(ac))
def main():
    early();early200();old();latest()
    h=pd.DataFrame(allrows)
    c=pd.DataFrame(cats)
    for z in (h,c):z['uid']=z.phase+'.'+z.task
    h=pd.concat([h,pd.DataFrame([desc(x.phase,x.task) for x in h.itertuples()])],axis=1)
    h['primary_or_historical_reference']=h['span']==h['original']
    need(not h.duplicated(['uid','seed','span']).any(),'duplicate')
    public('history_endpoints',h)
    public('history_classes',c)
    mat=[]
    for (_,s),q in h.groupby(['uid','seed']):
        r=q[q['primary_or_historical_reference']].iloc[0].to_dict()
        for w in spans:
            for x in q[q.span==w].to_dict('records'):
                r.update({w+'_'+k:x[k] for k in ['epoch']+metrics})
        mat.append(r)
    need(len(mat)==77,'downstream runs')
    public('history_matrix',pd.DataFrame(mat))
    compare(h,c)
    print(len(mat),len(h),len(c))
metrics=aps+prs+cts+[w+'_'+a for w in ('noTip','weighted') for a in aps]
if __name__=='__main__':main()
