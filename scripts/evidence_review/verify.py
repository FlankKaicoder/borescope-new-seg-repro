"""Offline standalone checks for the public audit pack. Only the Python standard library is needed."""
from tables import *
from collections import Counter
import hashlib,re,math
def require(b,key):
    if not b:raise ValueError(key)
def close(x,y,eps=1e-7):
    require(math.isclose(float(x),float(y),rel_tol=0,abs_tol=eps),(x,y))
def verify():
    files=list((root/'results/evidence_review').glob('*.csv'))
    require(len(files)>=47,len(files))
    for t in files:
        with t.open(encoding='utf-8-sig') as f:
            g=csv.reader(f);fields=next(g)
            require(len(fields)==len(set(fields)),t.name)
            require(not set(fields)&{'im','ordinal','image_id','stem','pid','key','bbox','filename','group_id','group','path','n_sha256','gt_index','confidences'},t.name)
            for row in g:require(len(row)==len(fields),t.name)
    ep={(r['uid'],r['seed'],r['span']):r for r in read('history_endpoints')}
    mat=read('history_matrix')
    require((len(mat),len(ep))==(77,212),'matrix')
    for r in mat:
        x=ep[r['uid'],r['seed'],r['original']]
        for k in ['mask_ap50_95','mask_ap50','box_ap50','box_ap50_95','mask_tp','mask_fp','mask_fn']:
            close(x[k],r[k])
        for m in ('mask','box'):close(float(x[m+'_tp'])+float(x[m+'_fn']),296)
    classes=defaultdict(dict)
    for row in read('history_classes'):classes[row['uid'],row['seed'],row['span']][row['label']]=row
    require(len(classes)==211,'class windows')
    for key,v in classes.items():
        r=ep[key];require(len(v)==7,key)
        for k in ['box_ap50_95','mask_ap50_95']:
            close(mean(float(y[k]) for y in v.values()),r[k])
            close(mean(float(y[k]) for l,y in v.items() if l!='Tip curl'),r['noTip_'+k])
            close(sum(float(y[k])*int(y['gt']) for y in v.values())/296,r['weighted_'+k])
    q=read('history_contrasts')
    for r in q:
        a,b=[ep[r[t],r['seed'],r['span']] for t in ('arm','reference')]
        for k in ['mask_ap50_95','box_ap50_95','mask_tp','mask_fp','mask_fn']:
            close(float(a[k])-float(b[k]),r[k])
    def diff(key,span):
        return mean(float(r['mask_ap50_95']) for r in q if r['pair']==key and r['span']==span)
    for k,w,u in [('E15:J1-J0','last',1.239),('P234:C2-C0','last',1.531),('P234:C2-C1','last',2.987),
                ('P8:Box-U','best',1.355),('P8:Box-U','last',.017),('P9:P0-J0','best',-2.410),
                ('P9:SP-A0','best',-.417),('P9:SP-J0','best',-.285)]:
        close(diff(k,w),u,.00051)
    close(diff('P9:SP-S1','best')-diff('P9:P0-J0','best'),3.801,.00051)
    t=read('train_medians');close(sum(float(v['n']) for v in t if v['label']!='ALL'),1266)
    snaps=read('captures')
    require(len(snaps)==720 and sum(int(v['detailed']) for v in snaps)==170,'snapshots')
    checks=read('fixed_checks');require(len(checks)==340,'count rows')
    for v in checks:
        close(v['tp'],v['original_tp']);close(v['fp'],v['original_fp']);close(int(v['tp'])+int(v['fn']),296)
    scores=read('ap_by_threshold')
    require(len(scores)==720*14,'curves')
    for v in scores:close(mean(float(v['AP'+str(k)]) for k in range(50,100,5)),v['ap'])
    for v in read('rank_summary'):
        close(v['ap'],float(v['oracle'])-float(v['rank_loss']))
        close(v['ap'],v['value'])
    for v in read('paired_ap'):
        close((float(v['s42'])+float(v['s142']))/2,v['value'])
        if v['label']=='ALL':close(v['valid'],1740)
        if v['label']=='noTip':close(v['valid'],1995)
    for v in read('geometry_recall'):
        close(float(v['hit_new'])-float(v['hit_ref']),float(v['gained'])-float(v['lost']))
    for v in read('boundary_pairs'):
        close(float(v['hit_ref'])+int(v['gained'])-int(v['lost']),v['hit_new'])
    crack=[v for v in read('history_class_changes') if v['span']=='best' and v['label']=='Crack']
    for key,w in [('P9:A0-S1',11.210),('P9:SP-A0',-9.217),('P8:Poly-Box',3.643)]:
        close(mean(float(y['mask_ap50_95']) for y in crack if y['pair']==key),w,.00051)
    for v in read('aligned_windows'):
        if v['domain']=='mask' and v['label']=='Crack' and v['start']=='175' and v['pair'] in ('A0-S1','A0-J0','SP-A0'):
            close(v['both_neg' if v['pair']=='SP-A0' else 'both_pos'],6)
    z=[v for v in read('repair_quality') if v['grouping']=='label']
    for k,v in [('n',521),('flags',51),('retained42',497),('retained142',495),('both',494),('exposures42',22437),('exposures142',22618)]:
        close(sum(int(y[k]) for y in z),v)
    lineage=read('repair_lineage')
    for k,v in [('train',1266),('selected_source_GT',576),('inherited',499),('accepted',65),('rejected',4),
                ('held',8),('candidates',564),('n',521),('ever',498),('unused',23)]:
        close(sum(int(y[k]) for y in lineage if y['size']=='ALL'),v)
    for y in lineage:
        if y['size']=='ALL':
            for k in ['train','n','ever','exposures42','exposures142']:
                close(y[k],sum(int(o[k]) for o in lineage if o['label']==y['label'] and o['size']!='ALL'))
    for t in read('p9_roi_exposure'):
        if t['method'] in ('P0','A0','SP'):close(t['targets'],z[int(t['decoder_label'])-1]['exposures'+t['seed']])
    for q in read('aux_angles'):
        a,b,c=[float(q[k]) for k in ['S1','space','joint']]
        close((c*c-a*a-b*b)/(2*a*b),q['cosine'])
    for name,fn in [('HISTORY',history),('PAIRS',instances)]:
        require((dest/(name+'.md')).read_text(encoding='utf8').strip()==fn().strip(),name+' renderer')
    for f in dest.glob('*.md'):
        s=f.read_text(encoding='utf8')
        for p in re.findall(r'\]\(([^()]+)\)',s):
            require((f.parent/p).resolve().is_relative_to(root) and (f.parent/p).is_file(),(f,p))
        width=None
        for l in s.splitlines():
            if l.startswith('|'):
                width=width or l.count('|')
                require(l.count('|')==width,(f,l))
            else:width=None
    manifest=root/'SHA256SUMS'
    if manifest.exists() and not (root/'.git').exists():
        for line in manifest.read_text().splitlines():
            h,path=line.split('  ',1);p=(root/path).resolve()
            require(p.is_relative_to(root) and hashlib.sha256(p.read_bytes()).hexdigest()==h,path)
    print('PASS: 77 trajectories, 212 endpoint rows, 720 snapshots, 340 paired counts, 521 repair candidates,',len(files),'tables')
if __name__=='__main__':verify()
