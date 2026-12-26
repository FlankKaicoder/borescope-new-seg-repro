"""Read frozen MASTER arrays. Cache only private data under REVIEW, never run a model."""
from common import *
import pickle
gt,group=roster()
slots=(50,100,150,175,180,185,190,195,200)
def one(m,s,best,a):
    if a:
        folder=p8/'formal'/a
        d=p8/'packages'/(a+'_formal_01')/'restored'/('j0' if m=='U' else 'j1')/'predictions'
        orders=folder/'order01/orders.npz'
        idx=j(orders.with_suffix('.json'))
        need(sha(orders)==idx['orders'],'order binding')
        native=rows(folder/'evaluation/native.csv')
    else:
        index=j(p9/'arms'/f'{m}_{s}.json')
        native=[x for x in rows(e9/'epochs.csv') if x['method']==m and int(x['seed'])==s]
    control={(int(x['epoch']),x['mode']):x for x in native if x['role']=='MASTER'}
    for e in sorted(range(5,201,5),key=lambda x:(x not in (best,200),x not in slots,x)):
        tag=f'{e:03}_MASTER'
        if a:
            f=d/(tag+'.npz')
            pin=idx['streams'][tag]['file']
        else:
            f=p9/'segments'/index['segments'][(e-1)//25]['id']/f'restored/run/val/{tag}_STANDARD.npz'
            pin=index['predictions'][f.stem]
        data=f.read_bytes()
        need(sha(data)==pin,(m,s,e,'prediction'))
        cache=pr/'dense'/f'{m}_{s}_{e}.pickle'
        detailed=e in slots or e==best
        with np.load(io.BytesIO(data),allow_pickle=False) as z:
            A={k:z['ap_'+k] for k in ['box','mask']}
            for domain,value in A.items():
                require_close(value.mean(),float(control[e,'STANDARD'][domain+'_ap50_95']))
                require_close(value[:,0].mean(),float(control[e,'STANDARD'][domain+'_ap50']))
            if detailed and not cache.exists():
                if a:
                    with np.load(orders) as stream:order=stream[tag]
                    need(sha(order.tobytes())==idx['streams'][tag]['order'],'native sort stream')
                else:order=z['order']
                records=[]
                fields=['image_id','gt_ordinals','target_cls','pred_cls','conf','box_iou','mask_iou',
                        'tp','tp_m','pred_xyxy','gt_xyxy']
                if e in (best,200):
                    fields+=['gt_mask_shape','gt_mask_bits','pred_mask_shape','pred_mask_bits']
                observed=set()
                for i in range(154):
                    row={k:z[f'{i:03}_{k}'] for k in fields}
                    image=str(row['image_id'])
                    for o,c in zip(row['gt_ordinals'],row['target_cls'],strict=True):
                        need(int(gt[image,int(o)]['class_id'])==c,'GT')
                        observed.add((image,int(o)))
                    records.append(row)
                need(observed==set(gt),'coverage')
                conf=np.concatenate([r['conf'] for r in records])
                need(np.array_equal(np.sort(order),np.arange(len(conf))) and np.all(np.diff(conf[order])<=0),'sort')
                if a:need(sha(conf.tobytes())==idx['streams'][tag]['scores'],'scores')
                else:need(np.array_equal(conf,z['native_conf']),'reference')
                cats=np.concatenate([r['pred_cls'] for r in records])[order]
                support=np.bincount([int(r['class_id']) for r in gt.values()])
                for domain in A:
                    tp=np.concatenate([r['tp_m' if domain=='mask' else 'tp'] for r in records])[order]
                    require_close(np.array([aps(tp[cats==i],n) for i,n in enumerate(support)]),A[domain])
                obj=(pin,records,order)
                save(cache,pickle.dumps(obj,protocol=5))
                save(cache.with_suffix('.sha'),sha(cache))
        if detailed:
            need(sha(cache)==cache.with_suffix('.sha').read_text(),'cache')
        yield dict(method=m,seed=s,epoch=e,is_best=int(e==best),detailed=int(detailed),source=pin,**{
                   k:int(control[e,'FIXED'][k]) for k in ('mask_tp','mask_fp','mask_fn','box_tp','box_fp','box_fn')}),A
def main():
    inputs=[];curves=[]
    for item in models():
        print(*item,flush=True)
        for r,A in one(*item):
            inputs.append(r)
            for kind,values in A.items():
                for c,v in enumerate(values):
                    curves.append(dict(method=r['method'],seed=r['seed'],epoch=r['epoch'],best=r['is_best'],
                        domain=kind,label=names[c],ap=v.mean()*100,**{f'AP{50+5*k}':val*100 for k,val in enumerate(v)}))
    need(len(inputs)==720,'master roster')
    public('captures',inputs)
    public('ap_by_threshold',curves)
    print(len(curves),'rows',sum(r['detailed'] for r in inputs),'detailed')
if __name__=='__main__':main()
