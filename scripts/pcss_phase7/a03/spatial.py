"""A03 foreground/background selectivity on immutable TRAIN pairs, fixed source-separated probes."""
import argparse
from collections import defaultdict
import gc
import json
import os
from pathlib import Path
import re
import time

from tools.exp18.common import require,sha256,write_json_exclusive
from scripts.pcss_phase7.stages.inputs import BASE,PREFIX
from .assets import pair_files,verify_again
from .identity import load,PIN

MODELS = {"COCO":("j0",None),"B05":("j0",None),"T02":("j0","T02/E175.pt"),
          "T04":("j1","T04/E175.pt"),"T05":("pcss","T05/E175.pt")}
CONDITIONS = ("a_only","same_source","shuffled","shifted")


def build_rois(index,roster,cfg,verified):
    """Phase 1's 1.3 box/32×32 grid, extended to all 521 previously accepted polygons."""
    import numpy as np
    from tools.pcss_phase1 import spatial as s
    from tools.pcss_v04 import geometry_audit as geom
    pairs,masks,others = [],{},{}
    for key,entry in sorted(roster.items()):
        record=index.by_polygon[key]
        src=index.train[entry["source"]]
        files=pair_files(cfg,index,key,verified)
        width,height = record["source_size"]
        rw,rh,l,t,sx,sy=geom.letterbox(width,height)
        scale,origin=np.array([sx,sy]),np.array([l,t])
        for name in ("source_valid_mask","n_valid_mask"):
            p=files[name]
            if p not in masks:
                valid=geom.read_valid(p,(width,height))
                masks[p]=geom.lift_mask(valid,(rw,rh),(l,t))
        poly=np.asarray(record["source_coordinates"],dtype=np.float32)
        lo,hi=poly.min(0),poly.max(0)
        center,half=(lo+hi)*.5,(hi-lo)*(.5*geom.EXPANSION)
        box=np.clip(np.r_[center-half,center+half],0,[width,height]*2)*np.tile(scale,2)+np.tile(origin,2)
        points=box[:2]+s.ROI_GRID*(box[2:]-box[:2])
        distances=s.polygon_distances(poly*scale+origin,points)
        other=np.zeros_like(distances,dtype=bool)
        peers=[np.asarray(r["coordinates"])*scale+origin for r in src["native_labels"] if r["polygon_id"]!=key]
        for peer in peers:
            other |= s.polygon_distances(peer,points)>=0
        others[key]=peers
        pairs.append(s.Pair(key,entry["group"],entry["source"],entry["label"],files,entry["n_sha256"],
                            width,height,box,poly,points,distances,other,
                            {"a":masks[files["source_valid_mask"]],"n":masks[files["n_valid_mask"]]},0))
    comparisons=s.comparisons_for(pairs,(1,4,8))
    # The Phase 1 shift originally checked Valid only. Here we also drop every other annotated instance.
    for record in comparisons:
        for peer in others[record.pair.identity]:
            record.eligibility &= s.polygon_distances(peer,record.shifted_points)<0
    return comparisons


class Frozen:
    """Only the TRAIN RGB derivative and three pinned P5 feature taps."""
    def __init__(self,name,arm,key,home):
        import torch
        from tools.pcss_phase5.run import profile
        from tools.pcss_phase1.features import FrozenFeatures
        from scripts.pcss_phase6b.engine.initialize import initialize
        from scripts.pcss_phase7.stages.state import transfer
        cfg = dict(profile(),seed=42,decoder_seed=42,recipe="A0",prefix=None if name=="COCO" else PREFIX)
        adapter,init=initialize(arm,cfg)
        self.source=transfer(adapter,home/key,key,inherit_scaler=True) if key else dict(
            parent=name,source_master=init["initial_model_state_sha256"])
        self.model=adapter.model.eval().requires_grad_(False)
        self.layers=("p2","p3","proto_cv2")
        self.modules=dict(p2=self.model.model[2],p3=self.model.model[16],proto_cv2=self.model.model[23].proto.cv2)
        self.device=torch.device("cuda:0")
        self.before=FrozenFeatures._state(self)
        require(self.source["source_master"]==self.before["native_state_sha256"],"Frozen features MASTER")

    def __call__(self,tensor):
        from tools.pcss_phase1.features import FrozenFeatures
        result=FrozenFeatures.__call__(self,tensor)
        require([tuple(result[k].shape[1:]) for k in self.layers]==[(64,160,160),(64,80,80),(64,160,160)],
                "Unexpected P2/P3/Proto26 feature sizes")
        return result

    def unchanged(self):
        from tools.pcss_phase1.features import FrozenFeatures
        require(FrozenFeatures._state(self)==self.before and not any(m.training for m in self.model.modules())
                and not any(p.requires_grad or p.grad is not None for p in self.model.parameters()),"Model changed")


def decoder_check(model,features,comparisons):
    """Fixed T05 decoder. Match aligned=True 16×16, ratio 2 via 32×32 bilinear point pooling."""
    import numpy as np
    import cv2
    import torch
    from tools.pcss_v04.train_packets import DECODER_CLASS
    from tools.pcss_phase1 import spatial as s
    eligible = [i for i,item in enumerate(comparisons) if item.donor and item.eligibility.any()]
    decoder = model.model.pcss_decoder
    results = {}
    for start in range(0,len(eligible),32):
        ids=eligible[start:start+32]
        values=[features[i,"proto_cv2"] for i in ids]
        def pool(k):
            points = torch.from_numpy(np.stack([v[k] for v in values])).to(model.device)
            return torch.nn.functional.avg_pool2d(points,2)
        a=pool("a")
        # A-only is a diagnostic zero-N ablation of the same fixed decoder.
        responses={name:decoder(a if name=="a_only" else a-pool(name)).float().softmax(1).cpu().numpy()
                   for name in CONDITIONS}
        for j,i in enumerate(ids):
            item=comparisons[i]
            cls=DECODER_CLASS[("Burn","Crack","Dent","Material missing","Tears","Tip curl","corrosion").index(
                item.pair.class_name)]
            # All four sampling positions and all input cells for the 3×3 decoder must be valid.
            support=item.eligibility.reshape(16,2,16,2).all(axis=(1,3))
            support=cv2.erode(support.astype(np.uint8),np.ones((3,3),np.uint8),
                              borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
            positive=(item.pair.distances>=0).reshape(16,2,16,2)
            fg,bg=support & positive.all(axis=(1,3)),support & ~positive.any(axis=(1,3))
            if not fg.any() or not bg.any():
                continue
            for name,response in responses.items():
                scores=response[j,cls]
                require(np.isfinite(scores).all(),"Decoder activation")
                results[i,name] = dict(fg=float(scores[fg].mean()),bg=float(scores[bg].mean()),
                                        gap=float(scores[fg].mean()-scores[bg].mean()),
                                        auc=s.auroc(scores[fg],scores[bg]),fg_n=int(fg.sum()),bg_n=int(bg.sum()))
    return results


def leave_group(features,targets,groups):
    """Cosine nearest class centroid. Exclude all rows using either evaluation source, including donors."""
    import numpy as np
    x=np.stack(features).astype(np.float64)
    x/=np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    labels = np.asarray(targets)
    classes = np.unique(labels)
    require(len(classes)==6,"Six supported classes expected")
    by_group=defaultdict(list)
    for i,ids in enumerate(groups):
        for key in ids:
            by_group[key].append(i)
    lookup={v:i for i,v in enumerate(classes)}
    hits=[]
    for i,ids in enumerate(groups):
        keep=np.ones(len(x),bool)
        for group in ids:
            keep[by_group[group]]=False
        centroids=[]
        for cls in classes:
            others=keep & (labels==cls)
            require(others.any(),"Missing cross-group training class")
            centroids.append(x[others].mean(axis=0))
        prototypes=np.stack(centroids)
        scores=(prototypes@x[i])/np.maximum(np.linalg.norm(prototypes,axis=1),1e-12)
        hits.append(dict(pred=int(classes[scores.argmax()]),correct=bool(classes[scores.argmax()]==labels[i]),
                         target_cosine=float(scores[lookup[labels[i]]]),retained=int(keep.sum())))
    return hits


def diagnose(name,features,comparisons,decoder,roster):
    import numpy as np
    from tools.pcss_phase1 import spatial as s
    result=[]
    for layer in ("rgb",*s.LAYERS):
        if layer=="rgb" and name!="COCO":
            continue
        descriptors=defaultdict(list)
        groups,labels=[],[]
        rows={k:[] for k in CONDITIONS}
        for i,comp in enumerate(comparisons):
            pair=comp.pair
            scope=comp.eligibility
            fg=scope & (pair.distances>=0)
            bg=scope & (pair.distances<0)
            if not comp.donor or not fg.any() or not bg.any():
                continue
            key=pair.identity
            groups.append({pair.group,comp.donor.group})
            labels.append(roster[key]["cls"])
            x=features[i,layer]
            a=x["a"]
            # A-only reference is the whole common ROI mean. It uses no FG or BG membership.
            ref=a[:,scope].mean(axis=1)[:,None,None]
            for cond in CONDITIONS:
                other=ref if cond=="a_only" else x[cond]
                _,m=s.response_maps(a,other)
                raw=a-other
                descriptors[cond].append(raw[:,fg].mean(axis=1)-raw[:,bg].mean(axis=1))
                rows[cond].append(dict(key=key,donor=comp.donor.identity,model="raw" if layer=="rgb" else name,
                                       layer=layer,condition=cond,cls=labels[-1],fg_n=int(fg.sum()),bg_n=int(bg.sum()),
                                       fg=float(m[fg].mean()),bg=float(m[bg].mean()),gap=float(m[fg].mean()-m[bg].mean()),
                                       auc=s.auroc(m[fg],m[bg]),decoder=decoder.get((i,cond)) if layer=="proto_cv2" else None))
        for cond,items in rows.items():
            for row,probe in zip(items,leave_group(descriptors[cond],labels,groups),strict=True):
                result.append(dict(**row,centroid=probe))
    return result


def execute(out,qual,home):
    from tools.pcss_v04.pilot_run import set_scratch
    start=time.monotonic()
    out.mkdir()
    os.chdir(set_scratch(out)/"tmp")
    import matplotlib
    import matplotlib.font_manager
    import torch
    import torchvision
    from tools.exp18 import data
    from tools.pcss_phase1 import spatial as s
    from tools.pcss_v04.train_packets import _train_index
    from scripts.pcss_phase6b.b02.isolation import train_io
    require(Path(matplotlib.get_cachedir()).resolve()==out/"runtime/matplotlib","Font cache scope")
    guard=train_io(out)
    with guard.scope():
        index=_train_index()
        roster=load(qual,index)
        verified={}
        comparisons=build_rois(index,roster,data.load_runtime_config(),verified)
        print("A03_PAIRS",len(comparisons),sum(c.donor is not None for c in comparisons),flush=True)
        states={}
        with (out/"measurements.jsonl").open("xb") as fp:
            for name,(arm,key) in MODELS.items():
                model=Frozen(name,arm,key,home)
                torch.cuda.reset_peak_memory_stats()
                with torch.inference_mode():
                    features,_,images=s.sample_requests(model,comparisons,model.device)
                    decoder=decoder_check(model,features,comparisons) if name=="T05" else {}
                rows=diagnose(name,features,comparisons,decoder,roster)
                for item in rows:
                    fp.write(json.dumps(item,sort_keys=True,allow_nan=False,separators=(",",":")).encode()+b"\n")
                fp.flush()
                os.fsync(fp.fileno())
                model.unchanged()
                states[name]=dict(**model.source,rows=len(rows),images=images,decoder=len(decoder),
                                  peak=torch.cuda.max_memory_allocated(),bn_unchanged=True)
                print("A03_COMPLETE",name,len(rows),len(decoder),flush=True)
                del features,model,rows
                gc.collect()
                torch.cuda.empty_cache()
        verify_again(verified)
    require(not any(guard.train.events.values()),"A03 scope")
    doc=dict(schema="P7_A03_SPATIAL_V1",status="PASS_A03_SPATIAL",qualification=PIN,states=states,
             roster=len(roster),matched=sum(c.donor is not None for c in comparisons),
             measurements=sha256(out/"measurements.jsonl"),guard=guard.train.events,assets=len(verified),
             seconds=time.monotonic()-start,code=sha256(Path(__file__)),VAL=0,TEST=0,formal_updates=0)
    print("PASS_A03_SPATIAL",write_json_exclusive(out/"SPATIAL.json",doc)["sha256"],flush=True)


def main():
    import fcntl
    from scripts.pcss_phase7.engine.native import check_lease
    check_lease()
    parser=argparse.ArgumentParser()
    parser.add_argument("--qual",type=Path,required=True)
    parser.add_argument("--states",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    require(os.environ["PYTHONHASHSEED"]=="42" and args.out.parent==BASE and args.out.resolve()==args.out
            and re.fullmatch("a03_[a-z0-9_]{1,25}",args.out.name) and not args.out.exists(),
            "New A03 path and seed 42 required")
    with (BASE/"engine.lock").open("ab") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(args.out,args.qual,args.states)


if __name__=="__main__":
    main()
