"""Observe the installed, pinned transforms without editing the native targets or RNG."""
from contextlib import contextmanager, ExitStack
from hashlib import sha256
from typing import NamedTuple
from pathlib import Path
from unittest.mock import patch
import numpy as np

from tools.exp18.common import require, digest


class Origin(NamedTuple):
    source_id: str
    polygon_ordinal: int
    class_id: int
    visual_group_id: str
    draw_id: int
    mosaic_slot: int
    original_label_digest: str


def select(ids, index, *, permutation=False):
    x = np.asarray(index)
    if permutation:
        require(x.dtype.kind in 'iu' and np.array_equal(np.sort(x), np.arange(len(ids))), 'area permutation')
        return [ids[i] for i in x]
    require(x.dtype.kind == 'b' and x.shape == (len(ids),), 'filter dimensions')
    return [v for v,keep in zip(ids,x,strict=True) if keep]


def check_classes(ids, cls):
    require(np.array_equal([v.class_id for v in ids],np.asarray(cls).reshape(-1)), 'class/instance drift')


def observe(ctx, seed, epoch):
    """Wrap a single synchronous loader iteration, no worker/thread sharing."""
    return Trace(ctx,seed,epoch)


class Trace:
    def __init__(self,ctx,seed,epoch):
        self.ds = ctx.dataset
        self.index = ctx.index
        self.seed = seed
        self.epoch = epoch
        self.inputs, self.output, self.events = [], [], []
        self.lookup = []
        for path in self.ds.im_files:
            sid = ctx.index.source_for_image(path)
            entry = ctx.index.train[sid]
            require(entry['split']=='train' and entry['group_id']==ctx.groups[str(Path(path).resolve(strict=True))],'group binding')
            self.lookup.append([(sid,j,r['class_id'],entry['group_id'],
                                 sha256(r['native_label_line'].encode()).hexdigest())
                                for j,r in enumerate(entry['native_labels'])])
        require(sum(map(len,self.lookup))==1266,'TRAIN ordinal map')

    @contextmanager
    def scope(self):
        from ultralytics.data import augment as aug
        require(sha256(Path(aug.__file__).read_bytes()).hexdigest()==
                'd30f823e330ea4d8f165eda6f16e81a8d41acf22918a9c1c97d022b7bfc9dc5a','transform source')
        fetch = self.ds.get_image_and_label
        cat, perspective, fmt = aug.Mosaic._cat_labels, aug.RandomPerspective.apply_instances, aug.Format.apply_instances
        drop, candidates, overlap = aug.Instances.remove_zero_area_boxes, aug.RandomPerspective.box_candidates, aug.polygons2masks_overlap
        field = '_p8_origin'
        def image(i):
            label = fetch(i)
            draw = len(self.inputs)
            self.inputs.append(int(i))
            ids = [Origin(sid,j,cls,g,draw,draw%4 if self.epoch<=190 else 0,h)
                   for sid,j,cls,g,h in self.lookup[i]]
            check_classes(ids,label['cls'])
            label[field] = ids
            return label

        def mosaic(op, pieces):
            require(len(pieces)==4,'only four-image Mosaic')
            ids = [v for j,p in enumerate(pieces) for v in p[field]]
            require(all(v.mosaic_slot==j for j,p in enumerate(pieces) for v in p[field]),'Mosaic order')
            captured = []
            def capture(inst):
                good = drop(inst)
                captured.append(good.copy())
                return good
            with patch.object(aug.Instances,'remove_zero_area_boxes',capture):
                out = cat(op,pieces)
            good, = captured
            out[field] = select(ids,good)
            self.events.append(('m',len(ids),np.flatnonzero(good).tolist()))
            check_classes(out[field],out['cls'])
            return out

        def warp(op, labels, params=None):
            ids = labels[field]
            captured = []
            def capture(*args,**kwargs):
                i = candidates(*args,**kwargs)
                captured.append(i.copy())
                return i
            with patch.object(op,'box_candidates',capture):
                out = perspective(op,labels,params)
            i, = captured
            out[field] = select(ids,i)
            self.events.append(('p',len(ids),np.flatnonzero(i).tolist()))
            check_classes(out[field],out['cls'])
            return out

        def format_target(op,labels,params=None):
            ids = labels.pop(field)
            captured = []
            def capture(*args,**kwargs):
                masks, idx = overlap(*args,**kwargs)
                captured.append(idx.copy())
                return masks,idx
            with patch.object(aug,'polygons2masks_overlap',capture):
                out = fmt(op,labels,params)
            require(len(captured)==int(bool(ids)), 'overlap path')
            if ids:
                ids = select(ids,captured[0],permutation=True)
            self.events.append(('s',len(ids),captured[0].tolist() if ids else []))
            check_classes(ids,out['cls'])
            self.output.append(ids)
            return out

        with ExitStack() as scope:
            for obj, name, fn in [(self.ds,'get_image_and_label',image),(aug.Mosaic,'_cat_labels',mosaic),
                                  (aug.RandomPerspective,'apply_instances',warp),(aug.Format,'apply_instances',format_target)]:
                scope.enter_context(patch.object(obj,name,fn))
            yield self
        require(not self.inputs and not self.output and not self.events,'unconsumed metadata')

    def bind(self, batch):
        meta = batch['_u32']
        require(self.inputs==meta['sources'] and len(self.output)==len(meta['primary']), 'source ledger')
        ids = [v for row in self.output for v in row]
        check_classes(ids,batch['cls'])
        slots = np.repeat(np.arange(len(self.output)),[len(r) for r in self.output])
        require(np.array_equal(slots,np.asarray(batch['batch_idx']).reshape(-1)),'collate order')
        stages = ['m','p','s'] if self.epoch<=190 else ['p','s']
        require([row[0] for row in self.events]==stages*len(self.output),'transform audit')
        h = digest([self.seed,self.epoch,meta['batch_index'],self.inputs,self.events,ids])
        self.inputs.clear()
        self.output.clear()
        self.events.clear()
        return ids,h
