"""Synthetic native operators only. The oracle never infers real TRAIN identities."""
from types import SimpleNamespace
from pathlib import Path
import os
import numpy as np
import torch

from .identity import Trace
from .regions import inspect,pool,box_grid


def mixed(draws):
    from ultralytics.data import augment as aug
    from ultralytics.utils.instance import Instances
    # Equal classes on distinct sources, two polygons on source zero, four crop cases.
    fixtures=[[(32,32,160,160),(1300,200,1340,240)],[(320,320,448,448)],
              [(680,300,800,440)],[(-20,500,120,600)]]
    def image(i):
        arrays=np.asarray(fixtures[i],dtype=np.float32)
        seg=np.asarray([[[x,y],[z,y],[z,w],[x,w]] for x,y,z,w in arrays],dtype=np.float32)
        return dict(im_file=str(i),ori_shape=(640,640),cls=np.zeros((len(seg),1),dtype=np.float32),
                    instances=Instances(arrays,segments=seg,bbox_format='xyxy',normalized=False))
    t=Trace.__new__(Trace)
    t.ds=SimpleNamespace(get_image_and_label=image,cache=False)
    t.seed,t.epoch=42,1
    t.inputs,t.output,t.events=[],[],[]
    t.lookup=[[(str(i),j,0,'shared' if i in (0,1) else str(i),'c') for j in range(len(f))]
              for i,f in enumerate(fixtures)]
    with t.scope():
        pieces=[t.ds.get_image_and_label(i) for i in draws]
        x=aug.Mosaic(t.ds,imgsz=640)._cat_labels(pieces)
        x=aug.RandomPerspective().apply_instances(x,dict(M=np.eye(3),scale=1.,size=(640,640),orig_shape=(1280,1280)))
        x['img']=np.zeros((640,640,3),dtype=np.uint8)
        fmt=aug.Format(bbox_format='xywh',normalize=True,return_mask=True,mask_ratio=4,mask_overlap=True)
        x=fmt.apply_instances(x,fmt.get_params(x))
        x['_u32']=dict(sources=draws,primary=[draws[0]],batch_index=0)
        ids,key=t.bind(x)
    assert sorted(v.draw_id for v in ids)==[j for j,i in enumerate(draws) if i!=2]
    assert all(v.source_id==str(draws[v.draw_id]) and v.polygon_ordinal==0 for v in ids)
    # Independent expected centers after clipping and the identity homography.
    expected={0:(96,96),1:(384,384),3:(60,550)}
    for j,v in enumerate(ids):
        np.testing.assert_allclose(x['bboxes'][j,:2].numpy()*640,expected[int(v.source_id)],atol=1e-4)
    x['im_file']=['fixture']
    r=inspect(x,ids,key)
    assert not r.anchors.any() and r.record['valid']==len(set(draws)-{2})
    if draws==[0,1,2,3]:
        assert r.record['relations']==4
    return r.record


def tail():
    from .identity import Origin
    n=28
    ids=[Origin(str(i),0,i%2,str(i),i,0,'label') for i in range(n)]
    # Subpixel slivers inside an edge cell and complete occlusion of the last polygon.
    boxes=torch.tensor([[.9999,.5,.0002,.5]]*n)
    masks=torch.zeros(n,160,160,dtype=torch.int32)
    masks[:-1,40:120,159]=1
    b=dict(masks=masks,bboxes=boxes,batch_idx=torch.arange(n),im_file=[None]*n)
    region=inspect(b,ids,'tail')
    assert region.record['valid']==27 and region.record['anchors']==27
    a=torch.randn(n,64,80,80,requires_grad=True)
    ref=a[:-1,:,20:60,-1].mean(2)
    for mode in ('box','polygon'):
        y=pool(a,b,region,mode,chunk=1)
        torch.testing.assert_close(y,ref,rtol=1e-5,atol=1e-6)
        g=torch.autograd.grad(y.sum(),a)[0]
        torch.testing.assert_close(g,torch.autograd.grad(ref.sum(),a)[0],rtol=1e-5,atol=1e-6)
    tiny=box_grid(torch.tensor([[.9999,.9999,.0002,.0002]]),160)
    assert 0<tiny.sum()<.01 and tiny.count_nonzero()==1


if __name__=='__main__':
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized()
    for d in ([0,1,2,3],[0,1,1,3],[0,0,0,0]):
        print(mixed(d))
    tail()
    print('PASS_NATIVE_SYNTHETIC')
