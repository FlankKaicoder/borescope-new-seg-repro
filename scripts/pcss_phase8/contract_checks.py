"""G1 synthetic fixtures. No data access, no model, no optimizer."""
import numpy as np
import torch
from .identity import Origin, select
from .regions import inspect, pool, relations, loss, box_grid


def main():
    if not __debug__ or torch.cuda.is_available():
        raise RuntimeError('Run on CPU with assertions')
    ids=[Origin('s'+str(i),0,c,g,i,i%4,str(i)) for i,(c,g) in enumerate(
          [(0,'a'),(0,'b'),(1,'a'),(1,'c'),(4,'d')])]
    repeated=ids[0]._replace(draw_id=5)
    carried=select(ids+[repeated],np.array([1,0,1,0,0,1],bool))
    assert select(carried,np.array([2,0,1]),permutation=True)==[repeated,ids[0],ids[2]]
    assert select(ids,np.zeros(5,bool))==[]
    try:
        select(ids,np.array([0,0,2,3,4]),permutation=True)
    except (AssertionError,ValueError,RuntimeError):
        pass
    else:
        raise AssertionError('duplicate indices admitted')
    p,c,a,w=relations([0,0,1,1,0],['a','b','a','c','a'])
    assert not c[0,2] and not c[0,4] and p[0,1] and a.all() and np.allclose(w,[1/6,1/6,1/4,1/4,1/6])
    assert not relations([0,1],['a','b'])[2].any()
    assert not relations([0,0],['a','b'])[2].any()
    tiny=box_grid(torch.tensor([[.0001,.0001,.0002,.0002],[.5,.5,.0001,.9]]),160)
    assert 0<tiny[0].sum()<.25 and tiny[1].sum()>0
    torch.manual_seed(142)
    masks=torch.zeros(5,160,160,dtype=torch.int32)
    masks[:4,40:120,40:120]=1
    batch=dict(masks=masks,im_file=list(range(5)),bboxes=torch.tensor([[.5]*4]*5),batch_idx=torch.arange(5))
    r=inspect(batch,ids,'synthetic')
    assert r.record['valid']==4 and r.record['anchors']==4
    x=torch.randn(5,64,80,80,requires_grad=True)
    head=torch.nn.Sequential(torch.nn.Linear(64,128),torch.nn.ReLU(),torch.nn.Linear(128,128))
    values=[]
    for mode in ['polygon','box']:
        z=pool(x,batch,r,mode,chunk=1)
        ref=x[:4,:,20:60,20:60].mean((2,3))
        torch.testing.assert_close(z,ref,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(torch.autograd.grad(z.sum(),x)[0],torch.autograd.grad(ref.sum(),x)[0])
        torch.testing.assert_close(pool(torch.ones_like(x),batch,r,mode),torch.ones(4,64))
        y=loss(x,batch,r,head,mode)
        values.append(y)
        assert all(torch.isfinite(g).all() for g in torch.autograd.grad(y,[x,*head.parameters()]))
    assert values[0].item()==values[1].item()
    masks.zero_()
    r=inspect(batch,ids,'empty')
    assert loss(x,batch,r,head,'polygon') is None
    assert loss(x,batch,r,head,'box') is None and not torch.cuda.is_initialized()
    print('PASS_G1_SYNTHETIC')


if __name__=='__main__':
    main()
