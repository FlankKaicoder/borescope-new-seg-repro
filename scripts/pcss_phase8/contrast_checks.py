"""G1 deterministic CPU fixtures for contrastive arithmetic. No trained model or optimizer."""
import torch
from torch import nn
from tools.exp18.common import require
from .gradients import gradients,describe
from .calibration import schedule
from .equivalence import short_circuit
from .joint import choices
from .policy import ARMS,RULES,check,quota
from .regions import inspect,pool,loss
from .identity import Origin


def main():
    require(not torch.cuda.is_available(),'CPU fixtures')
    torch.manual_seed(827)
    torch.set_num_threads(1)
    # Tiny scalar fixture with the same parameter naming domains and two isolated objectives.
    names={f'model.{i%17}.stub{i}':nn.Parameter(torch.randn(1)) for i in range(442)}
    head=nn.Sequential(nn.Linear(64,128),nn.ReLU(),nn.Linear(128,128))
    class Fixture:
        def named_parameters(self):
            return names.items()
    y=sum(t.square().sum() for t in names.values())
    x=sum(t.sum() for t in names.values())
    aux=head(x*torch.ones(1,64)).sum()
    gy,gs=gradients(y,aux,Fixture(),head,2.)
    stats,proto=describe(gy,gs)
    require(all(r['supcon_norm']>0 and r['native_norm']>0 for r in stats.values())
            and proto['supcon_tensors']==0 and all(p.grad is None for p in [*names.values(),*head.parameters()]),
            'VJP side effects')
    require(short_circuit(0.,lambda:1/0) is None and short_circuit(.5,lambda:4.)==2,'short circuit')
    # More than two chunks on one image, tiny and thin rectangles, exact cell intersections.
    n=39
    ids=[Origin(str(i),0,i%7,str(i//2),i,i%4,str(i)) for i in range(n)]
    masks=torch.zeros((1,160,160),dtype=torch.int32)
    boxes=[]
    for i in range(n):
        height=1 if not i%3 else 129
        masks[0,:,4*i]=i+1
        masks[0,height:,4*i]=0
        boxes.append([(4*i+.5)/160,height/320,1/160,height/160])
    batch=dict(im_file=['fixture'],batch_idx=torch.zeros(n),masks=masks,bboxes=torch.tensor(boxes))
    r=inspect(batch,ids,'thin')
    feat=torch.randn(1,64,80,80,requires_grad=True)
    for mode in ('polygon','box'):
        blocked=pool(feat,batch,r,mode)
        dense=pool(feat,batch,r,mode,chunk=n)
        torch.testing.assert_close(blocked,dense,atol=1e-6,rtol=1e-5)
        a,b=(torch.autograd.grad(v.sum(),feat)[0] for v in (blocked,dense))
        torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
        val=loss(feat,batch,r,head,mode)
        require(torch.isfinite(val).item() and all(g.isfinite().all() for g in
                torch.autograd.grad(val,[feat,*head.parameters()])),'thin loss')
    require(len(schedule(choices()))==112,'frozen gradient plan')
    remaining=check([quota(a,'formal') for a in ARMS]+[quota('A01','calibrate')],{})
    require(remaining['diagnostic']==remaining['virtual_steps']==remaining['calibration']==0,'bounded work')
    require(not torch.cuda.is_initialized(),'no CUDA')
    print('PASS_CONTRAST_FIXTURES')


if __name__=='__main__':
    main()
