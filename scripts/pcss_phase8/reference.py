"""Resolve the single frozen J0 choice. No search or substitution on failure."""
import json
from pathlib import Path
from tools.exp18.common import sha256,require,digest
from .policy import ROOT,DATA,SOURCE,ARMS
from .initialization import BASELINES,old,config
from .supervise import require_pass,read
from .resume import owner


class Reference:
    def __init__(self,seed):
        self.seed=seed
        self.a={42:'A01',142:'A02'}[seed]
        self.gate=read(ROOT/'INITIALIZATION_DECISION.json')
        self.kind=self.gate['selected']
        require(self.kind in ('COCO','DINO') and self.gate['comparison']=='P7-DINO minus P8-COCO',
                'frozen comparison')
        self.p7=self.kind=='DINO'
        self.task=BASELINES[seed] if self.p7 else self.a
        self.root=old(self.task) if self.p7 else owner(self.task)/'j0'
        self.cfg=config(seed,self.kind)
        self.start=read(self.root/'START.json')
        self.end=read(self.root/'DONE.json')
        self.steps=self.root/'steps.jsonl'
        self.rows=[json.loads(x) for x in self.steps.read_bytes().splitlines()]
        require(sha256(self.steps)==self.end['steps_sha256'] and len(self.rows)==4200 and
                sha256(self.root/'START.json')==self.end['start_sha256'] and
                self.end['seed']==seed and self.end['stage']=='formal' and self.end['effective_updates']==4200,
                'J0 training ledger')
        pair=read(require_pass(self.a,'pair')/'PAIR.json')
        self.initial=pair['states'][self.kind]
        require(self.initial==self.start['initial_native_state_sha256'],'J0 E000')
        if self.p7:
            pins=read(SOURCE/'configs/pcss_phase8/history.json')[self.task]
            require(sha256(self.root/'DONE.json')==pins['DONE.json'],'P7 seal')
        else:
            pin=read(require_pass(self.a,'formal')/'RESULT.json')['summary']['done']
            require(sha256(self.root/'DONE.json')==pin,'P8 seal')
        self.epochs=[json.loads(x) for x in (self.root/'epochs.jsonl').read_bytes().splitlines()]
        require(sha256(self.root/'epochs.jsonl')==self.end['epochs_sha256'] and len(self.epochs)==200,
                'J0 epoch ledger')

    def receipt(self,epoch):
        require(epoch in range(0,201,5),'boundary')
        record=self.epochs[epoch-1]['checkpoint'] if epoch else self.start['e0_checkpoint']
        require(record['epoch']==epoch and record['file']==f'checkpoints/E{epoch:03}.pt','J0 receipt')
        return record

    def payload(self,epoch):
        import torch
        from tools.exp18.checkpoint import state_hash
        record=self.receipt(epoch)
        direct=self.root/record['file']
        if self.p7 and self.seed==142:
            direct=DATA/'p7_r01_20261215/formal/j0'/record['file']
        staged=DATA/'p8_20261218/restore'/self.task/direct.name
        p=direct if direct.exists() else staged
        require(p.resolve(strict=True)==p and p.stat().st_size==record['bytes'] and sha256(p)==record['sha256'],
                'J0 PT')
        x=torch.load(p,map_location='cpu',weights_only=True)
        require(x['bindings']==self.start['bindings'] and x['epoch']==epoch and x['step']==21*epoch
                and state_hash(x)==record['payload_state_sha256'] and x['class_names']==
                {i:v for i,v in enumerate(self.class_names())},'parent bindings')
        return x

    @staticmethod
    def class_names():
        from tools.exp18.data import CLASSES
        return CLASSES

    def restore(self,adapter,epoch):
        from tools.pcss_phase5 import runtime as rt
        from unittest.mock import patch
        x=self.payload(epoch)
        receipt=self.receipt(epoch)
        def verified(root,binding,saved):
            require(root==self.root and binding==x['bindings'] and saved==receipt,'restore request')
            return x
        # The original checkpoint can reside in a verified Windows-restored copy.
        # Use its exact payload, retaining original owner and bindings, with the native restorer.
        with patch.object(rt,'read_checkpoint',verified):
            rt.restore(self.root,adapter,x['bindings'],receipt)
        return x
