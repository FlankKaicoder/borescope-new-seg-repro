"""Validate the Phase 8 group design without opening a single prediction."""
import hashlib
import numpy as np
from scripts.pcss_phase7.a04 import bootstrap
from scripts.pcss_phase6b.analysis import common
from .policy import OUT, PIN, private, read, require, sha256, seal


def design():
    expected=read(OUT.parent/'pcss_phase8/evaluation/FOLDS.json')
    source=private().parent/'pcss-phase6a-audit-20261213/distribution/val_gt_instance_audit.csv'
    folds=private().parent/'pcss-phase8-20261218/evaluation/folds.json'
    require(sha256(source)==common.GT_SHA==expected['gt'] and
            sha256(folds)==expected['folds_sha256'] and
            bootstrap.N==2000 and bootstrap.SEED==expected['seed'],'historical sampling assets')
    table=common.load_gt_rows(source)
    gt,groups,sizes,keys=table
    ids,draws=bootstrap.sample_plan(table)
    require(len(gt)==154 and len(keys)==296 and len(ids)==89 and set(ids)==set(read(folds))
            and draws.shape==(2090,89) and (draws[0]==1).all() and (draws[1:2001].sum(1)==89).all()
            and np.array_equal(1-draws[2001:],np.eye(89)),'paired plan')
    pin=hashlib.sha256(draws.astype('<i8').tobytes()).hexdigest()
    require(pin==expected['bootstrap_counts_sha256'],'count matrix')
    counts=np.zeros((89,7),np.int64)
    for image,ordinal in keys:
        counts[ids[groups[image]],gt[image][ordinal]]+=1
    support=draws@counts
    valid=np.stack(((support>0).all(1),(np.delete(support,5,axis=1)>0).all(1)),axis=1)
    totals=valid[1:2001].sum(0).tolist()
    require(totals==[1740,1995],'eligible replicate counts')
    record=dict(protocol=PIN,source=expected['gt'],folds=expected['folds_sha256'],samples=pin,
                seed=bootstrap.SEED,images=len(gt),instances=len(keys),groups=len(ids),
                row_order=['observed','2000_paired_bootstrap','89_leave_one_out'],
                class_order=list(common.LABELS),support=support[0].tolist(),
                eligibility=['seven','without_Tip_curl'],bootstrap_valid=totals,
                leave_one_out_valid=valid[2001:].sum(0).tolist())
    return table,ids,draws,valid,record


if __name__=='__main__':
    print(seal(OUT/'engineering/SAMPLING.json',design()[-1]))
