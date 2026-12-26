"""Track original annotated TRAIN population, local eligibility and realised exposure."""
from common import *
from collections import Counter
def build():
    early=rr/'exp17e_a10_379_polygon_expansion'
    census=j(early/'census_summary.json')['class_coverage']
    path=rr/'exp17f_user_review_reconciliation'
    stages=j(path/'summary.json')['class_group_coverage']
    tiers=j(path/'evidence_review_clarifications.json')['class_group_final_evidence_tiers']
    train=rows(pr/'geometry_train.csv')
    eligible=rows(out/'repair_quality.csv')
    source=Counter((q['label'],q['size']) for q in train)
    data=[]
    for z in stages:
        label=z['class_name']
        y=tiers[label]['final_evidence_tiers']
        counts={k:z[k]['polygons'] for k in ('all_original','historical_inherited','new_user_ACCEPT','new_user_REJECT','technical_HOLD','candidate_pool_pending_data_gate')}
        n=counts['all_original']
        pool=counts['candidate_pool_pending_data_gate']
        need(n==census[label]['polygons']==pool+counts['new_user_REJECT']+counts['technical_HOLD'],'census link')
        need(pool==sum(y.values())==counts['historical_inherited']+counts['new_user_ACCEPT'],'candidate link')
        base=dict(selected_source_GT=n,selected_images=census[label]['sources'],selected_groups=census[label]['groups'],
                  inherited=counts['historical_inherited'],accepted=counts['new_user_ACCEPT'],rejected=counts['new_user_REJECT'],
                  held=counts['technical_HOLD'],candidates=pool,
                  exact_aligned=y.get('EXACT_REVIEWED_ALIGNED_REGION',0),accepted_aligned=y.get('NEW_USER_ACCEPT_CURRENT_A10_ALIGNED',0))
        for size in ['ALL','tiny','small','medium','large']:
            init=sum(v for (c,s),v in source.items() if c==label and (size=='ALL' or s==size))
            group,level=('label',label) if size=='ALL' else ('class_size',label+'_'+size)
            q=next((x for x in eligible if x['grouping']==group and x['level']==level),{})
            stats={k:int(q.get(k,0)) for k in ['n','retained42','retained142','both','exposures42','exposures142']}
            if size=='ALL':need(stats['n']==base['exact_aligned']+base['accepted_aligned'],label)
            stats['ever']=stats['retained42']+stats['retained142']-stats['both']
            data.append(dict(label=label,size=size,train=init,**(base if size=='ALL' else {k:None for k in base}),**stats,
                        unused=stats['n']-stats['ever'],covered42=stats['retained42']/init if init else None,
                        covered142=stats['retained142']/init if init else None))
    public('repair_lineage',data)
if __name__=='__main__':build()
