"""Independent Windows acceptance of the formal journal and per-arm scientific record."""
from datetime import datetime,timezone,timedelta
import json
from pathlib import Path
from statistics import mean
import sys
from tools.exp18.common import require,sha256,digest
from .decision import read,summarize,OUT
from .evaluate import save
from .paired import BASE,directory,csv_write,csv_read
from .policy import ARMS,arm_id,GIB,PIN,RULES

REPO=OUT.parents[1]


def admission(t):
    public=OUT/t
    ledger=BASE/'ledger'
    r={}
    for stage in ('l1','smoke','formal'):
        candidates=[f for f in ledger.glob(t+'_'+stage+'_*') if stage=='formal' or read(f/'CLOSE.json')['status']=='PASS']
        j,=candidates
        claim=read(j/'CLAIM.json')
        require(claim['id']==j.name and claim['task']==t and claim['plan']==PIN,'job identity')
        line=dict(claim=sha256(j/'CLAIM.json'),revision=claim['code'],job=j.name)
        if stage!='formal':
            x=read(j/'RESULT.json')
            end=read(j/'CLOSE.json')
            require(end['claim']==line['claim']==x['claim'] and end['receipt']==sha256(j/'RESULT.json'),'claim seal')
            summary=x['summary']
            line.update(peak=summary['peak'],margin=summary['margin'],seconds=end['charge']['gpu_seconds'],
                        result=end['receipt'])
            require(line['margin']>=GIB,'device reserve')
        else:
            require(claim['dependencies']['smoke']==r['smoke']['result'] and claim['code']==r['smoke']['revision'],
                    'same release')
            line.update(start=claim['started'],reserved=claim['reserve'],storage=claim['storage_projection'],
                        disk=claim['entry']['root'][0])
            require(line['disk']-line['storage']>=8*GIB,'capacity')
        r[stage]=line
    a=read(public/'smoke/ARCHIVE.json')
    f=BASE/'packages'/a['job']/'restored'/arm_id(t)
    require(a['job']==r['smoke']['job'] and read(f/'DONE.json')['resume_sha256']==sha256(f/'RESUME.json')
            and read(f/'RESUME.json')['continuous']==read(f/'RESUME.json')['reloaded'],'Smoke recovery')
    r.update(reload=sha256(f/'RESUME.json'),arm=ARMS[t],smoke_archive=a['sha256'])
    save(public/'ADMISSION.json',r)
    return r


def journal(t,ack):
    q=ARMS[t]
    n=q['epochs']
    arm=arm_id(t)
    p=OUT/t/'formal'
    seal=read(p/'ARCHIVE.json')
    source=BASE/'packages'/seal['job']/'restored'/arm
    trial=BASE/'packages'/ack['smoke']['job']/'restored'/arm
    done,start=read(source/'DONE.json'),read(source/'START.json')
    steps=(source/'steps.jsonl')
    require(sha256(steps)==done['steps_sha256'] and start['code_commit']==ack['formal']['revision'] and
        done['e005_fields']==read(trial/'DONE.json')['e005_fields'] and seal['job']==ack['formal']['job'] and
        done['amp_skips']==0 and done['margin']>=GIB and done['val_passes']==n//5*4,'independent run')
    if n==200:
        replay=BASE/'replay'/('replay42_02' if q['seed']==42 else 'replay142_01')/'BATCHES.jsonl'
        require(sha256(replay)==read(OUT/'replay'/('seed'+str(q['seed'])+'.json'))['ledger'],'replay')
        expected=[json.loads(s) for s in replay.read_bytes().splitlines()]
    rows=[json.loads(s) for s in steps.read_bytes().splitlines()]
    prefix=[json.loads(s) for s in (trial/'steps.jsonl').read_bytes().splitlines()]
    def stable(r):
        return {k:v for k,v in r.items() if k not in ('seconds','peak_allocated_bytes','peak_reserved_bytes')}
    require(len(rows)==n*21 and len(prefix)==105 and all(stable(rows[i])==stable(r)
            for i,r in enumerate(prefix)),'Smoke/formal prefix')
    exposure=0
    for u,row in enumerate(rows,1):
        require(row['step']==u==row['ema_updates'] and row['adamw_calls']==1 and not row['amp_skips']
                and row['images']==(28 if not u%21 else 32),'clock')
        if n==200:
            size=4 if u<=3990 else 1
            require(len(row['sources'])==size*row['images'] and
                    row['native_batch_sha256']==expected[u-1]['native'] and
                    row['trace_sha256']==expected[u-1]['source'],'supply')
            exposure+=len(row['sources'])
    require(n==50 or exposure==668*(190*4+10),'Mosaic exposure')
    ledger=BASE/'ledger'
    jobs=[ledger/seal['job'],*sorted(ledger.glob(t+'_resume_*'))]
    spent=sum(read(d/'CLOSE.json')['charge']['gpu_seconds'] for d in jobs)
    require(read(jobs[-1]/'CLOSE.json')['status']=='PASS','final closure')
    result=dict(task=t,seed=q['seed'],release=start['code_commit'],updates=len(rows),evaluations=n//5*4,
                states=n//5+1,predictions=n//5*2,seconds=spent,peak=done['peak_reserved_bytes'],
                margin=done['margin'],initial=start['initial_native_state_sha256'],logs=sha256(steps),
                recovered=len(jobs)-1,verified_prefix=len(prefix),source_draws=exposure if n==200 else None,
                input_hash=digest([r['native_batch_sha256'] for r in rows]),archive=seal['sha256'],
                gradient_observations=len(list(source.glob('gradient_*.json'))))
    require(result['gradient_observations']==(11 if arm=='j1' else 0),'diagnostics')
    save(p/'JOURNAL.json',result)
    return result,source

def close(t):
    require(t in ARMS,'arm')
    ack=admission(t)
    result,source=journal(t,ack)
    q=ARMS[t]
    d=directory('P8-'+t)
    ap=summarize(d/'aps.csv')
    p=OUT/t/'formal'
    proof=read(p/'REPLAY.json')
    require(proof['archive']==result['archive'] and proof['master']['best_epoch']==ap['best_epoch'],'AP proof')
    start=read(source/'START.json')
    policy=read(source/'POLICY.json')
    controls=policy.get('controls',q['reference'])
    methods={'polygon':'Polygon SupCon','box':'Box SupCon','none':'原生'}
    title=f"U32 {methods[q['aux']]} {'H200' if q['epochs']==200 else 'F50'} · Seed{q['seed']}"
    config=dict(task='P8-'+t,assignment=q,revision=result['release'],budget_sha256=PIN,
                policy_sha256=digest(policy),config_sha256=start['config_sha256'],initial=result['initial'],
                native_optimizer=start['native_adamw_signature_sha256'],evaluator=start['evaluator_sha256'],
                role='MASTER',selection='box_plus_mask_later_tie',schedule=policy.get('protocol','F50'),
                projection=start['initial_projection_sha256'],supcon=start.get('p8_lambda'),
                initialization=start.get('p8_initialization','parent_best'))
    cfg=REPO/'configs/pcss_phase8/arms'/(t+'.json')
    cfg.parent.mkdir(parents=True,exist_ok=True)
    save(cfg,config)
    csv_write(p/'AP.csv',csv_read(d/'aps.csv'))
    csv_write(p/'METRICS.csv',csv_read(d/'native.csv'))
    content=f"""# P8-{t} · {title}

通过正式日志、Windows 独立恢复和离线评价复算。主角色为 MASTER，联合 Fitness 最大且同分取较晚轮次。结果仅限冻结 VAL，Best 含同一验证集选点的偏差。

| 端点 | 七类 Mask AP50–95 |
|---|---:|
| Best E{ap['best_epoch']:03} | {100*ap['best']:.5f}% |
| Last | {100*ap['last']:.5f}% |
| 末六点评价均值 | {100*ap['tail']:.5f}% |

同一 Best 去 Tip 为 {100*ap['no_tip']:.5f}%。所有端点与 EMA 见 [AP 明细](../../results/pcss_phase8/{t}/formal/AP.csv)。[原生评价明细](../../results/pcss_phase8/{t}/formal/METRICS.csv)保留 Standard 和 Fixed。

正式监督 {result['seconds']} 秒，{result['updates']:,} 次有效更新，{result['evaluations']} 次评价，{result['states']} 个完整状态和 {result['predictions']} 份预测。最小显存余量 {result['margin']/GIB:.3f} GiB，正式恢复 {result['recovered']} 次。前 105 步、E005 完整状态与 Smoke 一致。该臂不单独形成双种子结论。

[配置与身份](../../configs/pcss_phase8/arms/{t}.json) · [准入](../../results/pcss_phase8/{t}/ADMISSION.json) · [正式归档](../../results/pcss_phase8/{t}/formal/ARCHIVE.json) · [日志核对](../../results/pcss_phase8/{t}/formal/JOURNAL.json) · [离线复算](../../results/pcss_phase8/{t}/formal/REPLAY.json)
"""
    target=REPO/'docs/pcss_phase8'/(t+'.md')
    if not target.exists():
        with target.open('x',encoding='utf-8',newline='\n') as f:
            f.write(content)
    require(target.read_text(encoding='utf-8')==content,'arm note changed')
    print(t,title,datetime.fromtimestamp(ack['formal']['start'],timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
          {k:ap[k] for k in ('best_epoch','best','last','tail','no_tip')},result['seconds'])


if __name__=='__main__':
    close(*sys.argv[1:])
