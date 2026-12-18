"""Final Windows audit. Re-read every package, claim, receipt, evidence index and heartbeat."""
from collections import Counter
import gzip
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile

from scripts.pcss_phase6b.remote import run
from tools.exp18.common import sha256,require,digest
from .paired import BASE,OUT,read,csv_write,csv_read,save_once,directory,summarize
from .evaluate import save
from .mirror import mirror
from .policy import RULES,LIMITS,ARMS,arm_id,check,GIB
from .cache import budget

FINAL=OUT/'audit'


def telemetry(book,frozen=None):
    names=[r['job']+'/events.jsonl' for r in book['rows']]
    prefix='cd /root/p8_20261218/jobs && '
    files=' '.join(names)
    dst=BASE/'ledger/TELEMETRY.tar.gz'
    if frozen:
        require(sha256(dst)==frozen['resources']['archive'],'frozen monitoring')
        pins={r['job']+'/events.jsonl':r['events'] for r in csv_read(FINAL/'resources.csv')}
    else:
        pins={r[66:]:r[:64] for r in run(prefix+'sha256sum -- '+files).decode().splitlines()}
    if not dst.exists():
        content=run(prefix+'tar -czf - -- '+files)
        save_once(dst,content)
    records={}
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(dst.read_bytes())),mode='r:') as tar:
        for m in tar:
            require(m.isfile() and m.name in names and m.name not in records,'telemetry member')
            b=tar.extractfile(m).read()
            require(m.size==len(b) and hashlib.sha256(b).hexdigest()==pins[m.name],'heartbeat proof')
            records[m.name]=[json.loads(s) for s in b.splitlines()]
    require(set(records)==set(names),'complete telemetry')
    rows=[]
    for r in book['rows']:
        j=r['job']
        folder=BASE/'ledger'/j
        events=records[j+'/events.jsonl']
        claim=read(folder/'CLAIM.json')
        end=read(folder/'CLOSE.json')
        require(events[-1]['event']==end['status']==r['status'] and events[-1]['claim']==r['claim']
                and events[-1]['charge']==r['spent'],'telemetry close')
        h=[claim['entry']]+[e['usage'] for e in events if e['event']=='HEARTBEAT']
        row=dict(job=j,stage=claim['stage'],status=r['status'],begin=claim['started'],end=end['finished'],
                 seconds=r['spent']['gpu_seconds'],samples=len(h),anon_peak=max(e['anon'] for e in h),
                 available_min=min(e['available'] for e in h),free_gpu_min_mib=min(e['gpu_free'] for e in h),
                 oom_delta=max(e['oom'] for e in h)-h[0]['oom'],
                 **{k+'_min':min(e[k][0] for e in h) for k in ('root','data','shm')},
                 inodes_min=min(e[k][1] for e in h for k in ('root','data','shm')),
                 commit=r['source'],claim=r['claim'],close=sha256(folder/'CLOSE.json'),
                 events=pins[j+'/events.jsonl'])
        require(all(row[k+'_min']>=GIB*RULES['floors_gib'][k] for k in ('root','data','shm')) and
                row['inodes_min']>=104096 and row['oom_delta']==0,'capacity history')
        rows.append(row)
    rows.sort(key=lambda r:r['begin'])
    require(all(a['end']<=b['begin'] for a,b in zip(rows,rows[1:])),'serial GPU supervision')
    csv_write(FINAL/'resources.csv',rows)
    return dict(archive=sha256(dst),jobs=len(rows),samples=sum(r['samples'] for r in rows),
                peak_anon=max(r['anon_peak'] for r in rows),
                minimum={k:min(r[k] for r in rows) for k in rows[0] if '_min' in k},
                failed=[r['job'] for r in rows if r['status']=='FAILED'])


def package(t,stage):
    doc=read(OUT/t/stage/'ARCHIVE.json')
    job=doc['job']
    d=BASE/'packages'/job
    a=read(d/'TRANSFER.json')
    p=d/a['file']
    require(read(d/'VERIFIED.json')==doc and doc['status']=='VERIFIED' and
            sha256(d/'MANIFEST.json')==doc['inventory'] and p.stat().st_size==doc['bytes']
            and sha256(p)==doc['sha256']==a['sha256'],'archive identity')
    src=read(d/'MANIFEST.json')
    result=BASE/'ledger'/doc['closed']/'RESULT.json'
    require(len(src)==doc['members'] and read(result)['summary']['done']==src[arm_id(t)+'/DONE.json'][0]
            and read(result.parent/'CLOSE.json')['receipt']==sha256(result),'archive receipt')
    for name,record in src.items():
        f=d/'restored'/name
        require(f.resolve().is_relative_to((d/'restored').resolve()) and f.stat().st_size==record[1]
                and sha256(f)==record[0],'restored member '+name)
    n=5 if stage=='smoke' else ARMS[t]['epochs']
    pt=sum(k.endswith('.pt') for k in src)
    npz=sum(k.endswith('.npz') for k in src)
    require(pt==n//5+1 and npz==2*(n//5),'package counts')
    return dict(task=t,stage=stage,job=job,closed=doc['closed'],members=len(src),pt=pt,npz=npz,
                bytes=doc['bytes'],archive=doc['sha256'],inventory=doc['inventory'],receipt=sha256(result))


def audit_arm(t):
    require(t in ARMS,'arm')
    rows=[package(t,s) for s in ('smoke','formal')]
    p=OUT/t/'formal'
    j=read(p/'JOURNAL.json')
    a=read(p/'REPLAY.json')
    require(a['status']=='PASS_G8' and a['archive']==j['archive']==rows[1]['archive'] and
            a['predictions']==j['predictions']==rows[1]['npz'] and
            a['evaluations']==j['evaluations']==2*j['predictions'] and
            j['updates']==21*ARMS[t]['epochs'] and j['verified_prefix']==105,'counts')
    require(all(sha256(BASE/'formal'/t/'evaluation'/k)==h for k,h in a['outputs'].items()),'offline source')
    require(csv_read(p/'AP.csv')==csv_read(BASE/'formal'/t/'evaluation/aps.csv') and
            csv_read(p/'METRICS.csv')==csv_read(BASE/'formal'/t/'evaluation/native.csv'),'export')
    if t[0]!='A':
        require(read(p/'STABILITY.json')['steps']==4200 and len(csv_read(p/'OBSERVATIONS.csv'))==11,
                'gradient observation')
    if t.startswith('C'):
        require(read(p/'PAIR.json')['status']=='PASS','paired inputs')
    save(BASE/'ledger'/(t+'_AUDIT.json'),rows)
    print('VERIFIED',t,flush=True)
    return rows


def probes():
    historic=read(OUT/'probe/historical.json')
    matched=read(OUT/'probe/matched.json')
    states={}
    for doc,prefix in [(historic,'P7-'),(matched,'')]:
        job=doc['receipt']['job']
        require(doc['status']=='PASS_TRAIN_READOUT' and doc['val']==doc['updates']==0 and
                sha256(BASE/'ledger'/job/'readout.tar.gz')==doc['archive'],'readout evidence')
        states.update({prefix+k:v for k,v in doc['states'].items()})
    require(len(states)==historic['inputs']+matched['inputs']<=60,'unique states')
    rows=[]
    for i in range(1,6):
        comp=read(OUT/'paired'/f'K{i}'/'SUMMARY.json')
        for seed,(left,right) in zip((42,142),zip(*comp['arms'],strict=True),strict=True):
            x,y=[summarize(directory(t)/'aps.csv') for t in (left,right)]
            n=max(x['trace'])
            epochs=[('best',x['best_epoch'],y['best_epoch']),('last',n,n)]
            for e in sorted({x['best_epoch'],y['best_epoch']}|({100} if n==200 else set())):
                epochs.append(('common',e,e))
            for point,a,b in epochs:
                u=f'{left}_E{a:03}'
                v=f'{right}_E{b:03}'
                for layer in ('L16','cv2'):
                    l,r=states[u][layer],states[v][layer]
                    row=dict(contrast=f'K{i}',seed=seed,endpoint=point,left=u,right=v,layer=layer)
                    for metric in ('region_macro_f1','iou','dice','group_iou','group_dice','group_region_correct'):
                        row[metric+'_pp']=100*(l[metric]-r[metric]) if metric in l and metric in r else 'NA'
                    rows.append(row)
    csv_write(FINAL/'probes.csv',rows)
    return len(states)


def main():
    budget(BASE,GIB)
    FINAL.mkdir(exist_ok=True)
    frozen=read(FINAL/'G9.json') if (FINAL/'G9.json').exists() else None
    if frozen:
        path=BASE/'ledger'/(frozen['full_book']+'.json')
        require(sha256(path)==frozen['ledger_sha256'],'sealed ledger')
        book=read(path)
        require(digest(book)==frozen['full_book'] and all(sha256(FINAL/k)==v for k,v in
                frozen['files'].items()),'sealed CSV')
        for r in csv_read(FINAL/'resources.csv'):
            d=BASE/'ledger'/r['job']
            require(sha256(d/'CLAIM.json')==r['claim'] and sha256(d/'CLOSE.json')==r['close'],'claim')
            if r['status']=='PASS':
                require(sha256(d/'RESULT.json')==read(d/'CLOSE.json')['receipt'],'result')
    else:
        book=mirror()
    require(not book['reserved'],'open supervision')
    resources=telemetry(book,frozen)
    packages=[row for t in ARMS for row in audit_arm(t)]
    csv_write(FINAL/'archives.csv',packages)
    require(read(OUT/'paired/IDENTITY.json')['status']=='PASS','pairing algebra')
    for s in (42,142):
        p=read(OUT/f'replay/seed{s}.json')
        path=BASE/'replay'/('replay42_02' if s==42 else 'replay142_01')/'BATCHES.jsonl'
        require(sha256(path)==p['ledger'] and sum(1 for _ in path.open('rb'))==4200,'CPU replay')
    states=probes()
    charged=Counter(book['charged'])
    charged['cpu_batches']=8400
    require(charged['probe_states']==states and charged['diagnostic']==44,'observation budget')
    require(all(charged[k]==LIMITS[k] for k in LIMITS if k.startswith('formal')),'formal ledger')
    formal=[r for r in packages if r['stage']=='formal']
    require(len(formal)==8 and sum(r['pt'] for r in formal)==268 and sum(r['npz'] for r in formal)==520,
            'formal artifacts')
    require(sha256(BASE/'ledger/B01_resume_01/RECOVERY.tar.gz')==
            read(OUT/'B01/RECOVERY.json')['archive'],'supplement')
    evidence=read(OUT/'report/MANIFEST.json')
    require(all(sha256(OUT/'report'/k)==v for k,v in evidence.items()),'figure manifest')
    consumed=sum(q.stat().st_size for q in BASE.rglob('*') if q.is_file())
    tracked=[OUT,OUT.parents[1]/'docs/pcss_phase8',OUT.parents[1]/'configs/pcss_phase8',
             OUT.parents[1]/'scripts/pcss_phase8']
    published=sum(q.stat().st_size for folder in tracked for q in folder.rglob('*') if q.is_file())
    usage=dict(private_bytes=consumed,phase8_files=published,free_e=shutil.disk_usage(BASE).free)
    if frozen:
        # Occupancy changes when the final report and G9 receipt are delivered.
        # Compare current usage to the cap. Keep the observation at first acceptance.
        require(consumed+published<=LIMITS['windows_bytes'],'present capacity')
        print('CURRENT_WINDOWS_BYTES',consumed+published)
        usage=frozen['windows']
    charged['windows_bytes']=usage['private_bytes']+usage['phase8_files']
    remain=check([charged],{})
    budget(BASE,GIB)
    proof=dict(status='PASS_G9',charged=dict(charged),remaining=remain,resources=resources,
               formal_archive_bytes=sum(r['bytes'] for r in formal),windows=usage,
               full_book=digest(book),ledger_sha256=sha256(BASE/'ledger'/(digest(book)+'.json')),
               files={p.name:sha256(p) for p in sorted(FINAL.glob('*.csv'))})
    save(FINAL/'G9.json',proof)
    print(proof)


if __name__=='__main__':
    if len(sys.argv)>1:
        for t in sys.argv[1:]:
            audit_arm(t)
    else:
        main()
