"""Reconcile the signed final study, two archive passes and the historical rotation trail, offline."""
from collections import Counter
from .policy import PIN,ARMS,STO,OUT,private,read,sha256,require,seal,digest
from .study_index import CompletedStudy,PUBLIC
from .archive import read_index
from .server_archive import reconcile

E=OUT/'engineering'


def packets():
    home=private()
    sources={}
    records={}
    for ticket in sorted((home/'ledger/packet_retirement').iterdir()):
        req=read(ticket/'REQUEST.json')
        before=read(ticket/'BEFORE.json')
        end=read(ticket/'END.json')
        owner=home/'packets'/req['id']
        inv=read(owner/'INDEX.json')
        proof=read(owner/'VERIFIED.json')
        require(req['protocol']==PIN and req['ticket']==ticket.name and req['kind']=='A' and
                before['request']==req and before['gap']>0 and req['inventory']==inv and
                req['readback']==proof['content'] and proof['manifest']==sha256(owner/'INDEX.json'),
                'packet inventory')
        complete=[]
        for f in sorted(ticket.glob('*.intent')):
            done=f.with_suffix('.done')
            request=read(f)
            ack=read(done)
            key=request['path']
            k=key.split('/')[-1]
            require(key not in records and key==inv['folder']+'/'+k and request['gap']>0 and
                    request['identity']==ack['identity']==inv['index'][k] and ack['intent']==sha256(f),
                    'packet rotation')
            records[key]=ack['identity'][1]
            complete.append(sha256(done))
        require(complete==end['receipts'] and len(complete)==len(list(ticket.glob('*.done'))),'packet receipts')
        sources[ticket.name]=sha256(ticket/'END.json')
    return dict(tickets=len(sources),files=len(records),bytes=sum(records.values()),endpoints=digest(sources))


def recover():
    from .coordinator import cpu_count
    from .study_counts import accounting
    from .queue import graph
    study=CompletedStudy()
    home=private()
    gov=home/'ledger'
    signed=read(gov/'UNBLIND.json')
    bill=accounting(study.receipts,graph(),cpu_count())
    require(all(signed[k]==v for k,v in bill.items()),'accounting drift')
    roster={}
    for task in ARMS:
        path=E/(task+'_H200.json')
        report=read(path)
        arm=study.arms[task]
        require(report['protocol']==PIN and report['status']=='PASS_WINDOWS_RECHECK' and
                [row['index'] for row in report['nodes']]==[row['windows_index'] for row in arm['segments']] and
                sum(row['updates'] for row in report['nodes'])==4200 and len(arm['states'])==41 and
                len(arm['predictions'])==160,'arm check '+task)
        roster[task]=sha256(path)
    require(len(set(roster.values()))==12 and read(E/'N2_SMOKE.json')['status']=='PASS' and
            len(read(E/'N2_SMOKE.json')['tasks'])==9 and read(E/'AMP_PROBE_001.json')['status']=='PASS' and
            read(E/'N2_U1040.json')['status']=='PASS' and read(E/'N2_U1040.json')['exact_steps_replayed']==94 and
            read(E/'N2_U1040.json')['preserved_val']==16,'numerical recovery')
    decision=read(E/'G5_DECISION.json')
    require(decision['status']=='PASS_TRAIN_ONLY_G5' and decision['weights']==read(PUBLIC/'TRAINING.json')['weights']
            and decision['combinations']==bill['physical']['combinations'] and
            decision['virtual']==bill['physical']['virtual'],'weights or calibration')
    disk=read(E/'FINAL_RESTORE.json')
    server=read(E/'FINAL_SERVER_ARCHIVE.json')
    dest=home/'server_evidence'
    idx=read(dest/'INDEX.json')['index']
    require(disk['unblind']==server['unblind']==study.pin and disk['index']==sha256(home/'review/RESTORED_INDEX.json')
            and server['index']==sha256(dest/'INDEX.json') and server['verification']==sha256(dest/'VERIFIED.json')
            and server['physical']==bill['physical'] and server['content']==read_index(dest/'restored',idx),
            'two-host archive')
    reconcile(home,dest/'restored',idx)
    tickets=read(E/'ROTATION_SP175.json')
    require({r['ticket'] for r in tickets['tickets']}=={p.stem for p in (gov/'rotation').glob('*.json')} and
            sum(tickets['counts'][k] for k in ('B2','B3'))==STO['historic_count'] and
            sum(tickets['bytes'][k] for k in ('B2','B3'))==STO['historic_bytes'],'approved rotations')
    cache=read(E/'DIAGNOSTIC_CACHE.json')
    require(cache['count']==1 and cache['authorized']=='A' and cache['gap_before']>0 and
            not any(cache['gap_after'].values()),'one diagnostic PCH')
    for name in ('packet_retirement','diagnostic_cache'):
        for f in (dest/'restored'/name).glob('**/*'):
            if f.is_file():
                require(sha256(f)==sha256(gov/f.relative_to(dest/'restored')),'cache journal')
    for ticket in tickets['tickets']:
        base=gov/'rotation/archived'/ticket['ticket']
        require(sha256(base/'INDEX.json')==ticket['proof'],'rotation signature')
        for f,pin in read(base/'INDEX.json').items():
            key='rotations/'+('' if f==ticket['ticket']+'.json' else ticket['ticket']+'/')+f
            require(sha256(base/f)==pin==idx[key][0],'remote rotation proof')
    books={}
    for name in ('METRICS','TRAINING'):
        b=PUBLIC/(name+'.json')
        base=PUBLIC/'training' if name=='TRAINING' else PUBLIC
        data=read(b)
        require(data['unblind']==study.pin and all(sha256(base/(k+'.csv'))==v for k,v in data['files'].items()),
                'local data '+name)
        books[name]=sha256(b)
    case=read(PUBLIC/'CASES.json')
    folder=home/'cases'
    require(case['unblind']==study.pin and case['originals']==sha256(folder/'PHOTOS.json') and
            case['instances']==sha256(folder/'INSTANCES.json') and case['table']==sha256(PUBLIC/'case_counts.csv')
            and read(folder/'PHOTOS.json')['source']==sha256(folder/'SOURCE.json'),'VAL material')
    original={k:[pin,n] for k,pin,n in read(folder/'SOURCE.json')['files'].values()}
    require(read_index(folder/'originals',original)==read(folder/'PHOTOS.json')['readback'],'VAL photos')
    from .sampling import design
    require(design()[-1]==read(E/'SAMPLING.json'),'offline analysis dependencies')
    stage=Counter(graph()['nodes'][k]['stage'] for k in study.receipts)
    return seal(E/'FINAL_AUDIT.json',dict(protocol=PIN,study=study.pin,arms=roster,stages=dict(stage),books=books,
        server=sha256(E/'FINAL_SERVER_ARCHIVE.json'),windows=sha256(E/'FINAL_RESTORE.json'),
        diagnostic=sha256(E/'DIAGNOSTIC_CACHE.json'),rotations=sha256(E/'ROTATION_SP175.json'),packets=packets(),
        examples=sha256(PUBLIC/'CASES.json'),calibration=sha256(E/'G5_DECISION.json'),effective=bill['used'],
        physical=bill['physical'],status='OFFLINE_EVIDENCE_VERIFIED'))


if __name__=='__main__':
    print(recover())
