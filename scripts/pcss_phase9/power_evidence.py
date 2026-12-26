"""Offline attestation of the single normal shutdown. No network or power action."""
from datetime import datetime,timezone
import json
from .policy import HOST,OPS_PIN,PIN,OUT,private,read,seal,sha256,require,digest
from .operations import final_review
from .study_index import PUBLIC


def time_utc(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat(timespec='milliseconds')


def summarize():
    private_dir=private()/'review'
    folder=OUT/'engineering'
    names=('POWER_INPUTS','FINAL_REVIEW','FINAL_INTENT','FINAL_COMMAND','PROBE_1','PROBE_2','PROBE_3')
    parts={k:private_dir/(k+'.json') for k in names}
    hashes={k:sha256(p) for k,p in parts.items()}
    info,review,intent,command,*checks=[read(p) for p in parts.values()]
    require(final_review(review['evidence']) and review['inputs']==hashes['POWER_INPUTS'] and
            sha256(private_dir/'IDLE_CHECK.json')==info['idle'] and
            sha256(private()/'ledger/UNBLIND.json')==info['study'] and
            intent['review']==hashes['FINAL_REVIEW'] and intent['once'] is True and
            sha256(private_dir/'FINAL_PROGRAM.py')==intent['command'] and
            command['intent']==hashes['FINAL_INTENT'],'power review identity')
    require(set(info['proofs'])=={'FINAL_AUDIT','FINAL_RESTORE','FINAL_SERVER_ARCHIVE','VOLATILE'} and
            all(sha256(folder/(k+'.json'))==v for k,v in info['proofs'].items()) and
            set(info['local_books'])=={'CASES','REPLAY','METRICS','TRAINING','SUMMARY','NATIVE'} and
            all(sha256(PUBLIC/(k+'.json'))==v for k,v in info['local_books'].items()),'local input changed')
    proof=review['proof']
    final=json.loads(command['out'])
    require(proof['binding']==hashes['POWER_INPUTS'] and final['binding']==hashes['FINAL_REVIEW']
            and final['host']==HOST and final['gpu'][2]==0 and final['idle'] and final['trash_absent']
            and final['accepted']==130 and final['service_list']==info['services']
            and all(proof[k]==final[k] for k in ('host','boot','identity','service_list','node_hash','account','script'))
            and final['account']==digest(read(folder/'FINAL_AUDIT.json')['physical'])
            and 'closed by remote host' in command['err'].lower(),'shutdown observation')
    require([r['delay'] for r in checks]==[15,45,95] and all(
        r['witness']==hashes['FINAL_COMMAND'] and r['at']>=command['at']+r['delay']-.1
        and r['observed']=='Connection refused' and 'connection refused' in r['details'].lower()
        for r in checks),'connection follow-up')
    return dict(protocol=PIN,operations=OPS_PIN,study=info['study'],conditions=review['evidence'],
        inputs=info['proofs'],books=info['local_books'],private_receipts=hashes,
        remaining_services=final['service_list'],server_program=final['script'],
        action='existing_instance_normal_shutdown',issued_utc=time_utc(intent['at']),
        last_remote_witness_utc=time_utc(final['at']),remote_connection_closed=True,
        ssh_return_code=command['rc'],normal_exit_receipt=False,
        probes=[dict(delay_seconds=r['delay'],at_utc=time_utc(r['at']),observed=r['observed']) for r in checks],
        status='NORMAL_SHUTDOWN_REQUESTED_SSH_REFUSED',platform_state='UNVERIFIED',
        billing_stop='UNVERIFIED',price=None)


if __name__=='__main__':
    print(seal(OUT/'engineering/FINAL_POWER.json',summarize()))
