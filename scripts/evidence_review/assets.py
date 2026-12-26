"""Recover only 345 approved N files, validity masks and catalogue, by digest. TRAIN only."""
from common import *
import gzip,tarfile
def copy(d,ids):
    with gzip.open(d/'files.csv.gz','rt',encoding='utf-8-sig') as f:
        index={r['sha256']:r for r in csv.DictReader(f) if r['sha256'] in ids}
    need(set(index)==ids and all(x['archive']=='core.tar.gz' and not re.search('test',x['member'],re.I)
                                 for x in index.values()),'asset identities')
    need(all(not (pr/'pairs'/k).is_symlink() for k in ids),'symlink')
    files={r['member']:h for h,r in index.items() if not (pr/'pairs'/h).exists()}
    if files:
        with tarfile.open(d/'core.tar.gz','r|gz') as tar:
            for f in tar:
                if f.name in files:
                    need(f.isfile(),'nonregular')
                    key=files.pop(f.name)
                    data=tar.extractfile(f).read()
                    need(sha(data)==key,'source hash')
                    save(pr/'pairs'/key,data)
                    if not files:break
    need(not files and all(sha(pr/'pairs'/h)==h for h in ids),'recovered')
def main():
    q=j(p7/'a03/QUALIFICATION.json')
    digest=q['inputs']['catalogue']
    root=b.parent/'exp17/smoke'
    copy(root,{digest})
    cat=j(pr/'pairs'/digest)
    need(sha(p6a/'inputs04/train.json')==cat['native_train_identity_sha256'],'identity')
    rec=cat['records']
    need(len(rec)==521 and all(r['split']=='train' and r['mapping_verified'] and r['support_complete']
        and r['asset_type']=='ALIGNED' and r['n_sha256']==q['rows'][r['polygon_id']]['n_sha256']
        and r['source_to_n']==np.eye(3).tolist() and r['source_coordinates']==r['n_coordinates']
        for r in rec),'catalogue')
    masks={r[k+'_valid_mask_sha256'] for r in rec for k in ['source','n']}
    imgs={r['n_sha256'] for r in rec}
    need((len(imgs),len(masks))==(345,208),'counts')
    copy(root,masks)
    copy(b.parent/'exp14/a11-0-a10',imgs)
    print(len(rec),len(imgs),len(masks),digest)
if __name__=='__main__': main()
