"""Publish only the paired decisions and candidate measurements, never image keys or coordinates."""
from .policy import read,private,sha256,require,seal
from .study_index import PUBLIC,csv_once


def publish():
    base=private()/'cases'
    selections=read(base/'INSTANCES.json')
    gallery=read(base/'GALLERY.json')
    audit=read(PUBLIC/'CASES.json')
    require(selections['study']==gallery['unblind']==audit['unblind'] and
            sha256(base/'INSTANCES.json')==audit['instances'] and
            sha256(base/'index.html')==gallery['index'] and
            gallery['cases'].keys()==selections['cases'].keys() and
            len(gallery['cases'])==audit['examples']==12,'case evidence')
    rows=[]
    for key,case in sorted(selections['cases'].items()):
        chart=gallery['cases'][key]
        require(chart['chart']==sha256(base/f'{key}.png'),'chart bytes')
        contrast=key.split('_')[0]
        r=chart['marks']
        require([(a['seed'],a['method']) for a in r]==
                [(s,m) for s in (42,142) for m in audit['comparisons'][contrast]],'case pair')
        for mark in r:
            require(mark['matched']==bool(mark['hit']) and
                    (not mark['matched'] or mark['iou']>=.5) and
                    (mark['confidence'] is None or mark['confidence']>=.25),'illustration point')
            rows.append(dict(panel=key,pattern=case['kind'],label=case['label'],scale=case['scale'],
                             method=mark['method'],seed=mark['seed'],epoch=mark['epoch'],fixed_hit=mark['hit'],
                             standard_candidate_iou=mark['iou'],standard_conf=mark['confidence']))
    return seal(PUBLIC/'PANELS.json',dict(unblind=audit['unblind'],private_gallery=sha256(base/'GALLERY.json'),
        cases=sha256(PUBLIC/'CASES.json'),count=len(rows),table=csv_once(PUBLIC/'panels.csv',rows)))


if __name__=='__main__':
    print(publish())
